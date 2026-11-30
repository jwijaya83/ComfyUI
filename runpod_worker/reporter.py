"""Status callback: handler -> chat-api /internal/render-events.

The SAME webhook the existing render-worker uses (render-worker/callback.js), so
chat-api's row-update + SSE/notification flow is unchanged. Three kinds of report:

  report        progress and `running`: best-effort, a dropped one must never crash a render.
  report_final  `completed` / `failed`: the render's result, so sent until render-plane answers.
  heartbeats    "still on it", every RENDER_HEARTBEAT_MS for each job this worker holds, until
                its final report is in. Their silence is how render-plane knows a worker died,
                and sends the job again (ai-chat render-plane reaper.js).
"""
import os
import threading
import time

import requests

# Where status updates go. Defaults to the prod chat-api front door
# (api.justinwijaya.com) so a bare endpoint still reports; override with
# CHAT_API_INTERNAL_URL for staging/local. The /internal/render-events route is
# public through Caddy but guarded by x-internal-token (must equal INTERNAL_TOKEN).
DEFAULT_CHAT_API_URL = "https://api.justinwijaya.com"
CHAT_API_URL = (os.environ.get("CHAT_API_INTERNAL_URL") or DEFAULT_CHAT_API_URL).rstrip("/")
INTERNAL_TOKEN = os.environ.get("INTERNAL_TOKEN", "")
WORKER_ID = os.environ.get("WORKER_ID", "runpod-worker")


def log_config():
    """Print (once, at boot) where status reports go — visible in RunPod stdout."""
    if not CHAT_API_URL:
        print("[reporter] WARNING: CHAT_API_INTERNAL_URL empty — status reports DISABLED", flush=True)
        return
    print(f"[reporter] status -> {CHAT_API_URL}/internal/render-events (worker={WORKER_ID})", flush=True)
    if not INTERNAL_TOKEN:
        print("[reporter] WARNING: INTERNAL_TOKEN is empty — chat-api will reject reports (401)", flush=True)


def _post(evt):
    """One try: (status code, answer), or (None, {}) when render-plane wasn't reached."""
    if not CHAT_API_URL:
        return 200, {}
    try:
        r = requests.post(
            f"{CHAT_API_URL}/internal/render-events",
            json={"workerId": WORKER_ID, **evt},
            headers={"content-type": "application/json", "x-internal-token": INTERNAL_TOKEN},
            timeout=10,
        )
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, {}
    except Exception as e:  # noqa: BLE001 - never let a report crash a render
        print(
            f"[reporter] status report failed ({evt.get('status', 'heartbeat')} {evt.get('jobId')}): {e}",
            flush=True,
        )
        return None, {}


def report(evt):
    """Best-effort. Returns render-plane's answer: `finished` says the job needs no render."""
    return _post(evt)[1]


def report_final(evt):
    """Sent until render-plane answers. A 4xx is its answer too (a job it never had, a bad token):
    sending it again can't change that, and a job render-plane does have is still safe, because
    the heartbeats stop and it looks for this render in GCS."""
    delay = 2
    while True:
        status, _ = _post(evt)
        if status is not None and status < 500:
            return
        print(f"[reporter] {evt.get('status')} for {evt.get('jobId')} not accepted ({status}), retrying in {delay}s", flush=True)
        time.sleep(delay)
        delay = min(delay * 2, 60)


_held = set()
_held_lock = threading.Lock()


def start_heartbeat(job_id):
    with _held_lock:
        _held.add(job_id)


def stop_heartbeat(job_id):
    with _held_lock:
        _held.discard(job_id)


def _heartbeats():
    interval = int(os.environ.get("RENDER_HEARTBEAT_MS") or 30_000) / 1000
    while True:
        time.sleep(interval)
        with _held_lock:
            held = list(_held)
        for job_id in held:
            _post({"jobId": job_id, "heartbeat": True})


threading.Thread(target=_heartbeats, name="heartbeat", daemon=True).start()
