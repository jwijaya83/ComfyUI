"""QUEUE_DRIVER=redis — drain ai-chat's MAIN render queue.

Python port of render-worker/src/consumer.js, with the same guarantees. Many workers
share ONE consumer group (`renderers`) across the per-lane streams (render:high,
render:low); each job is delivered to exactly one of them. That is what makes this
image horizontally scalable: point REDIS_URL at production and the box joins the pool —
no registration, no config on the chat-api side, no redeploy. Stop it and its share of
the work is simply picked up by whoever is left.

  Priority      render:high is read before render:low on every pass (paid/admin lane
                first); when everything is idle we BLOCK across all lanes so the loop
                doesn't spin.
  At-least-once A job stays in the group's pending list until render-plane has its
                terminal report (process_job's on_settled). Only then is it ACKed and
                deleted, so a stream holds only what is still waiting or running.
  Crash recovery Nothing here: render-plane's render_jobs row is the queue. A worker that
                dies stops heartbeating, and render-plane's sweep sends the job again from
                its row, up to RENDER_MAX_ATTEMPTS (ai-chat render-plane reaper.js).
  Concurrency   RENDER_CONCURRENCY jobs at a time (keep at 1 per GPU). The GLOBAL render
                ceiling is (instances) x RENDER_CONCURRENCY; demand above it waits in
                the stream — latency, not cost.
"""
import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import config
import storage


def _stream_for(lane):
    return f"{config.QUEUE_STREAM_PREFIX}:{lane}"


def _job_from(fields):
    """Stream entries carry the job as a single JSON `job` field (chat-api's
    renderQueue.js: XADD … 'job' <json>)."""
    raw = (fields or {}).get("job")
    if not raw:
        raise ValueError("stream entry has no 'job' field")
    return json.loads(raw), raw


class _Slots:
    """In-flight counter guarding RENDER_CONCURRENCY across the worker threads."""

    def __init__(self, limit):
        self.limit = limit
        self._used = 0
        self._lock = threading.Lock()

    @property
    def free(self):
        with self._lock:
            return self.limit - self._used

    def take(self):
        with self._lock:
            self._used += 1

    def give_back(self):
        with self._lock:
            self._used -= 1


def start_consumer(process_job):
    """Block forever draining the lane streams. `process_job(job)` is the shared render
    entry point (handler.process_job) — identical to what the runpod/http intakes call."""
    import redis as redis_lib

    # socket_timeout MUST exceed the blocking read's BLOCK window. redis-py applies a
    # default (5s in redis-py 8.x) which the idle XREADGROUP ... BLOCK RENDER_BLOCK_MS
    # then races: the socket times out at the same moment the server is about to reply
    # nil, so every idle cycle raised TimeoutError, hit the loop's error branch and slept
    # a second. Be explicit rather than inheriting whatever the installed version defaults
    # to — the margin also keeps the connection from tripping on a slow broker.
    client = redis_lib.Redis.from_url(
        config.REDIS_URL,
        decode_responses=True,
        socket_timeout=config.RENDER_BLOCK_MS / 1000.0 + 15,
        socket_connect_timeout=10,
        health_check_interval=30,
    )
    # MUST be unique per instance: every container is PID 1, so pid alone collides.
    consumer_name = os.environ.get("CONSUMER_NAME") or f"{config.WORKER_ID}-{socket.gethostname()}-{os.getpid()}"

    def ensure_groups():
        """The group on each lane (MKSTREAM creates an empty stream). From "0": every entry in
        a stream is a job still waiting, so a group made late must still deliver what is there."""
        for lane in config.RENDER_LANES:
            try:
                client.xgroup_create(_stream_for(lane), config.RENDER_GROUP, id="0", mkstream=True)
            except redis_lib.exceptions.ResponseError as e:
                if "BUSYGROUP" not in str(e):
                    raise

    ensure_groups()

    print(
        f"comfy-worker '{config.WORKER_ID}' consuming [{', '.join(config.RENDER_LANES)}] "
        f"group={config.RENDER_GROUP} consumer={consumer_name} "
        f"concurrency={config.RENDER_CONCURRENCY} -> chat-api {config.CHAT_API_URL}",
        flush=True,
    )

    slots = _Slots(config.RENDER_CONCURRENCY)
    pool = ThreadPoolExecutor(max_workers=config.RENDER_CONCURRENCY, thread_name_prefix="render")

    def run(lane, entry_id, fields):
        """Render one entry. Its slot frees when the file is queued for upload; the ACK waits
        for render-plane to have its report. A job we can't parse is ACKed at once, or it
        would sit in the stream forever."""
        slots.take()

        def ack():
            try:
                client.xack(_stream_for(lane), config.RENDER_GROUP, entry_id)
                client.xdel(_stream_for(lane), entry_id)
            except Exception as e:  # noqa: BLE001 - the job is finished, the entry is only clutter
                print(f"[consumer] couldn't ack {lane} {entry_id}: {e}", flush=True)

        def task():
            try:
                job, _ = _job_from(fields)
                process_job(job, on_settled=ack)
            except Exception as e:  # noqa: BLE001 - never let one job kill the loop
                print(f"[consumer] {lane} {entry_id}: {e}", flush=True)
                ack()
            finally:
                slots.give_back()

        pool.submit(task)

    def read_new(count):
        """High lane first (non-blocking); if every lane is empty, block across all."""
        for lane in config.RENDER_LANES:
            res = client.xreadgroup(
                config.RENDER_GROUP, consumer_name, {_stream_for(lane): ">"}, count=count,
            )
            if res and res[0][1]:
                return [(lane, res[0][1])]
        try:
            res = client.xreadgroup(
                config.RENDER_GROUP, consumer_name,
                {_stream_for(lane): ">" for lane in config.RENDER_LANES},
                count=count, block=config.RENDER_BLOCK_MS,
            )
        except redis_lib.exceptions.TimeoutError:
            return None  # idle window elapsed — not an error, just no work
        if not res:
            return None
        return [(stream[len(config.QUEUE_STREAM_PREFIX) + 1:], entries) for stream, entries in res]

    while True:
        try:
            available = slots.free
            # Uploads that can't land: rendering more would only fill memory.
            if available <= 0 or storage.pending() >= config.UPLOAD_QUEUE_MAX:
                time.sleep(0.05)
                continue

            batches = read_new(available)
            if not batches:
                continue
            for lane, entries in batches:
                for entry_id, fields in entries:
                    run(lane, entry_id, fields)
        except Exception as e:  # noqa: BLE001 - a broker blip must not kill the worker
            print(f"[consumer] loop error: {e}", flush=True)
            time.sleep(1)
            # A Redis that was wiped has lost the groups too.
            if "NOGROUP" in str(e):
                ensure_groups()
