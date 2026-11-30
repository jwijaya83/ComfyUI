"""Persist a finished render and return the value chat-api stores in
render_jobs.output_url. Python port of render-worker/src/storage.js. The file keeps the
type ComfyUI wrote (an LTX .mp4, a Krea 2 .png, Music 3's .flac, a refmod's .safetensors):
a picture goes to the image-response bucket, a refmod to the refmod bucket, anything else
to the response bucket. One delivery path per worker, never a choice at upload time:

  1. GCS    — when a response bucket + credentials are configured, upload and return
     the DURABLE `gs://bucket/object` ref. chat-api signs a fresh short-lived read url
     from it on every read (dto.signedMediaUrl), so what we store never expires. This
     is the only path that works for a REMOTE worker sharing no volume with chat-api —
     which is the whole point of "run this image anywhere" — so it's the default.
  2. LOCAL  — when GCS isn't configured and MEDIA_DIR is set (a volume shared with
     chat-api), write the file there and build `PUBLIC_BASE/media/<file>`. chat-api
     re-serves that path.

A worker with NEITHER configured cannot deliver its output at all, so we raise rather
than report a `completed` job whose url nobody can fetch.

A FAILED UPLOAD NEVER COSTS THE RENDER. `deliver` hands the file to the upload queue, a
thread here that tries it, puts it back on failure and tries again a moment later, for
as long as it takes, with no local-disk fallback: a worker on another host would report
a url render-plane can't serve, and the credit would settle for a picture nobody gets.
The job's heartbeats go on meanwhile, so render-plane doesn't send it to another worker.
The GPU moves on to the next job while the file uploads; the consumer stops taking jobs
at UPLOAD_QUEUE_MAX files (uploads can't land, so rendering more only fills memory).
"""
import mimetypes
import os
import queue
import threading
import time

import gcs
from config import MEDIA_DIR, PUBLIC_BASE, UPLOAD_RETRY_MAX_S


def describe():
    """Human-readable delivery target for the boot log."""
    bucket = gcs.response_bucket()
    if gcs.enabled(bucket):
        return f"gcs gs://{bucket} (pictures gs://{gcs.image_response_bucket()})"
    if MEDIA_DIR:
        return f"local {MEDIA_DIR} -> {PUBLIC_BASE}/media"
    return "(none configured — renders cannot be delivered)"


def _save_local(data, filename):
    os.makedirs(MEDIA_DIR, exist_ok=True)
    with open(os.path.join(MEDIA_DIR, filename), "wb") as f:
        f.write(data)
    return f"{PUBLIC_BASE}/media/{filename}"


def save_output(data, filename):
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    if filename.endswith(".safetensors"):
        bucket = gcs.refmod_bucket()
    else:
        bucket = gcs.image_response_bucket() if content_type.startswith("image/") else gcs.response_bucket()
    if gcs.enabled(bucket):
        gs_uri = gcs.upload_video(data, filename, content_type=content_type, bucket=bucket)
        print(f"⬆ {filename} -> {gs_uri}", flush=True)
        return gs_uri

    if MEDIA_DIR:
        return _save_local(data, filename)

    raise RuntimeError(
        "no delivery configured: set MEDIA_DIR (a volume shared with chat-api) "
        "or a GCS response bucket + credentials"
    )


# --- the upload queue ---------------------------------------------------------
_uploads = queue.Queue()


def deliver(data, filename, then):
    """Queue a finished render. `then(output_url)` runs once it has landed."""
    _uploads.put({"data": data, "filename": filename, "then": then, "delay": 2, "not_before": 0})


def pending():
    """Files still on their way, the one being uploaded included."""
    return _uploads.unfinished_tasks


def _drain():
    while True:
        item = _uploads.get()
        try:
            wait = item["not_before"] - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            try:
                output_url = save_output(item["data"], item["filename"])
            except Exception as e:  # noqa: BLE001 - back on the queue, whatever it was
                print(f"⚠ upload of {item['filename']} failed, retrying in {item['delay']}s: {e}", flush=True)
                item["not_before"] = time.monotonic() + item["delay"]
                item["delay"] = min(item["delay"] * 2, UPLOAD_RETRY_MAX_S)
                _uploads.put(item)
                continue
            item["then"](output_url)
        except Exception as e:  # noqa: BLE001 - one job must not stop the others uploading
            print(f"[upload] {item['filename']}: {e}", flush=True)
        finally:
            _uploads.task_done()


threading.Thread(target=_drain, name="upload", daemon=True).start()


if __name__ == "__main__":
    # python storage.py: an upload that fails twice lands on its third try, and pending() counts it.
    calls = []

    def flaky(data, filename, content_type=None, bucket=None):
        calls.append(filename)
        if len(calls) < 3:
            raise OSError("network down")
        return f"gs://{bucket}/{filename}"

    gcs.enabled = lambda bucket=None: True
    gcs.upload_video = flaky
    landed = []
    done = threading.Event()
    deliver(b"x", "chat_check.png", lambda url: (landed.append(url), done.set()))
    assert pending() == 1
    assert done.wait(15), "the upload never landed"
    assert len(calls) == 3 and landed == [f"gs://{gcs.image_response_bucket()}/chat_check.png"], (calls, landed)
    print("storage.py: ok")
