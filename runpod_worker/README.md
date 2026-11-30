# runpod_worker — ComfyUI + render handler, one portable image

Bundles this ComfyUI install (prebuilt venv w/ compiled SageAttention, custom nodes)
**and** a Python render handler into a single container; models are fetched at boot, not
baked (see [Model caching](#model-caching-models-are-not-baked-in)). It is the Python
port of `ai-chat/services/render-worker` (render.js / comfyui.js / workflowLoader.js /
storage.js / callback.js / consumer.js), and it **replaces** that service — see
`ai-chat/services/render-worker/CLAUDE.md`.

**This is ai-chat's render pool.** Because ComfyUI ships inside the image and the worker
*pulls* its jobs, adding render capacity is just "run another copy pointed at
production" — on this box, a second GPU machine, RunPod, any cloud. No inbound port, no
separately-deployed ComfyUI to wire up, nothing to register with chat-api.

## Three ways it takes work (`QUEUE_DRIVER`)

| value | intake |
|---|---|
| `redis` | Drains ai-chat's main render queue: the `render:high` / `render:low` Redis Streams, as one member of the shared `renderers` consumer group. Priority high→low, at-least-once. A dead worker's job is sent again by render-plane, from its row. |
| `runpod` | RunPod Serverless — `runpod.serverless.start` polls RunPod's queue outbound. |
| `http` | chat-api POSTs a single job to `:RENDER_PORT/render` (guarded by `INTERNAL_TOKEN`). |

All three run the same render path and report to the same chat-api webhook.
`GET :RENDER_PORT/health` is always up. `MOCK_COMFY=1` renders with ffmpeg instead of the
GPU (ComfyUI isn't even booted) — the way to smoke-test wiring without a GPU.

## How it runs

`entrypoint.sh` boots ComfyUI in the background via `source runComfy` (its own venv),
then starts `handler.py` on a **separate** `/opt/handler-venv` (no torch). The handler
waits for ComfyUI on `127.0.0.1:8188`, then starts whichever intake `QUEUE_DRIVER`
selects. Per job it renders, delivers the MP4 (GCS when configured, else a shared media
dir — see `MEDIA_DIR` below), and reports status to chat-api's
`/internal/render-events` webhook.

## Run it

**As part of the ai-chat stack** (the normal path — builds from this checkout and wires
it to Postgres/Redis/chat-api automatically):

```bash
cd ../ai-chat
sudo ./scripts/setup-nvidia-docker.sh    # once: give docker GPU access
docker compose up -d --build comfy-worker
docker compose up --scale comfy-worker=2  # more GPUs = more workers
```

**As an extra worker anywhere else**, against a running deployment:

```bash
docker run --gpus all \
  -e QUEUE_DRIVER=redis -e REDIS_URL=redis://<prod-redis>:6379 \
  -e CHAT_API_INTERNAL_URL=https://api.example.com -e INTERNAL_TOKEN=<chat-api's> \
  -e GCS_BUCKET_RESPONSE=video-response -e GCS_KEY_FILE=/secrets/gcs-key.json \
  -e WORKER_ID=gpu-box-2 \
  -v /path/to/models:/opt/ComfyUI/models -v /path/to/key.json:/secrets/gcs-key.json:ro \
  <registry>/comfy-runpod:latest
```

It dials out, joins the group, and starts claiming jobs. Since it shares no volume with
chat-api, **GCS is what makes its output reachable** — the worker refuses to boot with
neither a GCS bucket nor a `MEDIA_DIR`, rather than failing after a GPU render.

## Build (for pushing to a registry / RunPod)

Build context is the ComfyUI checkout root:

```bash
cd /media/justin-wijaya/7d3e3892-cb10-43b8-83b4-a35e3cdf9ab0/justin/Workspace/ComfyUI
DOCKER_BUILDKIT=1 docker build -t <registry>/comfy-runpod:latest .
docker push <registry>/comfy-runpod:latest
```

Then either pull it on another GPU box (above) or create a RunPod **Serverless** endpoint
from it (GPU filter = Ada, see caveats) and POST jobs to
`https://api.runpod.ai/v2/<endpoint>/run`.

## Job input contract (`event["input"]`)

What chat-api's `runpod` queue driver sends. The asset fields (`referenceImageUrl`,
`sourceVideoUrl`, `personaReferenceUrl`) are **public download URLs** the worker GETs
directly: chat-api serves them from `PUBLIC_BASE/internal/…` with `INTERNAL_TOKEN` in
the `?t=` query string, so the worker needs no chat-api credentials or headers (it
never calls back for files, and no GCS is required on the chat-api side).

| field | required | notes |
|---|---|---|
| `jobId` | ✓ | render_jobs row id; used in status reports + output filename |
| `workflow` | ✓ | `basic_workflow` \| `latent_injection` \| `seed_workflow` |
| `positive` | ✓* | the ComfyUI prompt (falls back to `dialogue`) |
| `dialogue` | | spoken line; fallback prompt for non-seed turns |
| `durationSeconds` | | snapped to LTX 8n+1 frame count |
| `loraName` | | persona LoRA |
| `chatId` | | output filename prefix `ltx23/chat_<id>` |
| `personalitySlug` | | naming / logging |
| `useReferenceImage` | | default true |
| `referenceImageUrl` | | i2v reference (chat-api picks from the pool) |
| `sourceVideoUrl` (+`sourceSeedId`) | | latent injection (reuse) |
| `personaReferenceUrl` | | seed-gen IC-LoRA sheet |

Returns `{ jobId, status, outputUrl }`; also reports the same to the webhook. `outputUrl`
is the **durable `gs://bucket/object` ref** (never expires); chat-api stores it and mints a
fresh short-lived signed read url from it on every read.

## Required env

Every name below matches what `ai-chat/services/render-worker` used, so this image is a
drop-in replacement for that service's compose environment block.

### Intake + delivery

| var | purpose |
|---|---|
| `QUEUE_DRIVER` | `redis` (join the shared render pool) \| `runpod` (default) \| `http` |
| `REDIS_URL` | `redis` driver: where the `render:<lane>` streams live |
| `QUEUE_STREAM_PREFIX` / `RENDER_LANES` / `RENDER_GROUP` | must match chat-api's (`render` / `high,low` (+ `scene-high,scene-low` for H3, + `studio,scene-studio` last for the story studio) / `renderers`) or you drain the wrong queue |
| `RENDER_CONCURRENCY` | jobs at a time (**1 per GPU**). Global ceiling = instances × this |
| `RENDER_HEARTBEAT_MS` | how often it tells render-plane it's still on a job (default 30000). Silence is how render-plane knows it died: keep render-plane's `RENDER_HEARTBEAT_STALE_MS` at 3 × this |
| `UPLOAD_RETRY_MAX_S` / `UPLOAD_QUEUE_MAX` | a failed upload is retried until it lands, up to this long between tries (60); it stops taking jobs with this many files waiting (4) |
| `MEDIA_DIR` | shared volume with chat-api (it re-serves `/media`). A REMOTE worker leaves this unset and delivers via GCS |
| `PUBLIC_BASE` | url base for the `MEDIA_DIR` path — the **chat-api the client reaches**, not this worker |
| `MOCK_COMFY` | `1` = ffmpeg render, no GPU, ComfyUI never boots |
| `RENDER_PORT` | `/health` + the `http` intake (default 8080) |
| `GPU_LEASE`, `GPU_LEASE_KEY`, `OLLAMA_HOST` | single-GPU box only: serialize against ai-chat's llm-worker. Leave off on a dedicated GPU |

### Reporting + storage

| var | purpose |
|---|---|
| `CHAT_API_INTERNAL_URL` | chat-api base — status webhooks **and** the fallback fetch for assets that didn't arrive as urls |
| `INTERNAL_TOKEN` | must match chat-api's `INTERNAL_TOKEN` |
| `RUNPOD_SECRET_gcs_api_key` *or* `GCS_SA_KEY_JSON` | **the only GCS var you must set.** SA key JSON pasted inline (V4 signing needs the SA key). RunPod exposes the `gcs_api_key` secret to the worker under `RUNPOD_SECRET_gcs_api_key` automatically. |
| `GCS_KEY_FILE` *or* `GOOGLE_APPLICATION_CREDENTIALS` | alternative to the above: path to an SA key file (used for local testing) |
| `GCS_BUCKET` (or `GCS_BUCKET_RESPONSE`) | response bucket — per-turn renders (**default `video-response`**) |
| `GCS_BUCKET_IMAGE_RESPONSE` | where a finished picture (a Krea 2 job) goes (**default `image-response`**) |
| `GCS_SEED_BUCKET` (or `GCS_BUCKET_SEED`) | seed-video bucket (**default `video-seed`**); unset → falls back to `GCS_BUCKET` |
| `GCS_PREFIX` | object prefix (default `renders`). **Set it EMPTY when replacing render-worker** — that service wrote at the bucket root, and a prefix would split one bucket across two layouts |
| `GCS_SIGN` | `1` (default) — signs the local `selftest` probe url; does **not** affect delivery (renders always return a durable `gs://` ref chat-api signs on read) |

The two bucket names are **baked as defaults** (this deployment's canonical buckets in
project `aichat-500601`), so the endpoint normally only needs the creds secret set.
Creds resolve in order: `GOOGLE_APPLICATION_CREDENTIALS` → `GCS_KEY_FILE` (both paths)
→ inline JSON in `GCS_SA_KEY_JSON` → `RUNPOD_SECRET_gcs_api_key` (written to a temp file
we sign from). The SA `gcs-api-user@aichat-500601.iam.gserviceaccount.com` needs
`roles/storage.objectAdmin`.

**Boot fail-fast:** the handler validates delivery at startup and refuses to serve (the
process exits → the orchestrator recycles it) — so a misconfig is caught immediately
instead of after a GPU render fails at upload. With a GCS bucket set it runs
`gcs.log_config()`, which requires a resolvable SA private key; with no GCS it accepts a
shared `MEDIA_DIR` instead; with **neither** it exits. Creds are checked offline only (no
`bucket.exists()` probe, since `objectAdmin` lacks `storage.buckets.get`).
| `WORKER_ID`, `JOB_MAX_ATTEMPTS`, `COMFY_READY_TIMEOUT` | optional |
| `HF_TOKEN` | optional — the manifest repo (`jwijaya17/aichat`) is PUBLIC, so unset is fine; set only for a gated repo |
| `MODELS_MANIFEST` | override the model manifest path (e.g. point at one on the volume) |

## Model caching (models are NOT baked in)

**Nothing under `models/` is baked into the image** — every file, including the persona
LoRAs, comes from **RunPod's Model Caching** at boot (~42 GB), keeping the image ~16 GB
instead of ~65 GB. (The image runs the **per-turn** render path — `basic_workflow` /
`latent_injection`. The admin seed-video workflow runs on the host, so its 384 LoRA +
IC-LoRA are intentionally not fetched here.)

**1. Enable Model Caching on the endpoint** and add the **one** PUBLIC repo
`jwijaya17/aichat` (every file lives under it, so a single cache entry covers them all;
RunPod pre-downloads it to `/runpod-volume/huggingface-cache/hub` before the worker starts):

| file (flat in repo) | → linked into (`target`) | size |
|---|---|---|
| `ltx-2.3-22b-distilled-1.1_transformer_only_int8_convrot.safetensors` | `models/diffusion_models/` | 21.5 GB |
| `gemma_3_12B_it_fp8_scaled.safetensors` | `models/text_encoders/` | 13.2 GB |
| `ltx-2.3_text_projection_bf16.safetensors` | `models/text_encoders/` | 2.3 GB |
| `LTX23_video_vae_bf16.safetensors` | `models/vae/` | 1.5 GB |
| `LTX23_audio_vae_bf16.safetensors` | `models/vae/` | 0.4 GB |
| `LTX2.3_Crisp_Enhance.safetensors` | `models/loras/` | 0.7 GB |
| persona LoRAs (3×) | `models/loras/` | 2.0 GB |

The repo is **flat** but the targets are not, so a manifest `filename` never has a subdir
while its `target` usually does — that is expected, not a typo.

The diffusion model is **transformer-only**, so unlike the old `ltx-2.3-22b-dev-fp8`
checkpoint it bundles no VAE and no text-encoder projection — hence the separate VAE ×2 and
text-projection entries (mirrored into this repo from `Kijai/LTX2.3_comfy`). It is also
already the **distilled 1.1** weights, so the dynamic distilled LoRA the old templates
stacked on top is gone from the manifest.

**2. At boot**, `fetch_models.py` reads `models_manifest.json`, resolves each file from
the HF cache (`HF_HOME=/runpod-volume/huggingface-cache`, a cache HIT when RunPod
pre-cached it), and symlinks it to the exact path the workflows reference. To add/change
a model, edit `models_manifest.json` (`repo_id` + `filename` + `target`).

Notes: `jwijaya17/aichat` is PUBLIC, so **no `HF_TOKEN` is needed**. Without managed caching,
attach a network volume at `/runpod-volume` and the first boot downloads there and
persists (`fetch_models.py`'s `hf_hub_download` pulls only the listed files, not whole
repos). Increase the endpoint **Container Disk to ≥ 20 GB**.

## Wire / verify GCS upload locally (before deploying)

The handler deps (incl. `google-cloud-storage`) install into a throwaway `.venv` here
(gitignored, excluded from the image), mirroring the container's `/opt/handler-venv`:

```bash
cd runpod_worker
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
export GCS_KEY_FILE=~/Downloads/aichat-500601-XXXX.json   # your local SA key file

# Prove creds + bucket + V4 signing round-trip (uploads a tiny object, GETs it, deletes it):
./.venv/bin/python gcs.py selftest --bucket video-response
./.venv/bin/python gcs.py selftest --bucket video-seed

# Upload a real file and print its signed URL:
./.venv/bin/python gcs.py upload path/to/seed.mp4 --bucket video-seed
```

To rehearse the RunPod path (secret injected as an env var, no key file), set
`RUNPOD_SECRET_gcs_api_key="$(cat …key.json)"` and unset `GCS_KEY_FILE` /
`GOOGLE_APPLICATION_CREDENTIALS` before running `selftest`.

## Local smoke test (handler logic, against a running ComfyUI)

```bash
/opt/handler-venv/bin/python handler.py --test_input '{"input":{"jobId":"t1","workflow":"basic_workflow","positive":"a calm portrait, soft light","durationSeconds":4,"useReferenceImage":false}}'
```

## Caveats (READ before deploying)

1. **GPU architecture.** SageAttention 2.2.0 is compiled for the build host (RTX 4080 =
   Ada, sm_89). Run the endpoint on **Ada** GPUs (RTX 4090/4080, L4, L40/L40S) or the
   compiled kernels may not load. Other archs (A100 sm_80, H100 sm_90) need SageAttention
   rebuilt for them.
2. **Driver / CUDA 13.** torch is `cu130`; the RunPod host driver must support CUDA 13.
3. **Image size (~16 GB).** All ~42 GB of models (diffusion model, text encoders, VAEs,
   LoRAs) are fetched from the HF cache at boot (see Model caching); only code + venv are
   baked in.
4. **Cold start.** First job after scale-to-zero pays ComfyUI boot + loading the models
   from the cache volume (network-volume read latency for ~42 GB). Use RunPod FlashBoot
   and/or 1 active worker for latency-sensitive traffic.
5. **chat-api side is wired (push).** Set `QUEUE_DRIVER=runpod` + `RUNPOD_ENDPOINT_ID` +
   `RUNPOD_API_KEY` on chat-api and it POSTs each job to this endpoint's `/run`. Asset
   URLs are PUBLIC chat-api URLs (`PUBLIC_BASE/internal/…?t=INTERNAL_TOKEN`), so
   `PUBLIC_BASE` must be reachable from RunPod and `INTERNAL_TOKEN` must match.
6. **`seed_workflow.json` is not runnable in this image.** It still loads the old
   `ltx-2.3-22b-dev-fp8` checkpoint plus the 384 distilled LoRA and
   `ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors`, none of which are in the manifest —
   by design, since the admin seed-video path runs on the host. Only `basic_workflow` and
   `latent_injection` are served here.
