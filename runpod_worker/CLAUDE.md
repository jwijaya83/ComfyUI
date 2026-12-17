# CLAUDE.md — runpod_worker (THE render worker)

One image = this ComfyUI install + a Python render handler. It **is** ai-chat's render
pool: it replaced `ai-chat/services/render-worker` (now deprecated), of which it is a
faithful Python port — same job descriptor, same status webhook, same queue semantics.
Human-facing deploy docs live in [README.md](README.md); this file is the orientation for
working on the code.

*(The directory name is historical — RunPod is now just one of three intakes. Renaming it
would break the Dockerfile/entrypoint paths and any deployed endpoint, so it stays.)*

## What it is

- A single container bundling the ComfyUI install (code, custom nodes, and a venv **built
  from source in the image** by `../install.sh`, including a compiled SageAttention)
  **plus** the handler on a separate, torch-free `/opt/handler-venv`.
- **THE POINT: ComfyUI and the worker ship together, and the intake is OUTBOUND.** The
  old split (a Node worker pointed at a `COMFYUI_HTTP` someone else deployed) meant new
  render capacity was a two-part manual setup. Here, capacity is "run this container
  somewhere with a GPU, with `REDIS_URL` + `CHAT_API_INTERNAL_URL` + `INTERNAL_TOKEN`
  pointed at production" — it joins the shared consumer group and starts claiming jobs.
  Nothing to register; **no inbound port required**; stop it and its work goes back to
  the queue. Local box, RunPod, any GPU cloud — same image, same behaviour.
- Per job: `build_workflow` patches the workflow template → submit to ComfyUI
  (`comfy_client.py`) → deliver the MP4 (`storage.py`: GCS and/or a shared media dir) →
  report status to chat-api's `/internal/render-events` webhook (`reporter.py`).

## The three intakes (`QUEUE_DRIVER`, see `config.py`)

| | what it does | used by |
|---|---|---|
| `redis` | Drain ai-chat's **main render queue** — the per-lane Redis Streams (`render:high`, `render:low`) as a member of the shared `renderers` consumer group. Priority high→low, at-least-once with `XACK` once render-plane has the terminal report. Crash recovery is render-plane's, from its row. | the in-compose `comfy-worker`, and any extra GPU box you point at the same Redis |
| `runpod` | `runpod.serverless.start` polls RunPod's own queue outbound; jobs arrive as `{"input": <job>}`. | a RunPod Serverless endpoint |
| `http` | chat-api POSTs one job to `:RENDER_PORT/render` (token-guarded). | the no-broker local profile |

All three call the **same `process_job()`** and report to the same webhook, so behaviour
is identical whichever way work arrives. `MOCK_COMFY=1` swaps the GPU render for an
ffmpeg one (`mock.py`) and the entrypoint then skips booting ComfyUI entirely — that's
how the queue path is smoke-tested on a box with no GPU.

## Boot sequence (`entrypoint.sh`)

1. Unless `MOCK_COMFY=1`: `fetch_models.py` resolves the foundation models from the HF
   cache and symlinks them into `models/` (**fatal** on failure — no models, no renders).
   `FETCH_MODELS=0` skips it when `models/` is bind-mounted from a tree that has them.
2. ComfyUI boots in the background (`source runComfy`, its own venv).
3. `handler.py` (handler-venv) logs config, validates that a **delivery path exists**
   (`_check_delivery`: GCS credentials hard-validated when a bucket is set, else a shared
   `MEDIA_DIR`; neither → exit) — better to recycle now than to burn a GPU render and
   discover it at upload time — then waits for `127.0.0.1:8188` and starts the intake
   its `QUEUE_DRIVER` selects.

## Module map

- `handler.py` — the shared render path: `_resolve_assets` → `build_workflow` → submit →
  `storage.deliver` → report, with `JOB_MAX_ATTEMPTS` retries of the render. **Never raises**: on
  exhaustion it reports `failed` and returns. It asks first (`report` answers `finished`), so a job
  sent again that has already finished gets no GPU. `on_settled` (the redis intake's ACK) runs once
  render-plane has the terminal report, and the GPU moves on as soon as the file is queued; with no
  `on_settled` (RunPod, http) it waits, because a RunPod worker can be taken away once its handler returns.
  `main()` dispatches on `QUEUE_DRIVER`; `handler(event)` is the RunPod entry point.
- `config.py` — every knob, with **the same env names render-worker used**, so this image
  is a drop-in replacement for that service's docker-compose environment block.
- `queue_consumer.py` — the Redis Streams consumer (port of `consumer.js`). One group
  across all instances; `RENDER_CONCURRENCY` jobs at a time via a thread pool. ACKs and deletes an
  entry only once render-plane has its terminal report, so a stream holds only what is still waiting
  or running. **Nothing here reclaims**: render-plane's row is the queue, and its sweep sends a dead
  worker's job again (ai-chat render-plane `reaper.js`). Stops taking jobs at `UPLOAD_QUEUE_MAX`
  finished files waiting to upload. Consumer name is `${WORKER_ID}-${hostname}-${pid}` — must be
  unique per instance (every container is PID 1, so pid alone collides).
- `http_server.py` — `GET /health` (the compose healthcheck, always up on every intake)
  and the `QUEUE_DRIVER=http` `POST /render` intake.
- `storage.py` — `save_output()` (port of `storage.js`): the file keeps the type ComfyUI
  wrote, as `chat_<jobId>.<ext>` (`handler._pick_output` takes the job's `kind` of output by
  its filename's media type — ComfyUI files a `SaveVideo` under `"images"`, so the key can't
  tell). A picture goes to `GCS_BUCKET_IMAGE_RESPONSE` (`image-response`), a refmod (a
  `.safetensors`, ai-chat milestone D) to `GCS_BUCKET_REFMOD` (`refmods`), anything else to
  the response bucket. It uploads to the GCS bucket when configured, returning the **durable `gs://` ref** chat-api signs on
  read; `MEDIA_DIR` (a volume shared with chat-api, which re-serves it at `/media`) is
  only used when GCS isn't configured, **never as a fallback**: a worker on another host would report
  a url nobody can serve. **The upload queue** (`deliver`): a thread uploads each finished file, puts
  a failed one back and tries again a moment later (2 s doubling to `UPLOAD_RETRY_MAX_S`), for as long
  as it takes, with the job's heartbeats going on. `python storage.py` is its self-check.
- `mock.py` — `MOCK_COMFY=1`: a real playable file from ffmpeg, no GPU (port of `mock.js`):
  an MP4, a PNG for a job of `kind: "image"`, a short FLAC tone for `kind: "audio"`, and a
  stub `.safetensors` for `kind: "latent"` (a refmod; it reads as no refmod, so a scene given
  it just misses).
- `gpu_lease.py` — the cross-service Redis mutex + Ollama eviction (port of `gpuLease.js`
  + `freeOllama.js`), for a single-GPU box where ComfyUI shares the card with ai-chat's
  llm-worker. Off by default; on RunPod the GPU is ours alone. **Keep in sync with the
  two JS copies.**
- `workflow_builder.py` — `build_workflow(name, …)`: load `workflows/<name>.json`, patch
  the nodes its `<name>.meta.json` sidecar names (prompt, lora, frames/fps, reference,
  save). The prompt goes into `text`, or `value` on a primitive text box (H3's 138);
  `durationNode` takes the length in seconds (H3 snaps its own frames); the job's
  `loraStrength` goes into the `loraNode`'s `strength_model` (Krea 2 switches her LoRA per
  picture); the job's `megapixels` (ai-chat `KREA2_MEGAPIXELS`) into the `megapixelsNode`
  ResolutionSelector of a fresh Krea 2 picture, overridden by a job's `width`/`height`;
  and the job's `seed`, ONLY when it sends one, into every `seedNodes` node — a
  job without one keeps the template's fixed seed (only a picture drawn again after a
  rejection sends one). A scene's pictures (`refImages: [{ url, name }]` on the job,
  downloaded and uploaded in order by `handler._upload_ref_images`, INSTEAD of the one
  conditioning input) are wired through `refImageNode` + `refImageLoaders`: for N pictures,
  `ref_images.ref_image_0…N-1` point at the first N loaders, every other `ref_image_*` key
  is removed, and the leftover loaders are dropped from the graph (ComfyUI would otherwise
  look for the export's test pictures they name). Their order is the prompt's
  `<Picture N>` numbering. An EMPTY `refImages` list wires none and drops every loader; only a
  call with no list keeps the template's own wiring. A scene's reference VIDEOS (`refVideos: [{ url, name }]`, ai-chat
  milestone D) are fetched the same way and wired through `refVideoLoaders` (three
  `VHS_LoadVideo`, 24 fps, capped at 124 frames, so H3 never cuts one): video i's frames on
  `ref_videos.ref_video_i` and its soundtrack on `ref_video_audios.ref_video_audio_i` of the
  same node; unused video loaders are dropped, all three on a job with none. Their order is the
  prompt's `<Video k>`. REFMODS (ai-chat milestone D, `custom_nodes/aichat_refmod` in this
  checkout): a reference's VAE latents and the prepared pixels Qwen3-VL reads (8-bit, exact:
  the H3 node resizes through 8-bit), made once by `MiniMaxH3EncodeRefmod` on the
  `minimax_h3_refmod` template (a `kind: "latent"` job whose `sourceVideoUrl` is the video) or
  `minimax_h3_refmod_image` (the sheet as `referenceImageUrl` into its `LoadImage`, sized as
  `ref_image_size: match` sizes it for the scene canvas: the H3 template's own
  `ResolutionSelector`, unless the job sends `width`/`height`). A scene's reference brings its
  refmod beside it (`refImages`/`refVideos` entries' `refmod: { url, name }`, one that can't be
  fetched is dropped), and on a job with any the builder turns node 136 into
  `MiniMaxH3ReferenceToVideoCached`: the H3 node's reference step with each reference a lazy
  input, run only when its refmod doesn't fit (format, the VAE names the builder copies from
  the loaders, its size at this canvas, its length against the scene). So a fitting reference
  is never loaded, resized or VAE-encoded (`[refmod] hit`), a misfit is (`[refmod] miss <why>`),
  and the conditioning is the H3 node's either way. A job without refmods keeps the H3 node.
  A template with no prompt (the refmod one) leaves out `positivePromptNode`. A job's `caption`
  goes into the `captionNode`'s `value` (Music 3's caption box, ai-chat v1.1.2).
  A story take's voices, guide and plate crop (`refAudios`, `guideImage`, `shotSize`/`shotAngle`,
  ai-chat v1.1.4) and a frame's two leads (`regions`) are the story templates' (Model strategy, below).
  `python workflow_builder.py` runs its assert self-check; the node pack's own (`python
  custom_nodes/aichat_refmod/__init__.py` from the ComfyUI directory, in its venv) checks the
  cached node against ComfyUI's H3 node with stubs, and is the thing to run after a ComfyUI
  update, because the cached node copies the H3 node's reference code.
- `comfy_extras/nodes_krea2_regional_lora.py` (a core node of this fork since 2026-11-29, ai-chat v1.1.4 backlog
  #12) — `Krea2RegionalLoRA`: two people's Krea 2 LoRAs in one picture, each LoRA only on its own person's prompt
  and MASK (forward-time, beside the int8 weights), with a joint-attention mask. `krea2_story_frame_two` uses it
  (Story takes, below). Its test
  (`venv/bin/python -m pytest tests-unit/comfy_extras_test/nodes_krea2_regional_lora_test.py` from the ComfyUI
  directory) is the thing to run after a merge from upstream: it leans on Krea 2's model code (txtfusion, the token
  order) and ComfyUI's bypass LoRA hook.
- `comfy_client.py` — submit + poll ComfyUI over `127.0.0.1:8188`. `watch_prompt()`
  **actively monitors** the render (mirrors render-worker's `comfyui.js`): the WS gives
  fast progress + fast terminal signals (`executing`→null / `execution_success` = done;
  `execution_interrupted` = manual cancel; `execution_error` = node error), interleaved
  with a `/history` + `/queue` poll every `COMFY_POLL_MS` that is the backstop for what
  the WS can't tell us — a job **cancelled/cleared while pending** (gone from both →
  non-retriable), a **ComfyUI crash/restart** (poll fails `COMFY_UNREACHABLE_TRIES` times
  → retriable), or a **wedge** (hard `COMFY_WATCH_TIMEOUT_MS` cap, then `/interrupt`). It
  raises a typed `ComfyWatchError(kind, retriable)`, so a stuck ComfyUI is reported
  `failed` in seconds instead of hanging; `handler.py` skips the retry loop for a
  non-retriable (deliberate) cancel. Env mirrors render-worker: `COMFY_POLL_MS` (5000),
  `COMFY_UNREACHABLE_TRIES` (3), `COMFY_WATCH_TIMEOUT_MS` (30m), `COMFY_POLL_TIMEOUT_MS` (8s).
- `gcs.py` — upload the MP4; returns the **durable `gs://` ref** (never expires — chat-api signs a fresh short-lived read url from it on every read, mirroring render-worker/storage.js; `GCS_SIGN` now gates only the local `selftest` round-trip). Its buckets:
  `GCS_BUCKET` (`video-response`, per-turn), `GCS_BUCKET_IMAGE_RESPONSE` (`image-response`,
  finished pictures) and `GCS_BUCKET_REFMOD` (`refmods`, refmods: a derived cache that can be
  wiped); the first also accepts ai-chat's spelling (`GCS_BUCKET_RESPONSE`) so one env
  vocabulary drives every service. (`GCS_SEED_BUCKET`, the seed library's `video-seed`, went
  with the library, ai-chat 2026-12-02.) Creds resolve
  `GOOGLE_APPLICATION_CREDENTIALS`/`GCS_KEY_FILE` (paths) →
  inline JSON in `GCS_SA_KEY_JSON`/`RUNPOD_SECRET_gcs_api_key` (RunPod injects the
  `gcs_api_key` secret under the latter). Run it directly to wire/verify locally:
  `python gcs.py selftest --bucket <b>` / `python gcs.py upload <file> --bucket <b>`.
  Set **`GCS_PREFIX=""`** when replacing render-worker: that service wrote at the bucket
  root, and the default `renders/` prefix would split one bucket across two layouts.
- `reporter.py` — `POST {CHAT_API_INTERNAL_URL}/internal/render-events` (x-internal-token).
  `report` is best-effort; `report_final` (`completed`, `failed`) is sent until render-plane answers;
  `start_heartbeat` / `stop_heartbeat` keep a thread saying "still on it" every `RENDER_HEARTBEAT_MS`
  for each job held, rendering or uploading.
  Every TERMINAL report (`completed` and `failed`) also carries the cost fields
  ai-chat's render-plane prices the render from (docs/UnitEconomicsDesign.md):
  `gpuSeconds` (render time summed across every attempt — a failed attempt billed the GPU
  too), `coldStart` (the first render in this process pays the model load; the mock never
  does), and `gpuType` / `gpuPool` from `GPU_TYPE` / `GPU_POOL` (`GPU_POOL` defaults to
  `serverless_flex` under `QUEUE_DRIVER=runpod`). The $/hour rates live in render-plane
  (`GPU_RATES_JSON`), so a price change never needs a worker redeploy. Omitted fields are
  NULL there, never an error.
- `bench/batch_bench.py` — NOT product code: the render-batching experiment harness
  (ai-chat docs/RenderBatchingDesign.md, Stage 1). Times a graph end to end, samples VRAM +
  GPU util with nvidia-smi and saves every output for a blind side-by-side. E0/E4 build
  batch 1 from `workflows/`; E1–E3 take a hand-built batched API graph (`--graph`, `--items`).
  Results append to `bench/results.jsonl`. Run on the GPU you'd buy (a 5090), nothing else
  on the card. Build the micro-batcher only if E2 batch-2 clears 1.4× clips/GPU-second.
- `fetch_models.py` + `models_manifest.json` — the boot-time model resolver (below).

## Model strategy (baked vs fetched)

- **Baked into the image:** code, venv, custom nodes. **Nothing under `models/`** —
  `.dockerignore` excludes the whole tree.
- **Fetched at boot** from HuggingFace via RunPod **Model Caching** (or a network volume),
  listed in `models_manifest.json`, symlinked by `fetch_models.py` (~40 GB total): the
  int8-convrot diffusion model, the Gemma text encoder, the video + audio VAEs, and the
  persona LoRAs.
- **LTX 2.5.** Both per-turn workflows load `UNETLoader(diffusion_models/
  ltx-2.5-22b-distilled-transformer-comfy-int8-convrot)` plus two `VAELoaderKJ`
  (`vae/ltx-2.5-{video,audio}-vae-*-bf16`) and a single `CLIPLoader`
  (`text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot`) — unlike LTX 2.3, the
  text-projection head ships baked into that one file, so there's no `DualCLIPLoader` /
  separate projection fetch anymore. All of it is mirrored into the single
  `jwijaya17/aichat` repo so the endpoint still needs only **one** Model-Caching repo.
  `models/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`
  exists on disk but neither template references it yet, so it's deliberately **not** in
  the manifest — add it if/when a workflow wires it in.
- **`krea2_seed_injection_image_creator`** (ai-chat 2026-11-09) is `krea2_image_creator` with the job's
  reference picture (`referenceImageNode` 72, a `LoadImage` → `VAEEncode`) as the latent instead of an
  empty one, at **denoise 0.85**: a photo reply drawn from the chat's last fresh photo in the same place.
  Since 2026-11-10 she takes a new pose at a nearby spot of it (a reused clip's frame: five small moves, one each of
  her head, chin, hands, shoulders and body, since a new pose made the clip morph): at 0.85 the pose and spot change and the place stays recognisable (0.9 drifts further; 0.8 only moved her face and the camera, too little; 1.0
  ignores the picture). Its size is the picture's.
  ai-chat also uses it for a reused clip's frame, drawn from the seed clip's original frame.
- **`krea2_photo_creator`** and **`krea2_photo_seed_injection`** (ai-chat 2026-12-11) are those two with the snofs LoRA
  (`nsfw/snofs_krea_v1_6.safetensors`, `LoraLoaderModelOnly` 80, fixed at 0.5) between ultra_real (71, 0.5) and the
  persona's LoRA (57). ai-chat sends only a photo reply to them: Krea 2 turbo alone drew every furious, gasping or sulking
  face as one closed-lip smile, and with snofs each one reads. Frames, places, sheets and studio takes stay on the two above.
- **Every Krea 2 picture runs on the main pool** (ai-chat 2026-11-01), so `models_manifest.json`
  also has the files `krea2_image_creator` loads: Krea 2 Turbo int8, its Qwen3-VL 4B text encoder and
  VAE from the public `Comfy-Org/Krea-2` repo, and the realism LoRA + each persona's Krea 2 LoRA from
  `jwijaya17/aichat`. **Those LoRAs aren't in that repo yet**, and a missing file is fatal at boot, so
  upload them before pointing `FETCH_MODELS=1` at this manifest.
- **The SCENE POOL has a manifest of its own** (ai-chat v1.1.1): `models_manifest.scene.json`,
  the files `minimax_h3_r2v_hybrid` loads (~41 GB): H3's Qwen3-VL
  32B text encoder (nvfp4 AWQ since 2026-11-22, the owner's pick; the int8 one is gone from the 4080) and both VAEs from `Comfy-Org/MiniMax-H3`, plus two community files, the
  hybrid fl2va/ref2va checkpoint (`smhfacct/Minimax-H3-fl2va-ref2va-hybrid-models`) and the
  turbo LoRA (`drbaph/MiniMax-H3-Turbo-Lora-ComfyUI`); mirror those two into
  `jwijaya17/aichat` if the endpoint shouldn't depend on someone else's repo. Music 3 joins
  it later. Same image; a scene-pool worker runs with
  `MODELS_MANIFEST=/opt/ComfyUI/runpod_worker/models_manifest.scene.json`
  (a FULL path: `fetch_models.py` opens it as given) and `RENDER_LANES=scene-high,scene-low`.
  A RunPod scene endpoint's Model Caching then lists every repo the manifest names, as a main
  endpoint's must (`Comfy-Org/Krea-2` too). The main pool keeps `models_manifest.json` and never runs
  H3; one dev GPU can drain all four lanes with both manifests merged, and pays for the model swaps. On the RTX 4080
  (16 GB) a 6 s, two-picture H3 scene took 103 s with the model loads and 68 s warm.
- **Music 3** (ai-chat v1.1.2 W3; the Score's compose since v1.1.3): `minimax_music3_narration`, a kind `audio` job, is
  the Music 3 blueprint's graph with the int8 DiT on disk: the job's `positive` (the script) goes in
  the lyrics box (node 45), its `caption` (the narrator's voice) in the caption box (44, the meta's
  `captionNode`), `durationSeconds` in `max_duration` (46). The latent's length is the encoder's own
  `seconds` output, as in the blueprint, because the DiT zero-pads a longer latent. Seeds fixed,
  the blueprint's tiled decode, saved as MP3 V0 (`chat_<jobId>.mp3` in the response bucket). The
  three Music 3 files are in the scene manifest (`Comfy-Org/MiniMax-Music-3`).
- **Story takes (ai-chat v1.1.4, `docs/v1.1.4/StoryMakerDesign.md` §6.11): fixed recipes.** Milestone 0's
  approved graphs, so a take never needs a graph designed for it: the job sends inputs, the template and its
  `.meta.json` are the recipe, and a change to the recipe is a change to them. Each reproduced its milestone 0
  take through `_render_comfy` on the 4080 (2026-11-22): the same pixels (PSNR ∞) and the same sound.
  - `krea2_story_plate`: an empty place, Krea 2 at 1664×960, no person's LoRA. The job sends the prompt.
  - `krea2_story_frame`: a panel's first picture, img2img at 0.85 from the plate (`referenceImageUrl`) cropped
    to the shot: the job's `shotSize` and `shotAngle` pick the crop from the meta's `cropBySize` / `cropLift`
    (factors of `plateSize`, centred, a low angle higher on the plate), ImageCrop 74, then scaled back to the
    plate's size (75). Her LoRA on node 57 when she's in frame (`loraName`, `loraStrength: 1`).
  - `krea2_story_frame_two` (2026-11-29, ai-chat backlog #12): the same frame with two leads in it, each with their
    own LoRA, so neither face takes the other's. Node 57 gives way to `Krea2RegionalLoRA` 82; the job's `regions`
    (`[{ loraName, loraStrength, positive }]`, the left half's lead first) fill its `lora_1`/`strength_1`,
    `lora_2`/`strength_2` and the texts of prompts 76 and 77 (the meta's `regionalNode` and `regionPromptNodes`).
    The halves are SolidMask 78–79 into MaskComposite 80 (left) and 81 (right), on every step. `positive` (node 70)
    is the scene with no trigger, and a region's prompt is its lead's trigger alone (measured as like them as a line
    of their look). A job naming fewer regions than the template has is refused: it would draw the template's own
    test people. It crops as `krea2_story_frame` (the same meta tables, held equal by the self-check).
  - `ltx2.5_two` (2026-11-30, ai-chat backlog #136): a chat's talking clip of her and one person from her life,
    `basic_workflow` node for node except that LoraLoader 4990 gives way to `LTXRegionalLoRA` 5107
    (`comfy_extras/nodes_ltx_regional_lora.py`) between UNET 5012 and the guider 4828 / conditioning 1241. The job's
    `regions` fill its LoRAs and region prompts 5105 (left, hers: her LTX LoRA, trigger and face) and 5106 (right,
    theirs: no LoRA, their face), as on the Krea frames, and its `turns` (`2@0 1@3.7`: whose LoRA voices the audio
    from when) go into the node's `turns`. Halves: SolidMask 5101–5102 into MaskComposite 5103 (left) / 5104
    (right) at 576×768, which the node scales to the latent, so full-hi's 864×1152 takes the same masks.
  - `minimax_h3_story_audio` (384×224): a voice take (a sheet and a place, nothing else); an audio take until
    2026-11-24, when the studio stopped making them (`refImages` = the sheets, plate and frame in `<Picture>` order on loaders 151–156; `refAudios` = the
    voices in `<Audio>` order on `LoadAudio` 161–163, wired as `ref_audios.ref_audio_i`; `guideImage` = the
    frame on `MiniMaxH3AddGuide` 170 at frame 0).
  - `minimax_h3_story_picture` (832×480, the film canvas; simplified 2026-11-24): no guides and no plate.
    `refImages` = the sheets, then the frame, on loaders 151–156; `refAudios` = each speaker's voice in `<Audio k>`
    order (up to three) on `LoadAudio` 173–175 as `ref_audios.ref_audio_0..2` (2026-11-24: the voices directly, no
    audio take before it). A slot the job doesn't fill is dropped; no lines, no audio.
  - **An audio take's guide the job doesn't send is dropped** with its loader (a voice take), and whatever read it
    reads its `positive` input instead (`guideImageNode`/`guideImageLoader` in the meta): an AddGuide with nothing
    refuses to run. **A take with any reference audio keeps the H3 node** even with refmods: the cached node has
    no audio inputs.
  - All H3, the nvfp4 text encoder, the turbo LoRA at 8 steps and the templates' fixed seeds. Up to 25 s in
    one render (600 frames on the 17k+5 grid).
  - **The studio's lanes** (plan F1): story takes arrive on `render:studio` (Krea 2: plates, frames, sheets) and
    `render:scene-studio` (H3: voice, audio and picture takes). A worker reads its lanes strictly left to right, so
    they go LAST in `RENDER_LANES` (compose's default: `high,low,scene-high,scene-low,studio,scene-studio`), and a
    creator's 40-take scene never delays a chat user's photo: a `scene-low` job added behind waiting studio takes is
    still taken first. On RunPod a studio take goes to the lane's `low` endpoint.
- **Scope = the per-turn render path only** (`basic_workflow` / `latent_injection` / `ltx2.5_two`). The
  admin **seed-video** workflow (`seed_workflow.json`) was removed in the LTX 2.5 update, ai-chat's seed
  library on 2026-12-02, and `ltx2.5_seed_injection` (a reuse that opened on its own frame, unused since
  2026-11-10) with it. `ltx2.5_two`'s `.` is why `_safe_name` keeps dots.
- `HF_HOME=/runpod-volume/huggingface-cache` (set in the Dockerfile). `fetch_models.py`
  calls `hf_hub_download` with **no** `force_download`, so a Model-Caching HIT is reused
  and only a miss downloads. It is idempotent (skips any `target` that already resolves)
  and fatal on failure.

### INVARIANT: manifest `target` ↔ workflow reference ↔ `.dockerignore`

A manifest entry's `target` is the path **under `models/`** where the file is symlinked,
and it **MUST equal the path the workflows load it by** — i.e. the loader node's folder
(`UNETLoader`→`diffusion_models/`, `DualCLIPLoader`→`text_encoders/`,
`VAELoaderKJ`→`vae/`, `LoraLoader*`→`loras/`) joined with its `unet_name` / `clip_name*` /
`vae_name` / `lora_name` value. ComfyUI resolves a subfolder literally: a workflow value
like `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` is found ONLY
at `models/diffusion_models/<that name>`. Note the manifest's `filename` (the path inside
the HF repo) is independent of `target` and need not match it — `jwijaya17/aichat` is
**flat**, so e.g. `filename: "ltx-2.5-video-vae-conv-bf16.safetensors"` →
`target: "vae/ltx-2.5-video-vae-conv-bf16.safetensors"`. The `.dockerignore`
exclude pattern for a fetched file must likewise match its real on-disk path, or the file
isn't actually excluded and gets baked. When you change any one of these three, change all
three together.

## Build

Two stages: a `nvidia/cuda:*-devel` builder that runs `install.sh` to compile the venv
(SageAttention needs `nvcc`), and an `ubuntu:24.04` runtime that only receives
`/opt/venv` — torch 2.13+cu130 vendors its own CUDA libs, so no system CUDA ships.

```bash
cd /media/justin-wijaya/7d3e3892-cb10-43b8-83b4-a35e3cdf9ab0/justin/Workspace/ComfyUI
./dockerBuild.sh                    # TORCH_CUDA_ARCH_LIST=8.9;9.0 by default
# then: docker tag … <registry>/comfy-runpod:latest && docker push …
# create a RunPod Serverless endpoint from the pushed image (GPU filter = Ada).
```

**`TORCH_CUDA_ARCH_LIST` must cover every GPU the endpoint can schedule onto.** There is
no GPU during `docker build`, so SageAttention cannot autodetect archs — and it loads each
arch's kernel under a bare `except:`, so a missing arch degrades *silently* at runtime
rather than erroring. The Dockerfile's final `RUN` asserts at least one arch loaded.

The venv is built at `/opt/venv` and symlinked to `$COMFY_DIR/venv`, so `COMFY_DIR` is now
free to change (it defaults to `/opt/ComfyUI`). The old constraint — that the tree had to
land at the host's absolute path because the copied venv hardcoded it — is gone.

For local testing use ai-chat's `docker-compose.yml` `comfy-worker` service (below), which
bind-mounts `models/` instead of baking it and defaults `FETCH_MODELS=0` accordingly.

**Normally you don't build it by hand:** ai-chat's `docker-compose.yml` has a
`comfy-worker` service whose build context IS this checkout (`COMFY_DIR`, default
`../ComfyUI`), so `docker compose up --build` from the ai-chat repo builds and runs it
wired to Postgres/Redis/chat-api. `dockerBuild.sh` is for producing a **pushable** image
(multi-arch SageAttention) that a remote GPU box or a RunPod endpoint pulls.

## Running it against ai-chat's queue

```bash
# In the ai-chat repo (the normal path — builds + wires everything):
docker compose up -d --build comfy-worker
docker compose up --scale comfy-worker=2       # more GPUs = more workers

# Anywhere else with a GPU (a second box, a RunPod Pod), against production:
docker run --gpus all \
  -e QUEUE_DRIVER=redis -e REDIS_URL=redis://<prod-redis>:6379 \
  -e CHAT_API_INTERNAL_URL=https://api.example.com -e INTERNAL_TOKEN=<same as chat-api> \
  -e GCS_BUCKET_RESPONSE=video-response -e GCS_KEY_FILE=/secrets/gcs-key.json \
  -e WORKER_ID=gpu-box-2 \
  -v /path/to/models:/opt/ComfyUI/models -v /path/to/key.json:/secrets/gcs-key.json:ro \
  <registry>/comfy-runpod:latest
```

The second form needs **no inbound access and no chat-api change** — it dials out to
Redis, claims jobs from the shared group, and reports over the webhook. A remote worker
shares no volume with chat-api, so GCS (not `MEDIA_DIR`) is what makes its output
reachable; the boot check refuses to start if neither is configured.

Smoke-test the whole path with no GPU by adding `-e MOCK_COMFY=1` (ffmpeg renders a real
MP4 and ComfyUI never boots).

## Gotchas / open items

- **A remote (RunPod) endpoint's `INTERNAL_TOKEN` is render-plane's `WORKER_TOKEN`**, and
  its `CHAT_API_INTERNAL_URL` is `https://<WORKER_DOMAIN>` — the hostname where Caddy exposes
  only the worker routes (ai-chat `docs/runbooks/runpod.md`). RunPod retries stay OFF.

- **A blocking `XREADGROUP` needs `socket_timeout` > `BLOCK`.** redis-py applies its own
  default (5s in 8.x), which exactly races the default `RENDER_BLOCK_MS=5000`: every idle
  cycle raised `TimeoutError`, hit the loop's error branch and slept a second.
  `queue_consumer.py` sets the timeout explicitly (BLOCK + 15s) rather than inheriting
  whatever the installed version defaults to. Don't remove it.
- **Deploy this worker with render-plane's sweep.** An older worker sends no heartbeats, so a sweep
  takes its long renders for dead workers and sends them again, and a sweep-less render-plane never
  recovers a job this worker died on.
- **Delivery must be configured or the worker exits at boot** (`_check_delivery`): a GCS
  response bucket + credentials, or a `MEDIA_DIR` shared with chat-api. This is
  deliberate — the alternative is discovering it after a GPU render.

- **Per-turn default LoRA.** `basic_workflow` / `latent_injection` now default node 4990 to
  `yunaKoharu_yunaxkoharuz_young_woman.safetensors`, which **is** in the manifest, so a
  job that omits `loraName` no longer fails at LoRA load (it just renders that persona).
  The handler still overrides the node whenever `loraName` is sent (`workflow_builder.py`).
  Keep the default pointing at a manifest entry when editing the templates.
- **Assets arrive two ways, and the worker handles both.** With the `runpod` driver
  chat-api pre-resolves every asset to a URL; with the `redis`/`http` drivers the payload
  may carry only a `sourceSeedId` / `personalitySlug`, and the worker fetches the bytes
  itself from render-plane's token-guarded `/internal/seed-media` +
  `/internal/persona-reference` (`_chat_api_asset` in `handler.py`). Precedence is
  render-plane's: **a kept clip's reuse > img2video reference**.
- **chat-api side is wired (push).** chat-api's `runpod` queue driver
  (`renderQueue.js` `submitRunpod`) POSTs each render job to this endpoint's `/run`
  when `QUEUE_DRIVER=runpod` + `RUNPOD_ENDPOINT_ID` + `RUNPOD_API_KEY` are set. Assets
  arrive as download URLs the handler GETs (`_download` in `handler.py`), split by type:
  - **A kept clip (latent injection) rides as a GCS SIGNED URL** when GCS is on —
    render-plane resolves `sourceSeedId` → its render's own `gs://` in video-response → a
    signed read url (`renderQueue.js` `clipGsUri`), so the clip downloads straight from the
    bucket. With GCS off it falls back to the render-plane url
    (`PUBLIC_BASE/internal/seed-media/…?t=INTERNAL_TOKEN`).
  - **Persona reference / img2video images still ride as chat-api URLs**
    (`PUBLIC_BASE/internal/persona-reference/…?t=INTERNAL_TOKEN`) — so `PUBLIC_BASE` must
    stay internet-reachable and `INTERNAL_TOKEN` must match chat-api's.
- **GPU arch.** SageAttention is compiled for Ada (sm_89) → run on Ada GPUs
  (RTX 4090/4080, L4, L40/L40S); other archs need it rebuilt.
