"""Build a ComfyUI API-format graph from a workflow template + its meta sidecar.

A faithful Python port of the render-worker's workflowLoader.js: load
`workflows/<name>.json`, patch the nodes the meta sidecar names (prompt, lora,
frame count, length in seconds, source video, reference image, a scene's reference
pictures and videos, save prefix), return the graph. The SEED NODES keep the template's fixed seed, so a tested graph renders the way
it was tested — unless the job sends a `seed`. Only one job does: a Krea 2 picture drawn
again after the vision check rejected it, because the same seed and prompt would draw the
same picture. Each turn's `positive` prompt differs, so ComfyUI's input-hash cache never
collides.

Run it directly for the assert-based self-check: `python workflow_builder.py`.
"""
import json
import math
import os
import random
import re

WORKFLOWS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workflows")

# The length of a kept clip when the job doesn't say: render-plane sends its real length as
# `sourceSeconds`, so this is only the fallback for an older caller (the seed library's
# clips were all 20 s).
SEED_DURATION_SECONDS = 20


def _safe_name(name):
    # `.` is kept: ltx2.5_two. With no `/` a name can't leave WORKFLOWS_DIR.
    s = re.sub(r"[^a-zA-Z0-9_.-]", "", str(name))
    if not s:
        raise ValueError(f"Invalid workflow name: {name}")
    return s


def _load_meta(name):
    path = os.path.join(WORKFLOWS_DIR, f"{name}.meta.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Workflow '{name}' is missing its meta sidecar at {name}.meta.json"
        )
    with open(path) as f:
        return json.load(f)


def build_workflow(
    *,
    name,
    prompt,
    reference_image=None,
    use_reference_image=True,
    lora_name=None,
    duration_seconds=None,
    width=None,
    height=None,
    megapixels=None,
    filename_prefix=None,
    source_video=None,
    source_seconds=None,
    lora_strength=None,
    seed=None,
    ref_images=None,
    ref_videos=None,
    refmods=None,
    caption=None,
    ref_audios=None,
    guide_image=None,
    shot_size=None,
    shot_angle=None,
    regions=None,
    turns=None,
):
    safe = _safe_name(name)
    with open(os.path.join(WORKFLOWS_DIR, f"{safe}.json")) as f:
        workflow = json.load(f)
    meta = _load_meta(safe)

    # Every template but the refmod one (which encodes a video, and has no prompt) names one.
    pos = meta.get("positivePromptNode")
    if pos:
        if pos not in workflow:
            raise ValueError(f"Workflow '{safe}' has no positive-prompt node '{pos}'.")
        # A CLIPTextEncode takes `text`; a primitive text box (H3's node 138) takes `value`.
        pos_inputs = workflow[pos]["inputs"]
        pos_inputs["text" if "text" in pos_inputs else "value"] = prompt

    # Music 3's caption box (ai-chat v1.1.2 W3): the narrator's voice. The script is the prompt.
    cap = meta.get("captionNode")
    if caption is not None and cap in workflow:
        workflow[cap]["inputs"]["value"] = caption

    # Latent injection: point the VHS_LoadVideo node at the uploaded seed clip. Only
    # workflows whose meta declares a sourceVideoNode have one.
    src_node = meta.get("sourceVideoNode")
    if source_video and src_node and src_node in workflow:
        workflow[src_node]["inputs"]["video"] = source_video

    # The LoadImage node always needs a resolvable filename even when i2v is bypassed:
    # swap to the declared filler when reference use is off so the graph still validates.
    ref_node = meta.get("referenceImageNode")
    if ref_node and ref_node in workflow:
        if use_reference_image and reference_image:
            workflow[ref_node]["inputs"]["image"] = reference_image
        elif not use_reference_image and meta.get("defaultReferenceImage"):
            workflow[ref_node]["inputs"]["image"] = meta["defaultReferenceImage"]

    # Flip the i2v bypass switch in sync with the caller's choice.
    bypass = meta.get("bypassReferenceImageNode")
    if bypass and bypass in workflow:
        workflow[bypass]["inputs"]["value"] = not use_reference_image

    lora_node = meta.get("loraNode")
    if lora_name and lora_node and lora_node in workflow:
        workflow[lora_node]["inputs"]["lora_name"] = lora_name
    # The LoRA's strength, when the job sends one. Krea 2 switches her LoRA per picture:
    # 0 (the export's value) leaves her out of a view or a side character's sheet.
    if lora_strength is not None and lora_node and lora_node in workflow:
        workflow[lora_node]["inputs"]["strength_model"] = float(lora_strength)

    # Another seed, only when the job sends one (see the module docstring).
    if seed is not None:
        for node in meta.get("seedNodes") or []:
            if node in workflow:
                inputs = workflow[node]["inputs"]
                inputs["noise_seed" if "noise_seed" in inputs else "seed"] = int(seed)

    # Video dimensions: EmptyLTXVLatentVideo (basic_workflow) takes them as width/height;
    # VHS_LoadVideo (latent_injection) takes them as custom_width/custom_height, where 0
    # means "keep the source clip's native size" — so detect which key the node has.
    width_node = meta.get("widthNode")
    if width and width_node and width_node in workflow:
        inputs = workflow[width_node]["inputs"]
        inputs["width" if "width" in inputs else "custom_width"] = int(width)

    height_node = meta.get("heightNode")
    if height and height_node and height_node in workflow:
        inputs = workflow[height_node]["inputs"]
        inputs["height" if "height" in inputs else "custom_height"] = int(height)

    # A Krea 2 picture's size when the job sends no width/height (ai-chat KREA2_MEGAPIXELS, 2026-12-17):
    # its ResolutionSelector's megapixels, the aspect ratio the template's.
    mp_node = meta.get("megapixelsNode")
    if megapixels and mp_node in workflow:
        workflow[mp_node]["inputs"]["megapixels"] = float(megapixels)

    # A template that takes its length in SECONDS (H3's node 132) and snaps the frames
    # itself; the framesNode/fpsNode path below is LTX's.
    duration_node = meta.get("durationNode")
    if duration_seconds and duration_node and duration_node in workflow:
        workflow[duration_node]["inputs"]["value"] = float(duration_seconds)

    frames_node = meta.get("framesNode")
    fps_node = meta.get("fpsNode")
    if duration_seconds and frames_node and fps_node and frames_node in workflow and fps_node in workflow:
        fps = float(workflow[fps_node]["inputs"].get("value") or 24)
        target = max(1, round(duration_seconds * fps))
        # LTX requires frame counts of form 8n+1; snap up so we never undershoot.
        frames = math.ceil((target - 1) / 8) * 8 + 1
        workflow[frames_node]["inputs"]["value"] = frames
        # Latent injection: cap frames pulled from the SOURCE clip to the same length
        # so a reused reply can be shorter than the full seed (matches Node behaviour).
        cap_node = meta.get("frameLoadCapNode")
        if cap_node and cap_node in workflow:
            workflow[cap_node]["inputs"]["frame_load_cap"] = frames

    # Seed-reuse start offset: a latent-injection reuse loads the window
    # [skip_first_frames, skip_first_frames + frame_load_cap] out of the source seed.
    # From the seed's length (`source_seconds`, else SEED_DURATION_SECONDS) we compute how
    # many frames it has and start at a RANDOM in-bounds point — otherwise every reuse of a
    # clip begins on the same frame and they all look alike. Clamped so the window never
    # runs past the seed's end. (Port of workflowLoader.js; the Node worker is stateless
    # too, hence the duplicated constant.)
    cap_node = meta.get("frameLoadCapNode")
    if source_video and cap_node and cap_node in workflow:
        loader = workflow[cap_node]
        fps = 24
        if fps_node and fps_node in workflow:
            fps = float(workflow[fps_node]["inputs"].get("value") or 24)
        total_seed_frames = round((source_seconds or SEED_DURATION_SECONDS) * fps)
        load_cap = int(loader["inputs"].get("frame_load_cap") or total_seed_frames)
        max_skip = max(0, total_seed_frames - load_cap)
        loader["inputs"]["skip_first_frames"] = random.randint(0, max_skip) if max_skip > 0 else 0

    # A scene's pictures (H3 ref2va, ai-chat v1.1.1): the reference node's
    # ref_images.ref_image_0…N-1 point at the first N loaders, in order, each loader set to
    # its uploaded picture, and every other ref_image key is removed. The order is the
    # prompt's <Picture N> numbering. The loaders left over are dropped: nothing reads them,
    # but ComfyUI would still look for the export's test pictures they name. An EMPTY list is
    # a job with no pictures, so every loader goes; only a call with no list at all keeps the
    # template's own wiring.
    refs_node, loaders = meta.get("refImageNode"), meta.get("refImageLoaders") or []
    if ref_images is not None and refs_node in workflow:
        if len(ref_images) > len(loaders):
            raise ValueError(f"Workflow '{safe}' takes at most {len(loaders)} reference pictures, not {len(ref_images)}.")
        inputs = workflow[refs_node]["inputs"]
        for key in [k for k in inputs if k.startswith("ref_images.ref_image_")]:
            del inputs[key]
        for i, image in enumerate(ref_images):
            inputs[f"ref_images.ref_image_{i}"] = [loaders[i], 0]
            workflow[loaders[i]]["inputs"]["image"] = image
        for unused in loaders[len(ref_images):]:
            workflow.pop(unused, None)

    # A scene's reference VIDEOS (ai-chat milestone D): each one's frames on
    # ref_videos.ref_video_i and its soundtrack on ref_video_audios.ref_video_audio_i of the same
    # node, from the i-th of `refVideoLoaders` (VHS_LoadVideo at 24 fps, capped at 124 frames,
    # the shortest scene's length, so H3 never cuts one). The order is the prompt's <Video k>.
    # Loaders left over are dropped, as for pictures, and so are all three on a job with none.
    vloaders = meta.get("refVideoLoaders") or []
    if vloaders and refs_node in workflow:
        videos = ref_videos or []
        if len(videos) > len(vloaders):
            raise ValueError(f"Workflow '{safe}' takes at most {len(vloaders)} reference videos, not {len(videos)}.")
        inputs = workflow[refs_node]["inputs"]
        for key in [k for k in inputs if k.startswith(("ref_videos.", "ref_video_audios."))]:
            del inputs[key]
        for i, video in enumerate(videos):
            inputs[f"ref_videos.ref_video_{i}"] = [vloaders[i], 0]
            inputs[f"ref_video_audios.ref_video_audio_{i}"] = [vloaders[i], 2]
            workflow[vloaders[i]]["inputs"]["video"] = video
        for unused in vloaders[len(videos):]:
            workflow.pop(unused, None)

    # A story take's VOICES (ai-chat v1.1.4, X3): each speaker's sample on ref_audios.ref_audio_i of
    # the reference node, from the i-th of `refAudioLoaders`, in the prompt's <Audio k> order. Loaders
    # left over are dropped, all of them on a take with none (a voice take makes a voice from nothing).
    aloaders = meta.get("refAudioLoaders") or []
    if aloaders and refs_node in workflow:
        audios = ref_audios or []
        if len(audios) > len(aloaders):
            raise ValueError(f"Workflow '{safe}' takes at most {len(aloaders)} voices, not {len(audios)}.")
        inputs = workflow[refs_node]["inputs"]
        for key in [k for k in inputs if k.startswith("ref_audios.")]:
            del inputs[key]
        for i, audio in enumerate(audios):
            inputs[f"ref_audios.ref_audio_{i}"] = [aloaders[i], 0]
            workflow[aloaders[i]]["inputs"]["audio"] = audio
        for unused in aloaders[len(audios):]:
            workflow.pop(unused, None)

    # An audio take's GUIDE (ai-chat v1.1.4, X2): the frame anchored at 0.00 s (a MiniMaxH3AddGuide image).
    # A take without one (a voice take) drops the guide and its loader, and whatever read the guide reads the
    # guide's own input instead: an AddGuide with nothing refuses to run.
    node, loader = meta.get("guideImageNode"), meta.get("guideImageLoader")
    if node in workflow and guide_image:
        workflow[loader]["inputs"]["image"] = guide_image
    elif node in workflow:
        upstream = workflow.pop(node)["inputs"]["positive"]
        workflow.pop(loader, None)
        for n in workflow.values():
            for k, v in n["inputs"].items():
                if v == [node, 0]:
                    n["inputs"][k] = upstream

    # A story frame (ai-chat v1.1.4, X4) is drawn from its place's plate cropped to the shot's size,
    # centred, a low angle higher on the plate and a high one lower. The factors are the meta's.
    crop_node = meta.get("cropNode")
    if shot_size and crop_node in workflow:
        if shot_size not in meta["cropBySize"]:
            raise ValueError(f"Workflow '{safe}' has no crop for shot size '{shot_size}'.")
        # ponytail: the plate is taken to be `plateSize` (the plate template draws it so); read its size in the graph if plates of other sizes come.
        W, H = meta["plateSize"]
        f = meta["cropBySize"][shot_size]
        cw, ch = W * f, H * f
        top = min(max(H * (meta.get("cropLift") or {}).get(shot_angle, 0.5) - ch / 2, 0), H - ch)
        x0, y0 = round((W - cw) / 2), round(top)
        workflow[crop_node]["inputs"].update(x=x0, y=y0, width=round((W + cw) / 2) - x0, height=round(top + ch) - y0)

    # A frame of TWO LEADS, each with their own LoRA (ai-chat v1.1.4 backlog #12, comfy_extras/nodes_krea2_regional_lora.py):
    # `regions` = [{ loraName, loraStrength, positive }], one a person in the order of the regional node's masks (the
    # template's left half, then its right), each LoRA and prompt into that region's inputs. A region with no loraName is
    # a side character beside a lead (backlog #134): no LoRA, their look as its prompt. A job that doesn't name every
    # region is refused: the template's own test people would be drawn instead.
    regional = meta.get("regionalNode")
    if regional in workflow:
        nodes = meta["regionPromptNodes"]
        if len(regions or []) != len(nodes):
            raise ValueError(f"Workflow '{safe}' draws {len(nodes)} people with their own LoRAs; the job named {len(regions or [])}.")
        for i, (r, node) in enumerate(zip(regions, nodes), 1):
            workflow[regional]["inputs"].update({f"lora_{i}": r.get("loraName") or "None", f"strength_{i}": float(r.get("loraStrength", 1))})
            workflow[node]["inputs"]["text"] = r["positive"]
        # A talking clip of two (ai-chat 2026-11-30, LTXRegionalLoRA): whose LoRA voices the clip from when ('2@0 1@3.1').
        if turns and "turns" in workflow[regional]["inputs"]:
            workflow[regional]["inputs"]["turns"] = str(turns)

    # REFMODS (ai-chat milestone D, custom_nodes/aichat_refmod): a reference's prepared pixels
    # and latents, made once. `refmods` = {"image": [...], "video": [...]}, a file or None per
    # reference, in ref_images / ref_videos order. On a job with any, the H3 node becomes
    # MiniMaxH3ReferenceToVideoCached: the same node, with each reference's loader a lazy input
    # it runs only when that refmod doesn't fit. A job with none keeps the H3 node itself.
    lines = [f"{kind} {i} {name}" for kind in ("image", "video") for i, name in enumerate((refmods or {}).get(kind) or []) if name]
    cached = []
    # The cached node has no voice inputs, so a take with voices keeps the H3 node (backlog: voices on it).
    if (lines and refs_node in workflow and workflow[refs_node]["class_type"] == "MiniMaxH3ReferenceToVideo"
            and not any(k.startswith("ref_audios.") for k in workflow[refs_node]["inputs"])):
        node = workflow[refs_node]
        node["class_type"] = "MiniMaxH3ReferenceToVideoCached"
        node["inputs"] = {k.split(".", 1)[-1]: v for k, v in node["inputs"].items()}  # ref_images.ref_image_0 -> ref_image_0
        node["inputs"]["refmods"] = "\n".join(lines)
        cached = [refs_node]
    # A refmod is made with, and only fits, the VAEs named in it, so every refmod node takes its
    # VAE names from the loaders it is wired to: a template whose VAE changes never uses a stale one.
    for node_id in [n for n in (meta.get("refmodNodes") or []) + cached if n in workflow]:
        inputs = workflow[node_id]["inputs"]
        for k in ("vae", "audio_vae"):
            src = inputs.get(k)
            if isinstance(src, list) and src[0] in workflow:
                inputs[f"{k}_name"] = workflow[src[0]]["inputs"].get("vae_name", "")

    save_node = meta.get("saveVideoNode")
    if filename_prefix and save_node and save_node in workflow:
        workflow[save_node]["inputs"]["filename_prefix"] = filename_prefix

    return workflow


if __name__ == "__main__":
    # The self-check (ai-chat docs/v1.1.1/ImplementationPlan.md W3).
    def template(name):
        with open(os.path.join(WORKFLOWS_DIR, f"{name}.json")) as f:
            return json.load(f)

    h3, h3_t = build_workflow(name="minimax_h3_r2v_hybrid", prompt="P", duration_seconds=10), template("minimax_h3_r2v_hybrid")
    assert h3["138"]["inputs"]["value"] == "P"
    assert h3["132"]["inputs"]["value"] == 10
    assert h3["129"] == h3_t["129"], "a job without a seed keeps the template's"

    krea, krea_t = build_workflow(name="krea2_image_creator", prompt="K", lora_strength=0.8), template("krea2_image_creator")
    assert krea["70"]["inputs"]["text"] == "K"
    assert krea["57"]["inputs"]["strength_model"] == 0.8
    assert krea["52"] == krea_t["52"]
    krea7 = build_workflow(name="krea2_image_creator", prompt="K", seed=7)
    assert krea7["52"]["inputs"]["seed"] == 7
    assert krea7["57"]["inputs"]["strength_model"] == krea_t["57"]["inputs"]["strength_model"]
    # A photo reply's two (ai-chat 2026-12-11): the persona's LoRA on 57, snofs fixed at 0.5 between it and ultra_real.
    for name in ("krea2_photo_creator", "krea2_photo_seed_injection"):
        p = build_workflow(name=name, prompt="K", lora_name="her.safetensors", lora_strength=1, reference_image="base.png")
        assert (p["57"]["inputs"]["lora_name"], p["57"]["inputs"]["model"]) == ("her.safetensors", ["80", 0]), name
        assert (p["80"]["inputs"]["lora_name"], p["80"]["inputs"]["strength_model"], p["80"]["inputs"]["model"]) == ("nsfw/snofs_krea_v1_6.safetensors", 0.5, ["71", 0]), name
    assert build_workflow(name="krea2_photo_seed_injection", prompt="K", reference_image="base.png")["72"]["inputs"]["image"] == "base.png"
    # KREA2_MEGAPIXELS: a fresh picture's ResolutionSelector; none sent keeps the template's 2.5.
    two = [{"loraName": "her.safetensors", "loraStrength": 1, "positive": "A"}, {"loraName": None, "loraStrength": 0, "positive": "B"}]
    for name in ("krea2_image_creator", "krea2_image_creator_two", "krea2_photo_creator"):
        regions = two if name.endswith("_two") else None
        assert build_workflow(name=name, prompt="K", megapixels=1.25, regions=regions)["49"]["inputs"]["megapixels"] == 1.25, name
    assert krea["49"] == krea_t["49"] and krea_t["49"]["inputs"]["megapixels"] == 2.5

    # W2: two pictures wire exactly the first two loaders, in order; a job with none keeps the export's.
    h3r = build_workflow(name="minimax_h3_r2v_hybrid", prompt="P", ref_images=["sheet.png", "place.png"])
    refs = {k: v for k, v in h3r["136"]["inputs"].items() if k.startswith("ref_images.")}
    assert refs == {"ref_images.ref_image_0": ["137", 0], "ref_images.ref_image_1": ["148", 0]}, refs
    assert (h3r["137"]["inputs"]["image"], h3r["148"]["inputs"]["image"]) == ("sheet.png", "place.png")
    dropped = set(h3_t) - set(h3r)
    assert dropped == {"147", "151", "152", "153", "154", "155", "156", "157", "158", "159"}, dropped
    assert not any(isinstance(v, list) and v and v[0] in dropped for n in h3r.values() for v in n["inputs"].values()), \
        "nothing points at a dropped loader"
    assert h3["136"] == h3_t["136"], "no pictures: the template's own wiring"

    # W5: one picture and one video leave exactly ref_image_0, ref_video_0 and ref_video_audio_0
    # on node 136, and no other loader.
    h3v = build_workflow(name="minimax_h3_r2v_hybrid", prompt="P", ref_images=["sheet.png"], ref_videos=["voice.mp4"])
    refs = {k: v for k, v in h3v["136"]["inputs"].items() if k.startswith(("ref_images.", "ref_videos.", "ref_video_audios."))}
    assert refs == {
        "ref_images.ref_image_0": ["137", 0],
        "ref_videos.ref_video_0": ["157", 0],
        "ref_video_audios.ref_video_audio_0": ["157", 2],
    }, refs
    assert h3v["157"]["inputs"]["video"] == "voice.mp4"
    assert (h3v["157"]["inputs"]["force_rate"], h3v["157"]["inputs"]["frame_load_cap"]) == (24, 124)
    loaders = {n for n, v in h3v.items() if v["class_type"] in ("LoadImage", "VHS_LoadVideo")}
    assert loaders == {"137", "157"}, loaders

    # Refmods: the H3 node becomes the cached one, each reference still wired (a lazy fallback),
    # with the job's refmods by slot and the VAE names of its loaders. None means no refmod.
    h3m = build_workflow(name="minimax_h3_r2v_hybrid", prompt="P", ref_images=["s.png", "p.png"], ref_videos=["v.mp4"],
                         refmods={"image": ["s.safetensors", None], "video": ["v.safetensors"]})
    m = h3m["136"]["inputs"]
    assert h3m["136"]["class_type"] == "MiniMaxH3ReferenceToVideoCached"
    assert m["refmods"] == "image 0 s.safetensors\nvideo 0 v.safetensors"
    assert (m["ref_image_0"], m["ref_image_1"], m["ref_video_0"], m["ref_video_audio_0"]) == (["137", 0], ["148", 0], ["157", 0], ["157", 2])
    assert not any("." in k for k in m), "no autogrow keys left"
    assert (m["vae_name"], m["audio_vae_name"]) == (h3_t["119"]["inputs"]["vae_name"], h3_t["120"]["inputs"]["vae_name"])
    assert {k: v for k, v in m.items() if not k.startswith(("ref_", "refmods", "vae_name", "audio_vae_name"))} == \
        {k: v for k, v in h3v["136"]["inputs"].items() if not k.startswith("ref_")}, "every other input as the H3 node had it"
    assert build_workflow(name="minimax_h3_r2v_hybrid", prompt="P", ref_images=["s.png"], refmods={"image": [None]})["136"]["class_type"] \
        == "MiniMaxH3ReferenceToVideo", "no refmod: the H3 node itself"
    # The refmod template: no prompt, the reference video into its loader, the VAE names copied.
    rm, rm_t = build_workflow(name="minimax_h3_refmod", prompt=None, source_video="ref.mp4"), template("minimax_h3_refmod")
    assert rm["3"]["inputs"]["video"] == "ref.mp4"
    assert (rm["4"]["inputs"]["vae_name"], rm["4"]["inputs"]["audio_vae_name"]) == (h3_t["119"]["inputs"]["vae_name"], h3_t["120"]["inputs"]["vae_name"])
    assert {k: v for k, v in rm["3"]["inputs"].items() if k != "video"} == {k: v for k, v in h3_t["157"]["inputs"].items() if k != "video"}, \
        "the refmod's video is loaded exactly as a scene loads it, or its hash never matches"
    # A picture's refmod (a character sheet): the picture into its loader, at the scene's canvas,
    # which is the H3 template's own unless the job sends one.
    rmi, rmi_t = build_workflow(name="minimax_h3_refmod_image", prompt=None, reference_image="sheet_g.png"), template("minimax_h3_refmod_image")
    assert rmi["2"]["inputs"]["image"] == "sheet_g.png"
    assert rmi["4"]["inputs"]["vae_name"] == h3_t["119"]["inputs"]["vae_name"]
    assert rmi_t["3"]["inputs"] == h3_t["115"]["inputs"] and (rmi["4"]["inputs"]["width"], rmi["4"]["inputs"]["height"]) == (["3", 0], ["3", 1]), \
        "the template's canvas is the scene's, or a sheet's hash never matches"
    rmi_sized = build_workflow(name="minimax_h3_refmod_image", prompt=None, reference_image="s.png", width=480, height=640)
    assert (rmi_sized["4"]["inputs"]["width"], rmi_sized["4"]["inputs"]["height"]) == (480, 640)
    assert h3["136"]["inputs"]["ref_image_size"] == "match", "a sheet's refmod resizes as 'match' does"

    # No pictures (an empty list): every loader goes and nothing is left pointing at one.
    dangling = lambda g: [k for n in g.values() for k, v in n["inputs"].items() if isinstance(v, list) and v and v[0] not in g]  # noqa: E731
    bare = build_workflow(name="minimax_h3_r2v_hybrid", prompt="P", ref_images=[])
    assert not [k for k in bare["136"]["inputs"] if k.startswith("ref_images.")], "no pictures wired"
    assert not {"137", "148", "147", "151", "152"} & set(bare) and not dangling(bare), "every loader dropped, nothing dangling"
    frames = lambda s: max(5, round(s * 24)) + (5 - (max(5, round(s * 24)) % 17)) % 17  # noqa: E731  node 131's expression
    assert h3_t["131"]["inputs"]["expression"] == "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17"
    assert frames(20) == 481 and frames(10) == 243

    # Music 3 (ai-chat v1.1.2 W3; the Score's compose since): the script into the lyrics box, the
    # narrator into the caption box, the clip's seconds into max_duration; the seeds as exported, and
    # the latent as long as the encoder's own sequence (the DiT zero-pads a longer one).
    nar, nar_t = build_workflow(name="minimax_music3_narration", prompt="[Verse]\nS", caption="C", duration_seconds=15,
                                filename_prefix="p"), template("minimax_music3_narration")
    assert (nar["45"]["inputs"]["value"], nar["44"]["inputs"]["value"], nar["46"]["inputs"]["value"]) == ("[Verse]\nS", "C", 15.0)
    assert nar["9"] == nar_t["9"] and nar["13"] == nar_t["13"], "the seeds as exported"
    assert nar["15"]["inputs"]["seconds"] == ["13", 1] and nar["47"]["inputs"]["filename_prefix"] == "p"
    assert build_workflow(name="minimax_music3_narration", prompt="S")["44"] == nar_t["44"], "no caption: the template's"

    # basic_workflow exactly as before: only the nodes a job has always patched change.
    ltx, ltx_t = build_workflow(
        name="basic_workflow", prompt="B", lora_name="x.safetensors", duration_seconds=5,
        width=576, height=768, filename_prefix="p", use_reference_image=False,
    ), template("basic_workflow")
    changed = {n for n in ltx_t if ltx_t[n] != ltx[n]}
    assert changed <= {"2483", "4990", "4979", "3059", "4977", "2004", "4852"}, changed
    assert ltx["4832"] == ltx_t["4832"], "the fixed seed"
    assert ltx["4990"]["inputs"]["strength_model"] == ltx_t["4990"]["inputs"]["strength_model"]

    # v1.1.4's story takes (milestone 0's recipes). An audio take: the sheets, plate and frame as pictures in
    # order, the voices on ref_audios in order, the frame on its guide; the 25 s cap is H3's grid (600 frames).
    aud, aud_t = build_workflow(name="minimax_h3_story_audio", prompt="A", duration_seconds=25, ref_images=["s1.png", "s2.png", "plate.png", "frame.png"],
                                ref_audios=["v1.wav", "v2.wav"], guide_image="frame.png"), template("minimax_h3_story_audio")
    a = aud["136"]["inputs"]
    assert {k: v for k, v in a.items() if k.startswith("ref_audios.")} == {"ref_audios.ref_audio_0": ["161", 0], "ref_audios.ref_audio_1": ["162", 0]}
    assert (aud["161"]["inputs"]["audio"], aud["162"]["inputs"]["audio"], "163" in aud) == ("v1.wav", "v2.wav", False)
    assert a["ref_images.ref_image_3"] == ["154", 0] and aud["154"]["inputs"]["image"] == "frame.png" and "155" not in aud
    assert aud["171"]["inputs"]["image"] == "frame.png" and aud["126"]["inputs"]["conditioning"] == ["170", 0] and not dangling(aud)
    assert (a["width"], a["height"]) == (384, 224) and aud["129"] == aud_t["129"] and frames(25) == 600
    assert aud_t["128"]["inputs"]["clip_name"] == "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    # A voice take (Make a voice): a sheet and a place, no voice, no frame: the guide goes and the guider reads the H3 node.
    voice = build_workflow(name="minimax_h3_story_audio", prompt="V", ref_images=["s.png", "place.png"])
    assert "170" not in voice and "171" not in voice and voice["126"]["inputs"]["conditioning"] == ["136", 0] and not dangling(voice)
    assert not [k for k in voice["136"]["inputs"] if k.startswith("ref_audios.")] and not {"161", "162", "163"} & set(voice)
    assert build_workflow(name="minimax_h3_story_audio", prompt="V", ref_images=["s.png"], ref_audios=["v.wav"],
                          refmods={"image": ["s.safetensors"]})["136"]["class_type"] == "MiniMaxH3ReferenceToVideo", "voices keep the H3 node"
    # A picture take (2026-11-24): the sheets and the frame as pictures, no plate, no guides; each speaker's voice sample
    # on ref_audios in <Audio k> order (up to three: no audio take any more). A panel with no lines drops them all.
    pic, pic_t = build_workflow(name="minimax_h3_story_picture", prompt="P", duration_seconds=6, ref_images=["s.png", "frame.png"],
                                ref_audios=["v1.wav", "v2.wav"]), template("minimax_h3_story_picture")
    p = pic["136"]["inputs"]
    assert (p["ref_images.ref_image_1"], pic["152"]["inputs"]["image"], "153" in pic) == (["152", 0], "frame.png", False)
    assert {k: v for k, v in p.items() if k.startswith("ref_audios.")} == {"ref_audios.ref_audio_0": ["173", 0], "ref_audios.ref_audio_1": ["174", 0]}
    assert (pic["173"]["inputs"]["audio"], pic["174"]["inputs"]["audio"], "175" in pic) == ("v1.wav", "v2.wav", False)
    assert pic["126"]["inputs"]["conditioning"] == ["136", 0] and (p["width"], p["height"]) == (832, 480) and not dangling(pic)
    silent = build_workflow(name="minimax_h3_story_picture", prompt="P", ref_images=["s.png", "frame.png"])
    assert not {"173", "174", "175"} & set(silent) and not [k for k in silent["136"]["inputs"] if k.startswith("ref_audios.")] and not dangling(silent)
    assert {n for n in pic_t if pic.get(n) != pic_t[n]} <= {"138", "132", "136", "151", "152", "153", "154", "155", "156", "173", "174", "175"}
    # A frame: the plate cropped to the shot's size (X4's panel 28, a medium close-up from low: PIL's box 433,173,1231,634).
    fr = build_workflow(name="krea2_story_frame", prompt="F", reference_image="plate.png", shot_size="medium close-up", shot_angle="low",
                        lora_name="krea2_x.safetensors", lora_strength=1)
    assert {k: fr["74"]["inputs"][k] for k in ("x", "y", "width", "height")} == {"x": 433, "y": 173, "width": 798, "height": 461}
    wide = build_workflow(name="krea2_story_frame", prompt="F", reference_image="plate.png", shot_size="wide")["74"]["inputs"]
    assert (wide["x"], wide["y"], wide["width"], wide["height"]) == (0, 0, 1664, 960), "a wide shot is the whole plate"
    assert fr["72"]["inputs"]["image"] == "plate.png" and fr["57"]["inputs"]["lora_name"] == "krea2_x.safetensors"
    try:
        build_workflow(name="krea2_story_frame", prompt="F", shot_size="cowboy")
        raise AssertionError("an unknown size must fail")
    except ValueError:
        pass
    # A frame of two leads (backlog #12): each region's LoRA, strength and prompt into the regional node in its masks' order
    # (left, then right), the plate cropped as for one, and a job that doesn't name both refused.
    duo = "krea2_story_frame_two"
    two_t, two_meta = template(duo), _load_meta(duo)
    pair = [{"loraName": "a.safetensors", "loraStrength": 1, "positive": "a_trigger"}, {"loraName": "b.safetensors", "loraStrength": 0.8, "positive": "b_trigger"}]
    two = build_workflow(name=duo, prompt="F", reference_image="plate.png", shot_size="medium close-up", shot_angle="low", regions=pair)
    r = two["82"]["inputs"]
    assert (r["lora_1"], r["strength_1"], r["lora_2"], r["strength_2"]) == ("a.safetensors", 1.0, "b.safetensors", 0.8)
    assert (two["70"]["inputs"]["text"], two["76"]["inputs"]["text"], two["77"]["inputs"]["text"]) == ("F", "a_trigger", "b_trigger")
    assert (r["mask_1"], r["mask_2"], two_t["81"]["inputs"]["x"], two_t["79"]["inputs"]["width"]) == (["80", 0], ["81", 0], 832, 832), "left, then right"
    assert two["74"]["inputs"] == fr["74"]["inputs"] and two["72"]["inputs"]["image"] == "plate.png"
    assert all(two_meta[k] == _load_meta("krea2_story_frame")[k] for k in ("cropBySize", "cropLift", "plateSize")), "both frames crop alike"
    assert (two["52"]["inputs"]["model"], two["52"]["inputs"]["positive"], two["56"]["inputs"]["conditioning"]) == (["82", 0], ["82", 1], ["82", 1])
    assert {n for n in two_t if two_t[n] != two[n]} <= {"70", "72", "74", "76", "77", "82"} and not dangling(two)
    for wrong in (None, pair[:1]):
        try:
            build_workflow(name=duo, prompt="F", regions=wrong)
            raise AssertionError("a frame of two must name both")
        except ValueError:
            pass
    side = build_workflow(name=duo, prompt="F", regions=[pair[0], {"loraName": None, "loraStrength": 0, "positive": "a grey man"}])["82"]["inputs"]
    assert (side["lora_1"], side["lora_2"], side["strength_2"]) == ("a.safetensors", "None", 0.0), "a side character has no LoRA"
    assert "82" not in fr and build_workflow(name="krea2_story_frame", prompt="F", regions=pair) == build_workflow(name="krea2_story_frame", prompt="F"), \
        "a frame of one ignores regions"
    # A talking clip of two (2026-11-30): basic_workflow with her LoRA moved into LTXRegionalLoRA, her region left and
    # the side character's right with none, `turns` into the node; frames, size, frame and seed as for one.
    lt, lt_t = build_workflow(name="ltx2.5_two", prompt="B", duration_seconds=5, width=864, height=1152, filename_prefix="p",
                              reference_image="frame_f.png", regions=[pair[0], {"loraName": None, "loraStrength": 0, "positive": "a grey man"}],
                              turns="2@0 1@2.4"), template("ltx2.5_two")
    n = lt["5107"]["inputs"]
    assert (n["lora_1"], n["strength_1"], n["lora_2"], n["strength_2"], n["turns"]) == ("a.safetensors", 1.0, "None", 0.0, "2@0 1@2.4")
    assert (lt["2483"]["inputs"]["text"], lt["5105"]["inputs"]["text"], lt["5106"]["inputs"]["text"]) == ("B", "a_trigger", "a grey man")
    assert (n["mask_1"], n["mask_2"], lt_t["5104"]["inputs"]["x"], lt_t["5102"]["inputs"]["width"]) == (["5103", 0], ["5104", 0], 288, 288), "left, then right"
    assert (lt["4828"]["inputs"]["model"], lt["1241"]["inputs"]["positive"], n["model"], n["base"]) == (["5107", 0], ["5107", 1], ["5012", 0], ["2483", 0])
    assert "4990" not in lt and not dangling(lt) and lt["4979"]["inputs"]["value"] == 121 and lt["2004"]["inputs"]["image"] == "frame_f.png"
    assert {k: v for k, v in lt_t.items() if k not in ("4990", "4828", "1241") and not k.startswith("51")} == \
        {k: v for k, v in template("basic_workflow").items() if k not in ("4990", "4828", "1241")}, "otherwise basic_workflow, node for node"
    assert build_workflow(name="ltx2.5_two", prompt="B", regions=pair)["5107"]["inputs"]["turns"] == "1", "no turns: hers alone"
    assert "turns" not in build_workflow(name=duo, prompt="F", regions=pair, turns="1@0 2@1")["82"]["inputs"], "a picture has no turns"
    plate = build_workflow(name="krea2_story_plate", prompt="E")
    assert plate["70"]["inputs"]["text"] == "E" and (plate["51"]["inputs"]["width"], plate["51"]["inputs"]["height"]) == (1664, 960)
    print("workflow_builder self-check ok")
