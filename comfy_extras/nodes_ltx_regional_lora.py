"""LTX 2.5 Regional LoRA: two people's LTX person LoRAs in one clip, each on its own person.

The Krea 2 node's design (nodes_krea2_regional_lora.py), ported to LTX's audio+video DiT (comfy/ldm/lightricks/av_model.py):
  1. A gate per token, by the stream a LoRA'd layer reads (`stream`): video tokens gate by the person's MASK
     (one frame for the whole clip, or a batch spread over it), the text K/V of attn2 by prompt segment, and
     the audio tokens by `turns` (each speaker's LoRA voices their own seconds of the clip, 25 audio tokens a second).
  2. Each prompt through the embeddings connector alone (the `preprocess_text_embeds` swap): it attends across
     the whole prompt and pads it with learned registers to 1024 tokens, so a joined prompt would blend the three.
  3. Cross-attention masks: a person's video tokens read the base prompt and their own, the background the
     base only; each audio token reads the base and its speaker's. Text isn't updated per block in LTX, so only
     these two corners need masking. Video self-attention stays open (and on sage).

The base prompt is the whole scene, the action and every line in order, with no trigger in it; each person's prompt
is their trigger and their own look. `turns` switches whose LoRA voices the audio ('1@0 2@2.7 1@5.5'); it doesn't time
the lines: LTX takes the turns itself, and a line put in its speaker's own prompt instead is squeezed into that
speaker's seconds, which garbles or repeats it whenever the switch is off. The masks are the first frame's (the Krea 2
frame a clip opens on was drawn with them), held for the whole clip: right while each person stays on their side,
wrong once they cross or the camera orbits.

Measured on the 4080, 2026-11-30 (the 22B distilled int8, video-high's basic_workflow: 576x768, 8 steps, i2v 0.7
from a Krea2RegionalLoRA two-shot of Alina and Song Hye, 5 s, 3 seeds, both looking into the camera): ArcFace after
the first second, each face to its own persona / to the other's. No LoRA Alina .31 / .12, Song Hye .31 / .10;
Alina's LoRA alone .40 / .08 and .31 / .15; both stacked .36 / .16 and .37 / .17; this node .42 / .07 and .40 / .10;
its gates without the masks .40 / .06 and .39 / .10. A 10 s clip: stacked .36 / .15 and .37 / .17, this node
.44 / .06 and .37 / .10. Sampling is slower (the masked cross-attention leaves sage for PyTorch's SDPA over a prompt
three times as long; timed below). The speaker's LoRA still brings its own audio quirks (low voicing, a stray word):
gating keeps them to that voice, it doesn't remove them.
A conversation, same day (Alina left and Jason right, a Krea2RegionalLoRA two-shot, to the camera; she asks, he
answers, 6 s, 3 seeds; and a third turn, her again, 10 s): every variant, no LoRA included, gave a woman's voice in her
turns (190-270 Hz) and a man's in his (110-155 Hz), the right mouth moving most in each turn and all the lines in order;
LTX 2.5 takes turns by itself from the prompt. What the node adds is the faces (stacked Alina .42 / .08, Jason .50 /
.11; this node, lines in the base, .50 / .04 and .64 / .05) and each speaker's LoRA on their own lines only. With the
lines in the base, switches 0.8 s early or late left 4 of 4 clips whole; with each line in its speaker's prompt, 2 of 4
broke. Jason's LoRA was trained on clips with no speech, so it has no voice to carry: only Alina's could matter, and
a speaker-verification model (WavLM x-vectors) can't tell voices apart in LTX's audio, so whose voice it is is by ear.
Sampling a 10 s clip: 32 s against 24 s stacked, back to back.
Where it goes next: ai-chat docs/v1.1.4/BacklogFeatures.md #136.

tests-unit/comfy_extras_test/nodes_ltx_regional_lora_test.py checks which stream each layer reads, the token order
against LTX's patchify, the mask rules, the turns, the connector split, and a small LTX AV model end to end with eject. It
leans on av_model.py's block (its layer names and the attn2 / audio_attn2 calls) and model_base's extra_conds
calling preprocess_text_embeds: run it after any merge from upstream.
"""
import logging

import torch
import torch.nn.functional as F

import comfy.lora
import comfy.lora_convert
import comfy.utils
import comfy.weight_adapter
import folder_paths
from comfy.ldm.lightricks.av_model import LTXAVModel
from comfy.patcher_extension import PatcherInjection, WrappersMP
from comfy_extras.nodes_krea2_regional_lora import GatedHook, early

KEY = "ltx_regional_lora"


def stream(name):
    """What a LoRA'd layer in a block reads: video | vtext | audio | atext. name: transformer_blocks.N.<layer>.<proj>"""
    layer, proj = name.split(".")[2], name.split(".", 3)[3]
    kv = proj in ("to_k", "to_v")
    if layer == "attn2":
        return "vtext" if kv else "video"
    if layer == "audio_attn2":
        return "atext" if kv else "audio"
    if layer == "audio_to_video_attn":  # q: video, k/v: audio
        return "audio" if kv else "video"
    if layer == "video_to_audio_attn":  # q: audio, k/v: video
        return "video" if kv else "audio"
    return "audio" if layer.startswith("audio_") else "video"  # attn1, ff / audio_attn1, audio_ff


class State:
    def __init__(self, raw):
        self.raw = raw  # Gemma tokens of [base, person 1, person 2]
        self.lengths = raw  # after the connector, set by SplitConnector
        self.gates = None  # {stream: [None, person 1's, person 2's]}
        self.vmask = self.amask = None
        self.cache = None


class StreamHook(GatedHook):
    def __init__(self, module, adapter, strength, state, person, kind):
        super().__init__(module, adapter, strength, state, person, True)
        self.kind = kind

    def gate(self):
        return None if self.state.gates is None else self.state.gates[self.kind][self.person]


class Swap:
    """Replace a module's or the model's attribute `attr` while injected (a forward, or the connector)."""

    def __init__(self, obj, attr, make):
        self.obj, self.attr, self.make, self.original = obj, attr, make, None

    def inject(self):
        if self.original is None:
            self.original = getattr(self.obj, self.attr)
            setattr(self.obj, self.attr, self.make(self.original))

    def eject(self):
        if self.original is not None:
            delattr(self.obj, self.attr)  # the instance attribute goes, the class's method shows again
            self.original = None


def video_weights(mask, f, h, w):
    """A MASK (one frame, or a batch spread over the clip) as one weight per video token, in LTX's (f h w) order."""
    m = mask.reshape(-1, 1, mask.shape[-2], mask.shape[-1]).float()
    m = F.interpolate(m, size=(h, w), mode="bilinear", antialias=True).clamp(0, 1)[:, 0]
    return m[torch.linspace(0, m.shape[0] - 1, f).round().long()].flatten()  # ponytail: nearest mask frame per latent frame


def parse_turns(text):
    """'1', '0' or '1@0 2@2.8 1@5.5': whose LoRA voices the clip from when, in seconds (0 = no one's)."""
    turns = []
    for part in text.replace(",", " ").split():
        p, _, t = part.partition("@")
        turns.append((int(p), float(t or 0)))
    starts = [t for _, t in turns]
    if not turns or any(p not in (0, 1, 2) for p, _ in turns) or starts != sorted(starts):
        raise ValueError(f"{KEY}: turns {text!r}: want '1', or '1@0 2@2.8' (person@seconds, in order)")
    return turns


def speakers(turns, n, sec):
    """Each of n audio tokens' speaker (sec seconds apart): whoever's turn began last; 0 before the first."""
    t = torch.arange(n) * sec
    who = torch.zeros(n, dtype=torch.long)
    for p, start in turns:
        who[t >= start - 1e-6] = p
    return who


def masks_for(lengths, owner, who):
    """Who reads which prompt, True = may. lengths: text tokens of [base, person 1, person 2]; owner: each video
    token's person, 0 = the background; who: each audio token's speaker. Video (1, 1, Nv, Lt): a person's tokens read
    the base prompt and their own, the background the base only. Audio (1, 1, Na, Lt): the base and the speaker's."""
    seg = torch.repeat_interleave(torch.arange(len(lengths), device=owner.device), torch.tensor(lengths, device=owner.device))
    vmask = ((seg[None, :] == 0) | (seg[None, :] == owner[:, None]))[None, None]
    amask = ((seg[None, :] == 0) | (seg[None, :] == who.to(seg.device)[:, None]))[None, None]
    return seg, vmask, amask


def regional(root, people, raw, turns, mask_until):
    """people: [(adapters [(module, adapter, kind)], strength, MASK)]; turns: parse_turns'. The injections and the
    DIFFUSION_MODEL wrapper."""
    state = State(raw)
    hooks = [StreamHook(mod, ad, s, state, p, kind) for p, (ads, s, _) in enumerate(people, 1) for mod, ad, kind in ads]

    def split(original):
        def connector(context, unprocessed=False):
            if context.shape[1] != sum(state.raw):
                return original(context, unprocessed=unprocessed)
            outs = [original(c, unprocessed=unprocessed) for c in context.split(state.raw, dim=1)]
            state.lengths = [o.shape[1] for o in outs]
            return torch.cat(outs, dim=1)
        return connector

    def masked(get):
        def make(original):
            def forward(x, context=None, mask=None, **kw):
                m = get()
                return original(x, context=context, mask=m if m is not None and context.shape[1] == m.shape[-1] else mask, **kw)
            return forward
        return make

    swaps = [Swap(root, "preprocess_text_embeds", split)]
    for block in root.transformer_blocks:
        swaps += [Swap(block.attn2, "forward", masked(lambda: state.vmask)), Swap(block.audio_attn2, "forward", masked(lambda: state.amask))]

    def wrapper(executor, x, timestep, context, attention_mask, frame_rate, transformer_options, keyframe_idxs=None, **kwargs):
        ours = context.shape[1] == sum(state.lengths)
        if ours:
            if keyframe_idxs is not None and keyframe_idxs.shape[2] > 0:
                raise ValueError(f"{KEY}: guide/keyframe latents aren't supported")
            if kwargs.get("ref_audio") is not None:
                raise ValueError(f"{KEY}: reference audio (ID-LoRA) isn't supported")
            vx, na = (x[0], x[1].shape[2]) if isinstance(x, (list, tuple)) and len(x) > 1 else (x, 0)
            f, h, w = vx.shape[-3:]
            canvas = (f, h, w, na, vx.device, vx.dtype, tuple(state.lengths))
            if state.cache is None or state.cache[0] != canvas:
                dev, dt = vx.device, vx.dtype
                weights = [video_weights(m, f, h, w).to(dev) for _, _, m in people]
                owner = torch.stack([torch.full_like(weights[0], 0.5)] + weights).argmax(0)  # under half: background
                ap = root.a_patchifier
                who = speakers(turns, na, ap.hop_length * ap.audio_latent_downsample_factor / ap.sample_rate).to(dev)
                seg, vmask, amask = masks_for(state.lengths, owner, who)
                n = range(1, len(people) + 1)
                talks = [None] + [bool((who == p).any()) for p in n]
                gates = {"video": [None] + [wt.to(dt)[None, :, None] for wt in weights],
                         "vtext": [None] + [(seg == p).to(dt)[None, :, None] for p in n],
                         "audio": [None] + [(who == p).to(dt)[None, :, None] if talks[p] else None for p in n],
                         "atext": [None] + [(seg == p).to(dt)[None, :, None] if talks[p] else None for p in n]}
                state.cache = (canvas, gates, vmask, amask)
                logging.info(f"[{KEY}] {f}x{h}x{w} video tokens, {na} audio, prompts {state.lengths}, regions "
                             f"{[int((owner == p).sum()) for p in range(len(people) + 1)]}, audio tokens per speaker "
                             f"{[int((who == p).sum()) for p in range(len(people) + 1)]}")
            _, state.gates, vmask, amask = state.cache
            on = early(transformer_options, mask_until)
            state.vmask, state.amask = (vmask, amask) if on else (None, None)
        try:
            return executor(x, timestep, context, attention_mask, frame_rate, transformer_options, keyframe_idxs, **kwargs)
        finally:
            state.gates, state.vmask, state.amask = None, None, None

    return hooks + swaps, wrapper


def adapters_of(model, lora_name):
    """(module, adapter, stream) for every block layer an LTX LoRA trains."""
    sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora_name), safe_load=True)
    loaded = comfy.lora.load_lora(comfy.lora_convert.convert_lora(sd), comfy.lora.model_lora_keys_unet(model.model, {}))
    out = []
    for key, adapter in loaded.items():
        name = key[:-len(".weight")] if isinstance(key, str) and key.endswith(".weight") else ""
        plain = isinstance(adapter, comfy.weight_adapter.LoRAAdapter) and all(w is None for w in adapter.weights[3:])
        if plain and name.startswith("diffusion_model.transformer_blocks."):
            out.append((comfy.utils.get_attr(model.model, name), adapter, stream(name[len("diffusion_model."):])))
        else:
            logging.warning(f"[{KEY}] {lora_name}: {key} can't be gated, left out")
    if not out:
        raise ValueError(f"{lora_name} has no LTX block layers")
    return out


class LTXRegionalLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        loras = ["None"] + folder_paths.get_filename_list("loras")
        strength = ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01})
        return {"required": {
            "model": ("MODEL",), "base": ("CONDITIONING", {"tooltip": "The whole scene, the action and every line in order. No trigger words."}),
            "lora_1": (loras,), "strength_1": strength, "mask_1": ("MASK", {"tooltip": "One frame, or a batch spread over the clip."}),
            "prompt_1": ("CONDITIONING", {"tooltip": "Person 1 alone, their trigger first."}),
            "lora_2": (loras,), "strength_2": strength, "mask_2": ("MASK",), "prompt_2": ("CONDITIONING",),
            "mask_until": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "turns": ("STRING", {"default": "1", "tooltip": "Whose LoRA voices the clip from when: '1', or '1@0 2@2.7 1@5.5' "
                                 "(person@seconds); 0 = no one's. Keep every line in the base prompt: this switches voices, "
                                 "LTX times the lines."}),
        }}

    RETURN_TYPES = ("MODEL", "CONDITIONING")
    FUNCTION = "apply"
    CATEGORY = "model/loaders"

    def apply(self, model, base, lora_1, strength_1, mask_1, prompt_1, lora_2, strength_2, mask_2, prompt_2, mask_until, turns):
        root = model.model.diffusion_model
        if not isinstance(root, LTXAVModel):
            raise ValueError(f"{KEY} is for LTX 2.5 audio-video, not {type(root).__name__}")
        conds = [base[0][0], prompt_1[0][0], prompt_2[0][0]]
        people = [([] if lora == "None" else adapters_of(model, lora), s, m)
                  for lora, s, m in ((lora_1, strength_1, mask_1), (lora_2, strength_2, mask_2))]
        injections, wrapper = regional(root, people, [c.shape[1] for c in conds], parse_turns(turns), mask_until)
        m = model.clone()
        m.set_injections(KEY, [PatcherInjection(inject=lambda _: [h.inject() for h in injections],
                                                eject=lambda _: [h.eject() for h in reversed(injections)])])
        m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, KEY, wrapper)
        return (m, [[torch.cat(conds, dim=1), base[0][1].copy()]])


NODE_CLASS_MAPPINGS = {"LTXRegionalLoRA": LTXRegionalLoRA}
NODE_DISPLAY_NAME_MAPPINGS = {"LTXRegionalLoRA": "LTX 2.5 Regional LoRA (two people)"}
