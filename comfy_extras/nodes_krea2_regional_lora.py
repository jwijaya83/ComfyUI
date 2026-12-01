"""Krea 2 Regional LoRA: two people's Krea 2 LoRAs in one picture, each on its own person.

Stacked, two person LoRAs blend: a LoRA's delta W changes EVERY token, so both faces get both deltas
whatever the prompt says. The base model keeps "Obama on the left, Trump on the right" apart through
attention, each region bound to its own words. This node gives each LoRA the same binding:

  1. A gate per token. Krea 2 is single-stream (comfy/ldm/krea2/model.py): text and image tokens run
     through the same 28 blocks as one sequence [text | image], so one gate covers both. Each LoRA runs
     beside the frozen int8 weights (ComfyUI's bypass path, comfy/weight_adapter/bypass.py) and its
     delta is multiplied by its gate: 1 on its person's own prompt and on their region's image tokens
     (soft where the mask is), 0 elsewhere. The base prompt and the background get no person's LoRA.
  2. Each prompt fused alone. Krea 2's txtfusion refiner attends across the whole prompt, so the three
     prompts (base, person 1, person 2) are fused one at a time, each with only its own LoRA on. It has
     no positions, so this IS a block-diagonal mask: the same as three separate prompts.
  3. A joint-attention mask. Krea 2 has no cross-attention: what plays that part is the image->text
     corner of one joint attention. A person's image tokens read the base prompt and their own, never
     the other person's; a person's prompt reads only itself and their region (prompt tokens are
     rewritten every block by what they read, so text->image and text->text are masked too); the base
     prompt reads every image token. Image->image stays open: closed between the two halves (tried),
     each half drew a whole picture of its own, seam and all. Held for the first `mask_until` of the
     steps. Sage takes no mask, so those steps run on PyTorch's SDPA.

The regions are given (two MASKs, e.g. the left and right of the frame): the layout is decided before
the first step, where the base model decides it itself. Each person's prompt is their own
CLIPTextEncode: their trigger and their own look, never the other person (a prompt describing both drew
a third person). The base prompt is the whole scene, with no trigger in it. A mask only says whose LoRA
runs where: how big and how far away each person is comes from the base prompt. Cover each person's head
and hair. Masks may touch but shouldn't overlap: where they do, both LoRAs run (stacked, there) and that
patch reads person 1's prompt.

Measured on the 4080, 2026-11-29 (Krea 2 Turbo int8, 1664x960, 8 steps, the realism LoRA at 0.5): each
face's ArcFace cosine to its own persona's pictures / to the other's, 3-4 seeds a pair. Stacked LoRAs
against this node: Alina + Song Hye .52 / .27 against .54 / .17; the two swapped .52 / .32 against
.54 / .19; Jason + Alina .56 / .15 against .62 / .09; on the frame recipe (img2img 0.85 from a plate)
.48 / .21 against .47 / .12. Masked attention adds a little over the gates alone (.51 / .17), and holding
it for half the steps scores the same. Warm, a picture takes ~13 s where one LoRA takes ~10-12 s. Eight
film shots with shaped masks (a shallow-focus close-up with a figure behind, over the shoulder, profiles
face to face, an extreme wide, a night chase in rain, through a windshield, up a staircase, a slow dance),
3 seeds each: likeness .44 either way, the other's face .19 stacked against .09.
A person's LoRA may be None: a side character with no LoRA, kept to their half by their own prompt and the attention mask
alone, and out of the other person's LoRA. Alina's LoRA over the whole picture drew Jostein beside her as a generic old
man (ArcFace .27 to his sheet, 4 seeds); with her LoRA on her half and his look as the other half's prompt, .445, as like
him as when he is drawn alone (.43).
Where it goes next: ai-chat docs/v1.1.4/BacklogFeatures.md #12 and #134.

tests-unit/comfy_extras_test/nodes_krea2_regional_lora_test.py checks a gate against a merged LoRA, the token
order against Krea 2's patchify, the mask's rules, and that ejecting leaves the model exactly as it was. It
leans on Krea 2's model code (txtfusion, the token order) and ComfyUI's bypass hook: run it after any merge
from upstream.
"""
import logging
import math

import torch
import torch.nn.functional as F

import comfy.lora
import comfy.lora_convert
import comfy.utils
import comfy.weight_adapter
import folder_paths
from comfy.ldm.krea2.model import SingleStreamDiT
from comfy.patcher_extension import PatcherInjection, WrappersMP
from comfy.weight_adapter.bypass import BypassForwardHook

KEY = "krea2_regional_lora"


class State:
    """What this forward pass gates. The wrapper sets it, the hooks and the attention patch read it."""

    def __init__(self, lengths, people):
        self.lengths = lengths  # text tokens of [base, person 1, person 2, ...]
        self.ours = False  # this forward is our prompt (a negative of another length is not)
        self.gates = [None] * (people + 1)  # by person: (1, L, 1) over [text | image], None = off
        self.text_on = 0  # the prompt txtfusion is fusing: 0 = the base, i = person i
        self.mask = None  # (1, 1, L, L) bool, None = no mask this step
        self.cache = None  # (canvas, gates, mask) of the last canvas


class GatedHook(BypassForwardHook):
    """ComfyUI's bypass LoRA (its inject, eject and weights on the GPU), the delta times its person's gate.
    The gate goes on the rank-r hidden and the delta is added in place: on a 6144 -> 16384 layer at 6,500
    tokens that is +0.8 ms a LoRA, where ComfyUI's h() and then the gate on the full output cost +3.0 ms."""

    def __init__(self, module, adapter, strength, state, person, joint):
        super().__init__(module, adapter, multiplier=strength)
        self.state, self.person, self.joint = state, person, joint
        down, alpha = adapter.weights[1], adapter.weights[2]
        self.scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)

    def gate(self):
        """This layer's gate now: a (1, L, 1) tensor, a number, or None for off."""
        if self.joint:
            return self.state.gates[self.person]
        return 1 if self.state.text_on == self.person else None  # a txtfusion layer: on while its person's prompt is fused

    def _bypass_forward(self, x, *args, **kwargs):
        out = self.original_forward(x, *args, **kwargs)
        g = self.gate()
        if g is None:
            return out
        up, down = self.adapter.weights[0].to(out.dtype), self.adapter.weights[1].to(x.dtype)
        hidden = (F.linear(x, down) * (g * self.scale)).to(out.dtype)
        out.view(-1, out.shape[-1]).addmm_(hidden.reshape(-1, hidden.shape[-1]), up.T)  # view: never a silent copy
        return out


class SplitTextFusion:
    """Krea 2's txtfusion run once per prompt, with only that prompt's person's LoRA on."""

    def __init__(self, module, state):
        self.module, self.state, self.original = module, state, None

    def forward(self, x, mask=None, transformer_options={}):
        if not self.state.ours:
            return self.original(x, mask=mask, transformer_options=transformer_options)
        outs, start = [], 0
        for person, n in enumerate(self.state.lengths):
            self.state.text_on = person
            outs.append(self.original(x[:, start:start + n], mask=mask, transformer_options=transformer_options))
            start += n
        self.state.text_on = 0
        return torch.cat(outs, dim=1)

    def inject(self):
        if self.original is None:
            self.original, self.module.forward = self.module.forward, self.forward

    def eject(self):
        if self.original is not None:
            self.module.forward, self.original = self.original, None


def token_weights(mask, h, w):
    """A MASK as one weight per image token, in Krea 2's order (row-major over the h x w token grid)."""
    m = mask.reshape(-1, mask.shape[-2], mask.shape[-1])[:1, None].float()
    return F.interpolate(m, size=(h, w), mode="bilinear", antialias=True).clamp(0, 1).flatten()


def joint_mask(lengths, owner):
    """Who may read whom in [base prompt | person 1's | person 2's | image], True = may.
    owner: each image token's person, 0 = the background."""
    dev = owner.device
    seg = torch.repeat_interleave(torch.arange(len(lengths), device=dev), torch.tensor(lengths, device=dev))
    group = torch.cat([seg, owner])  # 0 = the base prompt or the background, i = person i
    image = torch.arange(group.numel(), device=dev) >= seg.numel()
    qg, kg, qi, ki = group[:, None], group[None, :], image[:, None], image[None, :]
    m = ~qi & ~ki & (kg == qg)  # a prompt reads itself
    m |= ~qi & ki & ((qg == 0) | (kg == qg))  # the base prompt reads the whole image, a person's prompt their region
    m |= qi & ~ki & ((kg == 0) | (kg == qg))  # an image token reads the base prompt and its own person's
    m |= qi & ki  # and every image token
    return m[None, None]


def early(transformer_options, until):
    """Is this step within the first `until` of the run's steps?"""
    if until >= 1 or until <= 0:
        return until >= 1
    sigmas, sigma = transformer_options.get("sample_sigmas"), transformer_options.get("sigmas")
    if sigmas is None or sigma is None:
        return True
    step = int((sigmas.to(sigma.device) - sigma.flatten()[0]).abs().argmin())
    return step < until * (len(sigmas) - 1)


def regional(root, people, lengths, mask_until):
    """root: Krea 2's SingleStreamDiT. people: [(adapters [(module, adapter, joint)], strength, MASK)].
    The hooks to inject (eject in reverse), the DIFFUSION_MODEL wrapper and the attn1 patch."""
    state = State(lengths, len(people))
    hooks = [GatedHook(mod, ad, s, state, p, joint) for p, (ads, s, _) in enumerate(people, 1) for mod, ad, joint in ads]
    hooks.append(SplitTextFusion(root.txtfusion, state))
    masks = [m for _, _, m in people]

    def wrapper(executor, x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs):
        state.ours = context.shape[1] == sum(lengths)
        if state.ours:
            if ref_latents:
                raise ValueError(f"{KEY}: reference latents aren't supported")
            h, w = math.ceil(x.shape[-2] / root.patch), math.ceil(x.shape[-1] / root.patch)  # its token grid
            canvas, text = (h, w, x.device, x.dtype), sum(lengths)
            if state.cache is None or state.cache[0] != canvas:
                weights = [token_weights(m, h, w).to(x.device) for m in masks]
                gates = [None]
                for person, wt in enumerate(weights, 1):
                    g = torch.zeros(text + h * w, device=x.device)
                    start = sum(lengths[:person])
                    g[start:start + lengths[person]] = 1
                    g[text:] = wt
                    gates.append(g.to(x.dtype)[None, :, None])
                owner = torch.stack([torch.full_like(weights[0], 0.5)] + weights).argmax(0)  # under half: background
                state.cache = (canvas, gates, joint_mask(lengths, owner))
            _, state.gates, mask = state.cache
            state.mask = mask if early(transformer_options, mask_until) else None
        try:
            return executor(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)
        finally:
            state.ours, state.gates, state.mask, state.text_on = False, [None] * len(state.gates), None, 0

    def attn_patch(q, k, v, pe=None, attn_mask=None, extra_options=None):
        m = state.mask
        return {"attn_mask": m} if m is not None and m.shape[-1] == q.shape[2] else {}

    return hooks, wrapper, attn_patch


def adapters_of(model, lora_name):
    """(module, adapter, joint) for every layer a Krea 2 LoRA trains: joint = one of the 28 blocks."""
    sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora_name), safe_load=True)
    loaded = comfy.lora.load_lora(comfy.lora_convert.convert_lora(sd), comfy.lora.model_lora_keys_unet(model.model, {}))
    out = []
    for key, adapter in loaded.items():
        name = key[:-len(".weight")] if isinstance(key, str) and key.endswith(".weight") else ""
        joint, text = name.startswith("diffusion_model.blocks."), name.startswith("diffusion_model.txtfusion.")
        plain = isinstance(adapter, comfy.weight_adapter.LoRAAdapter) and all(w is None for w in adapter.weights[3:])  # no mid, DoRA
        if plain and (joint or text):
            out.append((comfy.utils.get_attr(model.model, name), adapter, joint))
        else:
            logging.warning(f"[{KEY}] {lora_name}: {key} can't be gated, left out")
    if not out:
        raise ValueError(f"{lora_name} has no Krea 2 layers")
    return out


class Krea2RegionalLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        loras = ["None"] + folder_paths.get_filename_list("loras")  # None: a person bound by their prompt and region alone
        strength = ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01})
        return {"required": {
            "model": ("MODEL",),
            "base": ("CONDITIONING", {"tooltip": "The scene for everyone: the place, the light, who stands where. No trigger words."}),
            "lora_1": (loras,), "strength_1": strength, "mask_1": ("MASK",),
            "prompt_1": ("CONDITIONING", {"tooltip": "Person 1 alone, their trigger first."}),
            "lora_2": (loras,), "strength_2": strength, "mask_2": ("MASK",),
            "prompt_2": ("CONDITIONING", {"tooltip": "Person 2 alone, their trigger first."}),
            "mask_until": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                     "tooltip": "The share of the steps the attention mask holds for. The LoRA gates hold for all of them."}),
        }}

    RETURN_TYPES = ("MODEL", "CONDITIONING")
    FUNCTION = "apply"
    CATEGORY = "model/loaders"
    DESCRIPTION = "Two Krea 2 person LoRAs in one picture without their faces blending: each LoRA only on its own person's prompt and region."

    def apply(self, model, base, lora_1, strength_1, mask_1, prompt_1, lora_2, strength_2, mask_2, prompt_2, mask_until):
        root = model.model.diffusion_model
        if not isinstance(root, SingleStreamDiT):
            raise ValueError(f"{KEY} is for Krea 2, not {type(root).__name__}")
        conds = [base[0][0], prompt_1[0][0], prompt_2[0][0]]
        people = [([] if lora == "None" else adapters_of(model, lora), s, m)
                  for lora, s, m in ((lora_1, strength_1, mask_1), (lora_2, strength_2, mask_2))]
        hooks, wrapper, attn_patch = regional(root, people, [c.shape[1] for c in conds], mask_until)

        def inject(_):
            for h in hooks:
                h.inject()

        def eject(_):  # last in, first out: each hook puts back the forward it found
            for h in reversed(hooks):
                h.eject()

        m = model.clone()
        m.set_injections(KEY, [PatcherInjection(inject=inject, eject=eject)])
        m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, KEY, wrapper)
        m.set_model_attn1_patch(attn_patch)
        return (m, [[torch.cat(conds, dim=1), base[0][1].copy()]])


NODE_CLASS_MAPPINGS = {"Krea2RegionalLoRA": Krea2RegionalLoRA}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2RegionalLoRA": "Krea 2 Regional LoRA (two people)"}

