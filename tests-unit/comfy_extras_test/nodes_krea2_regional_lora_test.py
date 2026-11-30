import torch

import comfy.model_management
import comfy.ops
from comfy.ldm.krea2.model import SingleStreamDiT
from comfy.patcher_extension import WrappersMP
from comfy.weight_adapter.lora import LoRAAdapter
from comfy_extras.nodes_krea2_regional_lora import KEY, GatedHook, State, joint_mask, regional, token_weights

dev = comfy.model_management.get_torch_device()


def lora_for(module, rank=2):
    out_f, in_f = module.weight.shape
    return LoRAAdapter(set(), (torch.randn(out_f, rank, device=dev) * 0.3, torch.randn(rank, in_f, device=dev) * 0.3, None, None, None, None))


def tiny_krea2():
    torch.manual_seed(0)
    root = SingleStreamDiT(features=128, heads=4, kvheads=2, multiplier=2, layers=2, txtdim=64, txtlayers=3,
                           txtheads=4, txtkvheads=4, operations=comfy.ops.disable_weight_init, device=dev)
    for p in root.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return root


def test_gate_matches_merged_lora():
    """A gate of 1 is ComfyUI's merged LoRA, 0 the bare layer, 0.5 half the delta; ejecting restores the layer."""
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 6, bias=False, device=dev)
    ad = lora_for(lin)
    up, down = ad.weights[0].clone(), ad.weights[1].clone()
    st = State([1, 1, 1], 2)
    hook = GatedHook(lin, ad, 0.7, st, 1, True)
    hook.inject()
    x = torch.randn(1, 3, 8, device=dev)
    st.gates[1] = torch.tensor([1.0, 0.0, 0.5], device=dev)[None, :, None]
    for t, s in enumerate([0.7, 0.0, 0.35]):
        assert torch.allclose(lin(x)[:, t], x[:, t] @ (lin.weight + s * up @ down).T, atol=1e-5), t
    hook.eject()
    assert torch.equal(lin(x), x @ lin.weight.T)


def test_token_order_matches_patchify():
    """A top-left MASK lights exactly the tokens Krea 2's patchify puts top-left."""
    root = tiny_krea2()
    lat = torch.zeros(1, 16, 12, 20, device=dev)
    lat[:, :, :6, :10] = 1  # the top-left quarter of a 12 x 20 latent (a 6 x 10 token grid)
    img, _, h, w = root.process_img(lat)
    pix = torch.zeros(96, 160)
    pix[:48, :80] = 1  # the same quarter as a picture's MASK
    assert torch.equal(token_weights(pix, h, w).to(dev) > 0.5, img[0, :, 0] > 0.5)


def test_joint_mask_rules():
    """Text: base 0-1, person 1's prompt 2, person 2's 3; image 4..9."""
    m = joint_mask([2, 1, 1], torch.tensor([0, 1, 1, 2, 2, 0]))[0, 0]
    assert not m[2, 3] and not m[3, 2] and not m[2, 0]  # the prompts never read each other
    assert m[2, 5] and m[2, 6] and not m[2, 4] and not m[2, 7]  # person 1's prompt reads only region 1
    assert m[0, 4:].all() and m[1, :2].all()  # the base prompt reads the whole image and itself
    assert m[5, :3].all() and not m[5, 3]  # region 1 reads the base prompt and person 1's, never person 2's
    assert m[4, :2].all() and not m[4, 2:4].any()  # the background reads the base prompt only
    assert m[4:, 4:].all()  # image -> image is open


def test_end_to_end_and_eject():
    """A small Krea 2: two LoRAs on the same layers, the mask on every step, and after ejecting the bare model
    again (ejecting first-in-first-out leaves a hook calling None)."""
    root = tiny_krea2()
    lengths = [3, 2, 2]
    x = torch.randn(1, 16, 12, 20, device=dev)
    t = torch.tensor([0.5], device=dev)
    ctx = torch.randn(1, sum(lengths), 3 * 64, device=dev)
    bare = root(x, t, ctx)
    left, right = torch.zeros(96, 160), torch.zeros(96, 160)
    left[:, :80], right[:, 80:] = 1, 1
    layers = [(name, mod) for name, mod in root.named_modules() if isinstance(mod, torch.nn.Linear)
              and (name.startswith("blocks.") or name.startswith("txtfusion."))]
    people = [([(mod, lora_for(mod), name.startswith("blocks.")) for name, mod in layers], 1.0, mask) for mask in (left, right)]
    hooks, wrapper, attn_patch = regional(root, people, lengths, 1.0)
    masked = []
    opts = {"wrappers": {WrappersMP.DIFFUSION_MODEL: {KEY: [wrapper]}},
            "patches": {"attn1_patch": [lambda *a, **k: masked.append(attn_patch(*a, **k)) or masked[-1]]}}
    for hk in hooks:
        hk.inject()
    gated = root(x, t, ctx, transformer_options=opts)
    for hk in reversed(hooks):
        hk.eject()
    assert gated.shape == bare.shape and torch.isfinite(gated).all() and not torch.allclose(gated, bare)
    assert len(masked) == 2 and all("attn_mask" in r for r in masked)  # one per block
    st = hooks[0].state  # arm every gate: a hook still wired in would now change the output
    st.gates, st.text_on = [None] + [torch.ones(1, sum(lengths) + 6 * 10, 1, device=dev)] * 2, 1
    assert torch.equal(root(x, t, ctx), bare)


def test_a_person_without_a_lora():
    """A side character (LoRA None): no hooks of their own, still masked to their region every block; with the lead's
    LoRA at zero the mask alone still binds each prompt to its half (the picture isn't the bare model's)."""
    root = tiny_krea2()
    lengths = [3, 2, 2]
    x = torch.randn(1, 16, 12, 20, device=dev)
    t = torch.tensor([0.5], device=dev)
    ctx = torch.randn(1, sum(lengths), 3 * 64, device=dev)
    left, right = torch.zeros(96, 160), torch.zeros(96, 160)
    left[:, :80], right[:, 80:] = 1, 1
    layers = [(name, mod) for name, mod in root.named_modules() if isinstance(mod, torch.nn.Linear) and name.startswith("blocks.")]

    def run(strength):
        lead = [(mod, lora_for(mod), True) for _, mod in layers]
        hooks, wrapper, attn_patch = regional(root, [(lead, strength, left), ([], 1.0, right)], lengths, 1.0)
        masked = []
        opts = {"wrappers": {WrappersMP.DIFFUSION_MODEL: {KEY: [wrapper]}},
                "patches": {"attn1_patch": [lambda *a, **k: masked.append(attn_patch(*a, **k)) or masked[-1]]}}
        for hk in hooks:
            hk.inject()
        try:
            return root(x, t, ctx, transformer_options=opts), hooks, masked
        finally:
            for hk in reversed(hooks):
                hk.eject()

    out, hooks, masked = run(1.0)
    assert all(h.person == 1 for h in hooks if isinstance(h, GatedHook)) and len(hooks) == len(layers) + 1
    assert torch.isfinite(out).all() and len(masked) == 2 and all("attn_mask" in r for r in masked)
    plain, _, _ = run(0.0)
    assert not torch.allclose(out, plain) and not torch.allclose(plain, root(x, t, ctx)), "the mask alone changes the picture"
