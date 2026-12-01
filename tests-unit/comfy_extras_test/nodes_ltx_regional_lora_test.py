import torch

import comfy.model_management
import comfy.ops
from comfy.ldm.lightricks.av_model import LTXAVModel
from comfy.patcher_extension import WrappersMP
from comfy.weight_adapter.lora import LoRAAdapter
from comfy_extras.nodes_ltx_regional_lora import KEY, masks_for, parse_turns, regional, speakers, stream, video_weights

dev = comfy.model_management.get_torch_device()


def lora_for(module, rank=2):
    out_f, in_f = module.weight.shape
    return LoRAAdapter(set(), (torch.randn(out_f, rank, device=dev) * 0.3, torch.randn(rank, in_f, device=dev) * 0.3, None, None, None, None))


def tiny_ltxav():
    """LTX 2.5's flags (the 22B's safetensors config), small: gated attention, cross-attention adaLN, captions
    projected before the connector, split RoPE, 128 connector registers."""
    torch.manual_seed(0)
    root = LTXAVModel(in_channels=16, audio_in_channels=128, cross_attention_dim=64, audio_cross_attention_dim=32,
                      attention_head_dim=32, audio_attention_head_dim=16, num_attention_heads=2, audio_num_attention_heads=2,
                      caption_channels=96, num_layers=2, causal_temporal_positioning=True, use_middle_indices_grid=True,
                      av_ca_timestep_scale_multiplier=1000.0, apply_gated_attention=True, cross_attention_adaln=True,
                      caption_proj_before_connector=True, caption_projection_first_linear=False, ff_bias=False, connector_apply_gated_attention=True,
                      connector_attention_head_dim=32, connector_num_attention_heads=2, connector_num_layers=1,
                      audio_connector_attention_head_dim=16, audio_connector_num_attention_heads=2,
                      operations=comfy.ops.disable_weight_init, device=dev)
    for p in root.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return root


def inputs(raw=(5, 3, 4)):
    torch.manual_seed(1)
    x = [torch.randn(1, 16, 3, 4, 6, device=dev), torch.randn(1, 8, 10, 16, device=dev)]  # video f 3, h 4, w 6; audio 10
    t = torch.tensor([0.5], device=dev)
    raw_ctx = torch.randn(1, sum(raw), 96, device=dev)  # Gemma's, before the connector
    return x, t, raw_ctx


def test_stream_rules():
    s = lambda layer: stream(f"transformer_blocks.7.{layer}")
    assert [s(n) for n in ("attn1.to_k", "attn2.to_q", "attn2.to_out.0", "attn2.to_gate_logits", "ff.net.0.proj", "ff.net.2")] == ["video"] * 6
    assert s("attn2.to_k") == s("attn2.to_v") == "vtext" and s("audio_attn2.to_k") == s("audio_attn2.to_v") == "atext"
    assert [s(n) for n in ("audio_attn1.to_q", "audio_attn2.to_q", "audio_attn2.to_out.0", "audio_ff.net.2")] == ["audio"] * 4
    assert s("audio_to_video_attn.to_q") == s("audio_to_video_attn.to_out.0") == "video"  # video reads the audio
    assert s("audio_to_video_attn.to_k") == s("audio_to_video_attn.to_v") == "audio"
    assert s("video_to_audio_attn.to_q") == s("video_to_audio_attn.to_gate_logits") == "audio"  # the audio reads the video
    assert s("video_to_audio_attn.to_k") == s("video_to_audio_attn.to_v") == "video"


def test_token_order_matches_patchify():
    """A MASK's weights land on the tokens LTX's patchify puts there; a MASK batch is spread over the latent frames."""
    root = tiny_ltxav()
    lat = torch.zeros(1, 16, 3, 4, 6, device=dev)
    lat[:, :, :, :2, :3] = 1  # top-left quarter, every frame
    tokens, _ = root.patchifier.patchify(lat)
    pix = torch.zeros(128, 192)
    pix[:64, :96] = 1
    assert torch.equal(video_weights(pix, 3, 4, 6).to(dev) > 0.5, tokens[0, :, 0] > 0.5)
    left, right = torch.zeros(128, 192), torch.zeros(128, 192)
    left[:, :96], right[:, 96:] = 1, 1
    wt = video_weights(torch.stack([left, right]), 3, 4, 6).reshape(3, 4, 6)
    assert (wt[0, :, :3] > 0.5).all() and (wt[0, :, 3:] < 0.5).all()  # the first frame: the first mask
    assert (wt[2, :, 3:] > 0.5).all() and (wt[2, :, :3] < 0.5).all()  # the last: the last


def test_mask_rules():
    """Text: base 0-1, person 1's prompt 2, person 2's 3. Video tokens owned by 0, 1, 2; audio tokens spoken by 0, 1, 2."""
    seg, v, a = masks_for([2, 1, 1], torch.tensor([0, 1, 2]), torch.tensor([1, 2, 0]))
    v, a = v[0, 0], a[0, 0]
    assert v[0].tolist() == [True, True, False, False]  # the background reads the base prompt only
    assert v[1].tolist() == [True, True, True, False]  # person 1's region: the base and their own
    assert v[2].tolist() == [True, True, False, True]
    assert a[0].tolist() == [True, True, True, False]  # person 1's turn: the base and their prompt
    assert a[1].tolist() == [True, True, False, True]
    assert a[2].tolist() == [True, True, False, False]  # no one's: the base only


def test_turns():
    assert parse_turns("1") == [(1, 0.0)] and parse_turns("1@0, 2@2.8 1@5") == [(1, 0.0), (2, 2.8), (1, 5.0)]
    for bad in ("", "3", "1@2 2@1", "x"):
        try:
            parse_turns(bad)
            assert False, bad
        except ValueError:
            pass
    assert speakers(parse_turns("1@0 2@0.12"), 5, 0.04).tolist() == [1, 1, 1, 2, 2]  # 25 audio tokens a second
    assert speakers(parse_turns("2@0.08"), 4, 0.04).tolist() == [0, 0, 2, 2]  # no one before the first turn


def test_connector_runs_each_prompt_alone():
    """The joined prompt comes out as the three prompts run through the connector one at a time."""
    root = tiny_ltxav()
    raw = [5, 3, 4]
    _, _, ctx = inputs(raw)
    injections, _ = regional(root, [([], 1.0, torch.ones(8, 8)), ([], 1.0, torch.ones(8, 8))], raw, [(1, 0.0)], 1.0)
    alone = torch.cat([root.preprocess_text_embeds(c, unprocessed=True) for c in ctx.split(raw, dim=1)], dim=1)
    for i in injections:
        i.inject()
    joined = root.preprocess_text_embeds(ctx, unprocessed=True)
    for i in reversed(injections):
        i.eject()
    assert joined.shape == (1, 3 * 1024, 96) and torch.allclose(joined, alone, atol=1e-5)
    assert "preprocess_text_embeds" not in vars(root)  # ejected: the class's own method again


def test_end_to_end_and_eject():
    """Two LoRAs on every block layer through the real AV block: the masks change the clip, both LoRAs do, and
    ejecting leaves the bare model."""
    root = tiny_ltxav()
    raw = [5, 3, 4]
    x, t, ctx = inputs(raw)
    left, right = torch.zeros(128, 192), torch.zeros(128, 192)
    left[:, :96], right[:, 96:] = 1, 1

    def forward(transformer_options={}):
        c = root.preprocess_text_embeds(ctx, unprocessed=True)
        out = root([v.clone() for v in x], t, c, None, frame_rate=24, transformer_options=transformer_options, a_timestep=t)
        return torch.cat([o.flatten() for o in out])

    bare = forward()
    layers = [(n, m) for n, m in root.named_modules() if isinstance(m, torch.nn.Linear) and n.startswith("transformer_blocks.")]

    def run(mask_until, strength=1.0, turns="1"):
        people = [([(m, lora_for(m), stream(n)) for n, m in layers], strength, mk) for mk in (left, right)]
        injections, wrapper = regional(root, people, raw, parse_turns(turns), mask_until)
        for i in injections:
            i.inject()
        try:
            return forward({"wrappers": {WrappersMP.DIFFUSION_MODEL: {KEY: [wrapper]}}})
        finally:
            for i in reversed(injections):
                i.eject()

    torch.manual_seed(2)
    masked = run(1.0)
    torch.manual_seed(2)
    gates_only = run(0.0)
    torch.manual_seed(2)
    no_lora = run(1.0, strength=0.0)
    torch.manual_seed(2)
    talk = run(1.0, turns="1@0 2@0.2")  # the audio's 10 tokens: person 1 for 0.2 s, then person 2
    audio = lambda out: out[x[0].numel():]
    assert torch.isfinite(talk).all() and not torch.allclose(audio(talk), audio(masked))  # the turn reaches the audio
    assert torch.isfinite(masked).all() and not torch.allclose(masked, gates_only)  # the masks reach attn2 / audio_attn2
    assert not torch.allclose(masked, no_lora) and not torch.allclose(no_lora, bare)  # the LoRAs do; the masks alone do
    assert torch.equal(forward(), bare)  # every hook and swap ejected
