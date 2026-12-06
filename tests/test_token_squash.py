"""Fast CPU tests for KG H3 Token Squash (no ComfyUI server needed).

Run from anywhere with:

    COMFYUI_DIR=/path/to/ComfyUI python tests/test_token_squash.py
"""

import os
import sys

comfy_root = os.environ.get("COMFYUI_DIR", "/root/autodl-tmp/ComfyUI")
plugin_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plugin_parent = os.path.dirname(plugin_root)
for p in (comfy_root, os.path.join(comfy_root, "custom_nodes"), plugin_parent):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch

# These tests are CPU-only; keep ComfyUI's model_management from querying a busy GPU.
try:
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
except Exception:
    pass

import comfy.patcher_extension
import node_helpers
from comfy.ldm.minimax.model import PackedLayout
from ComfyUI_KGH3TokenSquash.nodes import token_squash as ts

_FAILS = []


def check(name, cond, detail=""):
    print(("  OK   " if cond else "  FAIL ") + name + ("  " + detail if detail else ""))
    if not cond:
        _FAILS.append(name)


def test_mask_rows_match_layout():
    print("[1] mask rows vs packed layout rows")
    video = torch.randint(0, 256, (22, 3, 224, 320), dtype=torch.uint8)
    image = torch.randint(0, 256, (3, 224, 320), dtype=torch.uint8)
    vkeep = ts.gazer.prune(video, kind="video", grid=ts.GRID, drop=0.7).keep
    ikeep = ts.gazer.prune(image, kind="image", grid=ts.GRID).keep
    check("video mask shape", tuple(vkeep.shape) == (7, 7, 10), str(tuple(vkeep.shape)))
    check("image mask shape", tuple(ikeep.shape) == (1, 7, 10), str(tuple(ikeep.shape)))
    vref = {"kind": "video_audio", "latent_t": 7, "latent_h": 14, "latent_w": 20}
    iref = {"kind": "image", "latent_h": 14, "latent_w": 20}
    check("video rows == mask numel", ts._expected_rows(vref) == vkeep.numel())
    check("image rows == mask numel", ts._expected_rows(iref) == ikeep.numel())


def test_pruned_layout_preserves_positions():
    print("[2] pruned layout keeps original rotary positions")
    lat_t, lat_h, lat_w, audio_t, text_len = 7, 14, 20, 20, 50
    kf = {"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 5, lat_h, lat_w),
          "audio_latent": torch.zeros(1, 32, 2, 8)}
    refs = [
        {"kind": "image", "latent_h": lat_h, "latent_w": lat_w,
         "latent": torch.zeros(1, 24, 1, lat_h, lat_w)},
        {"kind": "video_audio", "latent_t": lat_t, "latent_h": lat_h, "latent_w": lat_w,
         "ref_audio_t": 8, "latent": torch.zeros(1, 24, lat_t, lat_h, lat_w),
         "audio_latent": torch.zeros(1, 32, 2, 8)},
        {"kind": "audio", "ref_audio_t": 6, "audio_latent": torch.zeros(1, 32, 2, 6)},
    ]
    keep_img = torch.rand(lat_h // 2, lat_w // 2) > 0.5
    keep_vid = torch.rand(lat_t, lat_h // 2, lat_w // 2) > 0.7
    ref_keeps = [keep_img.reshape(-1), keep_vid.reshape(-1), None]
    full = PackedLayout(text_len, lat_t, lat_h, lat_w, audio_t, keyframes=[kf], refs=refs)
    lay = ts._pruned_layout(text_len, lat_t, lat_h, lat_w, audio_t, [kf], refs, ref_keeps)
    full_refs = [full.position_ids[a:b] for a, b, k in full.segments if k == "ref_img"]
    kept_refs = [lay.position_ids[a:b] for a, b, k in lay.segments if k == "ref_img"]
    check("image positions", torch.equal(full_refs[0][keep_img.reshape(-1)], kept_refs[0]))
    check("video positions", torch.equal(full_refs[1][keep_vid.reshape(-1)], kept_refs[1]))
    condensed = full.seq_len - int((~keep_img).sum()) - int((~keep_vid).sum())
    check("seq_len exact", lay.seq_len == condensed, f"{lay.seq_len} vs {condensed}")
    full_cond_rows = 5 * (lat_h // 2) * (lat_w // 2) + keep_img.numel() + keep_vid.numel()
    check("cond_keep covers full cond rows", lay.cond_keep.numel() == full_cond_rows)


def test_wrapper():
    print("[3] wrapper narrows condition rows and restores state")
    lat_t, lat_h, lat_w, audio_t = 7, 14, 20, 20
    image_keep = torch.rand(7 * 10) > 0.5
    video_keep = torch.rand(lat_t * 7 * 10) > 0.7
    refs = [
        {"kind": "image", "latent_h": lat_h, "latent_w": lat_w,
         "latent": torch.zeros(1, 24, 1, lat_h, lat_w),
         "kg_token_compress": {"keep": image_keep}},
        {"kind": "video_audio", "latent_t": lat_t, "latent_h": lat_h, "latent_w": lat_w,
         "ref_audio_t": 8, "latent": torch.zeros(1, 24, lat_t, lat_h, lat_w),
         "audio_latent": torch.zeros(1, 32, 2, 8),
         "kg_token_compress": {"keep": video_keep}},
    ]
    full_rows = image_keep.numel() + video_keep.numel()

    class MiniMaxH3Model:
        def _cond_video_rows(self, payload, device):
            return torch.arange(full_rows, dtype=torch.float32).unsqueeze(1).to(device)

    model = MiniMaxH3Model()
    seen = {}

    class Executor:
        class_obj = model

        def __call__(self, x, timestep, context, transformer_options, minimax_payload=None, **kw):
            lay = minimax_payload["layout"]
            rows = self.class_obj._cond_video_rows(minimax_payload, x[0].device)
            seen["rows"] = int(rows.shape[0])
            seen["seq"] = int(lay.seq_len)
            seen["prefetch"] = transformer_options.get("prefetch_dynamic_vbars", "absent")
            return "ok"

    wrapper = ts.TokenSquashWrapper()
    x = [torch.zeros(1, 24, lat_t, lat_h, lat_w), torch.zeros(1, 32, 2, audio_t)]
    payload = {"refs": refs, "keyframes": [], "layout": None}
    to = {}
    full_seq = PackedLayout(50, lat_t, lat_h, lat_w, audio_t, refs=refs).seq_len
    result = wrapper(Executor(), x, 0, torch.zeros(1, 50, 16), to, minimax_payload=payload)
    check("call forwarded", result == "ok")
    check("rows narrowed", seen.get("rows") == int(image_keep.sum()) + int(video_keep.sum()))
    check("seq_len narrowed", seen.get("seq") is not None and seen["seq"] < full_seq,
          f"{seen.get('seq')} vs full {full_seq}")
    check("prefetch disabled during call", seen.get("prefetch") is False)
    check("prefetch restored", "prefetch_dynamic_vbars" not in to)
    check("instance method restored", "_cond_video_rows" not in model.__dict__)
    check("layout cache on wrapper", len(wrapper._cache) == 1)
    check("conditioning not mutated with cache",
          all("_layouts" not in r.get("kg_token_compress", {}) for r in refs))

    class PassExecutor:
        class_obj = model

        def __call__(self, *a, **k):
            return "pass"

    check("no marker = passthrough",
          wrapper(PassExecutor(), x, 0, torch.zeros(1, 50, 16), {},
                  minimax_payload={"refs": []}) == "pass")
    source_only = [{"kind": "image", "latent_h": lat_h, "latent_w": lat_w,
                    "kg_ref_source": {"type": "image", "name": "a.jpg"}}]
    check("source without mask = passthrough",
          wrapper(PassExecutor(), x, 0, torch.zeros(1, 50, 16), {},
                  minimax_payload={"refs": source_only}) == "pass")


def test_downstream_conditioning_edits():
    print("[4] downstream conditioning edits keep the metadata")
    cond = [[torch.zeros(1, 4, 8), {
        "minimax_refs": [{"kind": "image", "latent_h": 16, "latent_w": 16}],
        "other": 1}]]
    cond[0][1]["minimax_refs"][0]["kg_ref_source"] = {"type": "image", "name": "a.jpg"}
    cond[0][1]["minimax_refs"][0]["kg_token_compress"] = {
        "keep": torch.ones(64, dtype=torch.bool)}
    cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": [{"resolved_frame_index": 0}]})
    cond = node_helpers.conditioning_set_values(cond, {"minimax_visual_cond_noise_aug": 0.999})
    ref = cond[0][1]["minimax_refs"][0]
    check("source survives", "kg_ref_source" in ref)
    check("mask survives", "kg_token_compress" in ref)
    check("keyframes present", "minimax_keyframes" in cond[0][1])


def test_positive_node():
    print("[5] positive node attaches masks (no model needed)")
    old_keep = ts._keep_mask

    def fake_keep(src, pruning, drop_rate):
        return torch.ones(70 if src.get("type") == "image" else 490, dtype=torch.bool)

    ts._keep_mask = fake_keep
    try:
        refs = [
            {"kind": "image", "latent_h": 14, "latent_w": 20,
             "latent": torch.zeros(1, 24, 1, 14, 20),
             "kg_ref_source": {"type": "image", "name": "a.jpg", "width": 320, "height": 224}},
            {"kind": "video_audio", "latent_t": 7, "latent_h": 14, "latent_w": 20,
             "ref_audio_t": 8, "latent": torch.zeros(1, 24, 7, 14, 20),
             "kg_ref_source": {"type": "video", "name": "b.mp4", "width": 320, "height": 224}},
            {"kind": "audio", "ref_audio_t": 6, "audio_latent": torch.zeros(1, 32, 2, 6)},
        ]
        cond = [[torch.zeros(1, 4, 8), {"minimax_refs": refs}]]
        out = ts.KGH3TokenSquash.execute(cond, compress_images=False,
                                         compress_videos=True, pruning="priority", drop_rate=70)
        r = out.result[0][0][1]["minimax_refs"]
        check("image untouched", "kg_token_compress" not in r[0])
        check("video mask attached",
              r[1].get("kg_token_compress", {}).get("keep", torch.tensor([])).numel() == 490)
        check("audio untouched", "kg_token_compress" not in r[2])
        check("input cond not mutated", "kg_token_compress" not in refs[1])

        out3 = ts.KGH3TokenSquash.execute(cond, compress_images=True,
                                          compress_videos=True, pruning="threshold")
        r3 = out3.result[0][0][1]["minimax_refs"]
        check("image mask attached when enabled", "kg_token_compress" in r3[0])

        out4 = ts.KGH3TokenSquash.execute(cond, compress_images=False, compress_videos=False)
        check("both off = pass through", out4.result[0] is cond)
    finally:
        ts._keep_mask = old_keep


def test_checkpoint_roundtrip():
    print("[6] torch.save/load keeps masks and no internal cache")
    import io
    img_keep = torch.rand(70) > 0.5
    vid_keep = torch.rand(490) > 0.3
    refs = [
        {"kind": "image", "latent_h": 14, "latent_w": 20, "latent": torch.zeros(1, 24, 1, 14, 20),
         "kg_ref_source": {"type": "image", "name": "a.jpg", "width": 320, "height": 224},
         "kg_token_compress": {"keep": img_keep}},
        {"kind": "video_audio", "latent_t": 7, "latent_h": 14, "latent_w": 20, "ref_audio_t": 8,
         "latent": torch.zeros(1, 24, 7, 14, 20), "audio_latent": torch.zeros(1, 32, 2, 8),
         "kg_ref_source": {"type": "video", "name": "b.mp4", "width": 320, "height": 224},
         "kg_token_compress": {"keep": vid_keep}},
    ]
    cond = [[torch.zeros(2, 4, 8), {"minimax_refs": refs}]]
    buf = io.BytesIO()
    torch.save({"conditioning": cond}, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=False)["conditioning"]
    r = loaded[0][1]["minimax_refs"]
    check("image mask survives", torch.equal(r[0]["kg_token_compress"]["keep"], img_keep))
    check("video mask survives", torch.equal(r[1]["kg_token_compress"]["keep"], vid_keep))
    check("source metadata survives", r[1]["kg_ref_source"]["name"] == "b.mp4")
    check("no internal cache in saved conditioning",
          all("_layouts" not in x.get("kg_token_compress", {}) for x in r))


class MiniMaxH3Model:
    pass


class _Inner:
    diffusion_model = MiniMaxH3Model()


class _FakeModel:
    def __init__(self):
        self.model = _Inner()
        self.cloned = False
        self.wrappers = {}

    def clone(self):
        c = _FakeModel()
        c.cloned = True
        c.wrappers = {t: {k: list(v) for k, v in d.items()}
                      for t, d in self.wrappers.items()}
        return c

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)


def test_model_node():
    print("[7] model node installs the wrapper, idempotently")
    m = _FakeModel()
    m2 = ts.KGH3TokenSquashModel.execute(m).result[0]
    check("model cloned", m2.cloned)
    key = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    wrappers = m2.wrappers.get(key, {}).get(ts.WRAPPER_KEY, [])
    check("wrapper installed", len(wrappers) == 1
          and isinstance(wrappers[0], ts.TokenSquashWrapper))
    check("input model untouched", not m.wrappers)
    out2 = ts.KGH3TokenSquashModel.execute(m2)
    check("second apply is a no-op", out2.result[0] is m2)

    class OtherModel:
        class _DM:
            pass

        model = type("_M", (), {"diffusion_model": _DM()})()

    try:
        ts.KGH3TokenSquashModel.execute(OtherModel())
        check("non-H3 raises", False)
    except ValueError:
        check("non-H3 raises", True)


def test_node_requires_source():
    print("[8] clear error without kg_ref_source")
    refs = [{"kind": "video", "latent_t": 7, "latent_h": 14, "latent_w": 20, "ref_audio_t": 0,
             "latent": torch.zeros(1, 24, 7, 14, 20)}]
    cond = [[torch.zeros(1, 4, 8), {"minimax_refs": refs}]]
    try:
        ts.KGH3TokenSquash.execute(cond, compress_videos=True)
        check("raises ValueError", False)
    except ValueError as e:
        check("raises ValueError", "kg_ref_source" in str(e))


def main():
    test_mask_rows_match_layout()
    test_pruned_layout_preserves_positions()
    test_wrapper()
    test_downstream_conditioning_edits()
    test_positive_node()
    test_checkpoint_roundtrip()
    test_model_node()
    test_node_requires_source()
    print()
    if _FAILS:
        print(f"FAILED: {len(_FAILS)} -> {_FAILS}")
        raise SystemExit(1)
    print("ALL OK")


if __name__ == "__main__":
    main()
