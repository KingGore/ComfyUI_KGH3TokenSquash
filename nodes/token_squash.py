"""KG H3 Token Squash — H.264 codec token pruning for MiniMax H3 reference media.

This is an independent ComfyUI adaptation of the **codec pruning** part of
CodecOPSD (Kiteretsu77/CodecOPSD, arXiv 2611.31184):

    each reference is re-encoded with x264; a patched H.264 decoder reports the
    motion vectors, luma residuals and skipped macroblocks; every condition
    token the codec spends neither motion nor residual on is dropped.

It reads pixels only (no model, no GPU, no training) and **does not use the
CodecOPSD LoRA**, so it works with community distilled / accelerated H3
weights. Kept reference tokens keep their original RoPE positions inside the
DiT.

Two nodes, no wire between them:

  KG H3 Token Squash (positive side)  conditioning -> conditioning
      Computes a keep mask per reference and writes it into the conditioning.

  KG H3 Token Squash (Model)          model -> model
      Installs a MiniMax H3 DiT wrapper that skips the dropped reference rows.
      Inert when the conditioning carries no mask, so it is safe to leave in
      the model chain.

The positive-side node expects reference metadata (`kg_ref_source`: file name,
final encode size / frame count, mtime/size) on every reference block. In KG's
workflow this is supplied by **H3 Ref to Vid** from `comfyUI_KGNodes`; the
official `MiniMaxH3ReferenceToVideo` does not provide it.

Based on codec pruning by Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha,
Matheus Gadelha and Zezhou Cheng (CodecOPSD). This plugin is not affiliated
with them. See NOTICE and kg_codecopsd/LICENSE_CodecOPSD.txt.
"""

import importlib.util
import logging
import os
from collections import OrderedDict

import torch

import comfy.ldm.minimax.model as mm
import comfy.patcher_extension
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import _resize

from ..kg_codecopsd.codec_pruning import codec as gazer
from .media import load_image, load_video

logger = logging.getLogger(__name__)

# Keys shared with KG's H3 Ref to Vid / KG Token Compress and H3StageCheckpoint,
# so conditioning saved by one implementation keeps working with the other.
SOURCE = "kg_ref_source"
MARKER = "kg_token_compress"

WRAPPER_KEY = "kg_h3_token_squash"

DROP_AREA_LOW, DROP_AREA_HIGH, DROP_AREA_MIN = 480 * 832, 768 * 1344, 320 * 576
VIDEO_DROP_LOW, VIDEO_DROP_HIGH = 0.66, 0.70

PRUNING_MODES = ["priority", "threshold", "default"]

GRID = gazer.MINIMAX_H3

_MASK_CACHE = OrderedDict()
_MASK_CACHE_MAX = 8


def reader_problem():
    """None when codec pruning can run, else a human-readable reason."""
    if importlib.util.find_spec("codecopsd_codec") is None:
        return ("the H.264 reader (package codecopsd-codec) is not installed; "
                "run `python -m pip install -r requirements.txt` in this plugin folder")
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        return ("imageio-ffmpeg is not installed; it ships the x264 encoder used "
                "for pruning (run `python -m pip install -r requirements.txt`)")
    return None


def _video_drop_default(height, width):
    """CodecOPSD's default share: 66% at 480x832, 70% at 768x1344, clamped."""
    t = (min(max(height * width, DROP_AREA_MIN), DROP_AREA_HIGH) - DROP_AREA_LOW) / (
        DROP_AREA_HIGH - DROP_AREA_LOW)
    return VIDEO_DROP_LOW * (1 - t) + VIDEO_DROP_HIGH * t


def _cache_key(src, pruning, drop_rate):
    return (src.get("name"), src.get("mtime_ns"), src.get("size"), src.get("type"),
            src.get("width"), src.get("height"), src.get("frames"),
            src.get("out_width"), src.get("out_height"), pruning, int(drop_rate))


def _reference_pixels(src):
    """Re-decode the reference at the same size/frame count the VAE saw."""
    name = src["name"]
    if src.get("type") == "image":
        img = load_image(name)[:1]
        x = _resize(img, int(src["width"]), int(src["height"]), "disabled")
    else:
        frames, _audio = load_video(name)
        frames = frames[:int(src["frames"])]
        x = _resize(frames, int(src["width"]), int(src["height"]), "disabled")
    # Same quantization as CodecOPSD's to_uint8: clamp(0,1) * 255, round.
    x = x[..., :3].float().clamp(0, 1).mul(255.0).round().to(torch.uint8)
    return x.permute(0, 3, 1, 2).cpu().contiguous()


def _keep_mask(src, pruning, drop_rate):
    """Token keep mask for one reference: bool [T', H/32, W/32] (T'=1 for a picture)."""
    problem = reader_problem()
    if problem:
        raise RuntimeError(f"KG H3 Token Squash: {problem}")

    key = _cache_key(src, pruning, drop_rate)
    cached = _MASK_CACHE.get(key)
    if cached is not None:
        _MASK_CACHE.move_to_end(key)
        return cached

    pixels = _reference_pixels(src)
    kind = "image" if src.get("type") == "image" else "video"
    drop, overrides = None, None
    if kind == "video":
        if pruning == "priority":
            drop = float(drop_rate) / 100.0
            overrides = {"video": {"select": "exact"}}
        elif pruning == "default":
            out_h = int(src.get("out_height") or 768)
            out_w = int(src.get("out_width") or 1344)
            drop = _video_drop_default(out_h, out_w)
        # threshold: no fixed share, the codec decides

    masks = gazer.prune(pixels, kind=kind, grid=GRID, drop=drop, overrides=overrides)
    keep = masks.keep.reshape(-1).clone()
    _MASK_CACHE[key] = keep
    if len(_MASK_CACHE) > _MASK_CACHE_MAX:
        _MASK_CACHE.popitem(last=False)

    kept, total = int(keep.sum()), int(keep.numel())
    logger.info("[TokenSquash] %s %r: %d/%d tokens kept (%.1f%% dropped, %s)",
                kind, src.get("name"), kept, total,
                100.0 * (1.0 - kept / max(total, 1)),
                "threshold" if kind == "image" or pruning == "threshold" else
                ("priority %.0f%%" % drop_rate if pruning == "priority" else "default"))
    return keep


def _expected_rows(ref):
    """Reference rows this block occupies in the packed layout."""
    rows = (int(ref["latent_h"]) // 2) * (int(ref["latent_w"]) // 2)
    if ref.get("kind") in ("video", "video_audio"):
        rows *= int(ref["latent_t"])
    return rows


# ---------------------------------------------------------------------------------------------
# DiT side: keep only the kept reference rows, at their original positions.
#
# Adapted from CodecOPSD's ComfyUI integration (comfyui/patch.py: DropWrapper and
# pruned_layout), Copyright (c) 2026 The CodecOPSD Authors, research license;
# see ../kg_codecopsd/LICENSE_CodecOPSD.txt. Marker name and layout handling are
# compatible with KG's conditioning. The layout cache lives on the wrapper, never
# in the conditioning, so checkpoints that serialize conditioning stay clean.


class _Layout:
    """A PackedLayout with some rows left out (attributes `_forward` reads)."""


def _pruned_layout(text_len, latent_t, lat_h, lat_w, audio_t, keyframes, refs, ref_keeps):
    """Packed layout of the kept rows; positions are those of the full layout."""
    full = mm.PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t,
                           keyframes=keyframes, refs=refs)
    keep = torch.ones(full.seq_len, dtype=torch.bool)
    segments, ref_i = [], 0
    for a, b, kind in full.segments:
        if kind == "ref_img":
            k = ref_keeps[ref_i]
            ref_i += 1
            if k is not None:
                if k.numel() != b - a:
                    raise ValueError(
                        f"KG H3 Token Squash: keep mask of {k.numel()} rows for a "
                        f"reference of {b - a} rows")
                keep[a:b] = k.to(torch.bool)
        segments.append((kind, int(keep[a:b].sum())))

    lay = _Layout()
    lay.seq_len = int(keep.sum())
    lay.position_ids = full.position_ids[keep]
    img_keep = keep[full.img_pos]
    aud_keep = keep[full.audio_pos]
    new_index = torch.cumsum(keep.long(), 0) - 1
    lay.img_pos = new_index[full.img_pos[img_keep]]
    lay.img_update = full.img_update[img_keep]
    lay.audio_pos = new_index[full.audio_pos[aud_keep]]
    lay.audio_update = full.audio_update[aud_keep]
    lay.signature = (text_len, latent_t, lat_h, lat_w, audio_t)

    off, seg_abs = 0, []
    for kind, n in segments:
        seg_abs.append((off, off + n, kind))
        off += n
    lay.segments = seg_abs
    lay.full_seq_len = full.seq_len
    # condition video rows: keyframes first, then references
    lay.cond_keep = img_keep[~full.img_update]
    return lay


def _squash_info(payload):
    """Keep masks of the picture / video references (audio blocks skipped)."""
    refs = payload.get("refs") or []
    infos = [r.get(MARKER) for r in refs
             if r.get("kind") in ("image", "video", "video_audio")]
    if not infos or all(i is None for i in infos):
        return None
    return [None if i is None else i.get("keep") for i in infos]


_MISSING = object()


class TokenSquashWrapper:
    """DIFFUSION_MODEL wrapper: swap in the packed layout of the kept rows."""

    def __init__(self):
        self._cache = OrderedDict()  # key -> (strong refs to masks, layout)
        self._cache_max = 8

    def __call__(self, executor, x, timestep, context, transformer_options,
                 minimax_payload=None, **kwargs):
        payload = minimax_payload or {}
        ref_keeps = _squash_info(payload)
        if ref_keeps is None:
            return executor(x, timestep, context, transformer_options,
                            minimax_payload=minimax_payload, **kwargs)

        model = executor.class_obj
        video_x, audio_x = x[0], x[1]
        lat_t = video_x.shape[2]
        lat_h = (video_x.shape[3] + 1) // 2 * 2
        lat_w = (video_x.shape[4] + 1) // 2 * 2

        kfs = tuple(
            (kf.get("resolved_frame_index"),
             None if kf.get("latent") is None else tuple(kf["latent"].shape),
             None if kf.get("audio_latent") is None else tuple(kf["audio_latent"].shape))
            for kf in payload.get("keyframes") or ())
        # Mask tensor ids + shapes; the cache also holds the masks so ids are not reused.
        key = (tuple(id(k) for k in ref_keeps), context.shape[1], lat_t, lat_h, lat_w,
               audio_x.shape[-1], kfs)
        entry = self._cache.get(key)
        if entry is not None:
            self._cache.move_to_end(key)
            lay = entry[1]
        else:
            lay = _pruned_layout(context.shape[1], lat_t, lat_h, lat_w, audio_x.shape[-1],
                                 payload.get("keyframes"), payload.get("refs"), ref_keeps)
            self._cache[key] = (ref_keeps, lay)
            if len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
            logger.info("[TokenSquash] packed sequence %d -> %d tokens "
                        "(%d reference tokens kept)", lay.full_seq_len, lay.seq_len,
                        sum(k.numel() for k in ref_keeps if k is not None))

        new_payload = dict(payload)
        new_payload["layout"] = lay
        cond_keep = lay.cond_keep.to(video_x.device)
        original = type(model)._cond_video_rows

        def cond_rows(p, device):
            rows = original(model, p, device)
            return None if rows is None else rows[cond_keep]

        # Async prefetch of block weights can race with custom block/layout logic
        # on tight VRAM; disable it only for pruned calls and restore afterwards.
        previous_prefetch = transformer_options.get("prefetch_dynamic_vbars", _MISSING)
        previous_instance = model.__dict__.get("_cond_video_rows", _MISSING)
        transformer_options["prefetch_dynamic_vbars"] = False
        model._cond_video_rows = cond_rows
        try:
            return executor(x, timestep, context, transformer_options,
                            minimax_payload=new_payload, **kwargs)
        finally:
            if previous_instance is _MISSING:
                del model.__dict__["_cond_video_rows"]
            else:
                model._cond_video_rows = previous_instance
            if previous_prefetch is _MISSING:
                transformer_options.pop("prefetch_dynamic_vbars", None)
            else:
                transformer_options["prefetch_dynamic_vbars"] = previous_prefetch


class KGH3TokenSquash(io.ComfyNode):
    """Positive side: compute codec masks and write them into the conditioning."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KGH3TokenSquash",
            display_name="KG H3 Token Squash",
            category="token squash/minimax",
            description=(
                "H.264 codec token pruning for MiniMax H3 reference pictures/videos "
                "(conditioning side). Reference tokens the codec finds redundant are "
                "marked as dropped; kept tokens keep their original positions. "
                "Training-free: no CodecOPSD LoRA is used.\n\n"
                "Wire positive from an H3 reference node that attaches kg_ref_source "
                "(KG's H3 Ref to Vid). Add KG H3 Token Squash (Model) on the model "
                "chain to apply the masks; the two nodes need no wire between them."),
            inputs=[
                io.Conditioning.Input("positive",
                    tooltip="Positive conditioning from KG's H3 Ref to Vid (it records each "
                            "reference's file, final encode size and frame count). The official "
                            "MiniMax H3 Reference to Video does not carry that metadata."),
                io.Boolean.Input("compress_images", default=False,
                    tooltip="Compress reference picture tokens. Off by default: pictures cost "
                            "little time, and their tokens matter more for identity."),
                io.Boolean.Input("compress_videos", default=True,
                    tooltip="Compress reference video tokens. This is where the speedup comes from."),
                io.Combo.Input("pruning", options=PRUNING_MODES, default="priority",
                    tooltip="priority (recommended): drop exactly drop_rate% of each video's "
                            "tokens, the least informative first.\n"
                            "threshold: let the codec decide (no fixed share; safest).\n"
                            "default: 66% (480p) to 70% (768p), or more when the codec "
                            "threshold already drops more (most aggressive)."),
                io.Int.Input("drop_rate", default=70, min=5, max=95, step=1,
                    tooltip="Percent of each reference video dropped in priority mode. "
                            "70% is the CodecOPSD default and the stable range is 66-75%."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive")],
        )

    @classmethod
    def execute(cls, positive, compress_images=False, compress_videos=True,
                pruning="priority", drop_rate=70) -> io.NodeOutput:
        if pruning not in PRUNING_MODES:
            pruning = "priority"
        if not (compress_images or compress_videos):
            return io.NodeOutput(positive)

        applied = 0
        candidates = 0
        missing = 0
        out_cond = []
        for t in positive:
            meta = t[1]
            refs = meta.get("minimax_refs")
            if not refs:
                out_cond.append(t)
                continue
            new_refs = []
            for ref in refs:
                kind = ref.get("kind")
                if kind not in ("image", "video", "video_audio"):
                    new_refs.append(ref)
                    continue
                want = compress_images if kind == "image" else compress_videos
                if not want:
                    new_refs.append(ref)
                    continue
                candidates += 1
                src = ref.get(SOURCE)
                if not src:
                    missing += 1
                    logger.warning(
                        "[TokenSquash] reference %s has no kg_ref_source metadata; it must come "
                        "from KG's H3 Ref to Vid to be compressible. Kept unpruned.", kind)
                    new_refs.append(ref)
                    continue
                keep = _keep_mask(src, pruning, drop_rate)
                expected = _expected_rows(ref)
                if keep.numel() != expected:
                    raise ValueError(
                        f"KG H3 Token Squash: mask has {keep.numel()} tokens but the {kind} "
                        f"reference occupies {expected} rows. The reference was encoded at a "
                        f"different size than kg_ref_source records "
                        f"({src.get('width')}x{src.get('height')}, {src.get('frames')} frames).")
                nr = dict(ref)
                nr[MARKER] = {"keep": keep}
                new_refs.append(nr)
                applied += 1
            nm = meta.copy()
            nm["minimax_refs"] = new_refs
            out_cond.append([t[0], nm])

        if applied == 0:
            if candidates and missing == candidates:
                raise ValueError(
                    "KG H3 Token Squash: no reference block carries kg_ref_source. Wire positive "
                    "from KG's H3 Ref to Vid (comfyUI_KGNodes); the official MiniMax H3 Reference "
                    "to Video conditioning has no reference file metadata, so this node cannot "
                    "rebuild the codec mask.")
            logger.info("[TokenSquash] nothing to compress (no matching reference blocks).")
            return io.NodeOutput(positive)

        logger.info("[TokenSquash] masks attached to %d reference(s), pruning=%s, drop_rate=%d%%; "
                    "connect KG H3 Token Squash (Model) on the model chain to apply.",
                    applied, pruning, int(drop_rate))
        return io.NodeOutput(out_cond)


class KGH3TokenSquashModel(io.ComfyNode):
    """Model side: install the token-drop wrapper (no settings, transparent)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KGH3TokenSquashModel",
            display_name="KG H3 Token Squash (Model)",
            category="token squash/minimax",
            description=(
                "Model-side half of KG H3 Token Squash. Installs a MiniMax H3 DiT wrapper "
                "that skips the reference rows marked as dropped by the conditioning. No "
                "settings: place it anywhere in the model chain. It is inert when the "
                "conditioning carries no mask, so it is safe to leave connected.\n\n"
                "For dual-model / multi-guider graphs, add one per model: the masks are "
                "computed once on the conditioning side and apply to all of them."),
            inputs=[
                io.Model.Input("model",
                    tooltip="MiniMax H3 model. Output MODEL goes on to your guider / sampler."),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model) -> io.NodeOutput:
        dm = model.model.diffusion_model
        if type(dm).__name__ != "MiniMaxH3Model":
            raise ValueError(
                "KG H3 Token Squash (Model) only works on MiniMax H3 models "
                f"(comfy.ldm.minimax MiniMaxH3Model); got {type(dm).__name__}.")

        existing = model.wrappers.get(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                                      {}).get(WRAPPER_KEY) or []
        if any(isinstance(w, TokenSquashWrapper) for w in existing):
            return io.NodeOutput(model)

        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                               WRAPPER_KEY, TokenSquashWrapper())
        logger.info("[TokenSquash] model hook installed (inert without masks).")
        return io.NodeOutput(m)


NODE_CLASS_MAPPINGS = {
    "KGH3TokenSquash": KGH3TokenSquash,
    "KGH3TokenSquashModel": KGH3TokenSquashModel,
}
