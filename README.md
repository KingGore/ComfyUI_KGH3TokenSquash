# ComfyUI_KGH3TokenSquash

**H.264 codec token pruning for MiniMax H3 reference pictures and videos.**

Reference media can dominate a MiniMax H3 sequence. This plugin re-encodes each reference with H.264 and drops the reference tokens the codec finds redundant — static backgrounds, flat regions and repeated content — before the DiT sees them. The kept tokens keep their original rotary positions, so no reordering happens.

The method is **training-free** and uses **no LoRA**. It is an independent ComfyUI port of the codec-pruning part of [CodecOPSD](https://github.com/Kiteretsu77/CodecOPSD); the original project's CodecOPSD LoRA is *not* used here, which is why it works with community distilled / accelerated H3 weights.

## Measured result

On the author's workflow — MiniMax H3 R2V, reference video, **70% of reference tokens dropped**, RTX 5090:

| | Per-step time |
|---|---|
| No pruning | **53 s/it** |
| Token Squash, 70% drop | **28 s/it** |

That is roughly **1.9x faster per denoising step**, and in the author's comparison the visual difference was **essentially not visible** at 70%. Results depend on the references, resolution, step count and model.

## Nodes

| Node | Input → Output | Role |
|---|---|---|
| **KG H3 Token Squash** | `positive` → `positive` | Computes the keep mask for every reference and writes it into the conditioning. All settings live here. |
| **KG H3 Token Squash (Model)** | `model` → `model` | Installs a MiniMax H3 DiT wrapper that skips the dropped rows. No settings; inert when no mask is present. |

The two nodes **do not need to be wired to each other**. The mask travels inside the conditioning; the model-side wrapper reads it when the DiT runs.

## Requirements

- ComfyUI with `comfy_api.latest` (tested on ComfyUI 0.47).
- MiniMax H3 (R2V) model.
- **Reference metadata:** the `positive` conditioning must come from **KG's H3 Ref to Vid** (`comfyUI_KGNodes`), which records `kg_ref_source` (file name, final encode size, frame count, mtime/size) on every reference block. The official `MiniMaxH3ReferenceToVideo` does not provide this, and the node will stop with a clear error.
- The `codecopsd-codec` H.264 reader wheel, installed by `requirements.txt`.
- Linux x86_64 / aarch64, or Windows x86_64. Python 3.10+.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/KingGore/ComfyUI_KGH3TokenSquash.git
cd ComfyUI_KGH3TokenSquash
python -m pip install -r requirements.txt   # use ComfyUI's Python
```

Restart ComfyUI. Both nodes are under **token squash** in the node menu.

Windows portable: use `..\..\..\python_embeded\python.exe -m pip install -r requirements.txt`.

## Quick start

```
Stage 1 (reference conditioning)
H3 Ref to Vid ─positive─► KG H3 Token Squash ─positive─► guider / sampler

Model chain
model / LoRA ───model──► KG H3 Token Squash (Model) ─model──► the same guider / sampler
```

1. Put **KG H3 Token Squash** between **H3 Ref to Vid** and your guider (or Multi Guide).
2. Put **KG H3 Token Squash (Model)** anywhere in the model chain before the guider.
3. Leave the defaults: `compress_videos` on, `compress_images` off, `pruning = priority`, `drop_rate = 70`.
4. Run. Nothing else to tune.

**Two-stage workflows:** keep-masks live in `positive`, so `H3StageCheckpoint` saves and loads them with the `.bin`. In stage 2 you only need the model-side node: do **not** add another KG H3 Token Squash unless you changed the references or want different pruning settings.

## Options (on KG H3 Token Squash)

| Option | Default | Meaning |
|---|---|---|
| `compress_images` | off | Compress reference picture tokens. Pictures are cheap, and their tokens matter more for identity. |
| `compress_videos` | on | Compress reference video tokens. This is where the speedup comes from. |
| `pruning` | `priority` | `priority`: drop exactly `drop_rate%` of each video, least informative first. `threshold`: let the codec decide (safest). `default`: 66% (480p) to 70% (768p), or more when the codec threshold already drops more (most aggressive). |
| `drop_rate` | 70 | Drop percentage for videos in `priority` mode. 66–75% is the stable range. |

## How it works

1. Each reference is re-encoded with x264. The patched H.264 decoder returns motion vectors, luma residuals and skipped macroblocks.
2. Tokens with neither motion nor residual — content x264 predicts for free — are marked as dropped.
3. The mask is written into the conditioning (`minimax_refs`). No pixels are stored.
4. The model-side wrapper builds a packed layout containing only the kept reference rows, at their original RoPE positions. Target video/audio, keyframes and text are untouched.
5. With no mask in the conditioning, the wrapper passes everything through unchanged.

Codec pruning runs on the CPU while decoding the reference; masks are cached per file + settings, so repeated prompts do not recompute them.

## Notes

- **DiT only.** The text encoder (VLM) is encoded before this node exists in the graph and still sees every reference token. The speedup is on the DiT, not on the text encoder.
- **No LoRA.** Quality at 70% was near-identical in the author's test, but it is content-dependent. If a shot degrades, use `threshold` (let the codec decide) or lower `drop_rate`; `default` is the most aggressive.
- **Reference metadata required.** The positive side re-decodes each reference from ComfyUI's `input/` folder at the exact size/frame count recorded during the reference encode. Moving or deleting those files breaks re-runs of this node (unless the mask is already in a loaded checkpoint).
- **Model node is safe to leave connected.** Without a mask it does nothing; the only overhead is a tiny per-step check.
- **Use one model hook.** If another token-pruning plugin is installed too, connect only one model-side node to a given model.
- **Multi Guide / Audio Latent Lock** work in any order: keyframes are appended to the conditioning, and masks survive those edits.
- **First run cost:** references are decoded again and x264 runs (seconds for a 15 s 768p clip). This is cached; it is much smaller than the sampling savings.
- **No core changes.** The plugin does not edit weights or ComfyUI files; the model side only adds a wrapper to a cloned MODEL.

## Tests

```bash
COMFYUI_DIR=/path/to/ComfyUI python tests/test_token_squash.py
```

Pure CPU, no GPU and no running server required. Covers mask/layout row counts, preserved rotary positions, conditional-row narrowing, checkpoint round-trip and the inert pass-through path.

## Credits

The idea, method and reference implementation are from **CodecOPSD**:

- **Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha, Zezhou Cheng**
- Paper: [On-Policy Codec Distillation for Efficient All-in-One Video Generation](https://arxiv.org/abs/2611.31184)
- Repository: [Kiteretsu77/CodecOPSD](https://github.com/Kiteretsu77/CodecOPSD)

This plugin is an independent ComfyUI adaptation of their codec-pruning component. It is not affiliated with or endorsed by the CodecOPSD authors. The vendored pruning code is in `kg_codecopsd/`, and the prebuilt `codecopsd-codec` H.264 reader comes from their release.

Thanks also to FFmpeg/x264 for the codec, and to ComfyUI for the model/layout APIs this plugin builds on.

## License

- Plugin code: © 2026 **KingGore**.
- Codec pruning (`kg_codecopsd/`) is adapted from CodecOPSD and follows its research license — see [kg_codecopsd/LICENSE_CodecOPSD.txt](kg_codecopsd/LICENSE_CodecOPSD.txt). Research use is free; commercial use requires contacting the CodecOPSD authors.
- The bundled `codecopsd-codec` wheel keeps its own license.

## Citation

If you use codec pruning, please cite the original work:

```bibtex
@article{wang2026codecopsd,
  title   = {On-Policy Codec Distillation for Efficient All-in-One Video Generation},
  author  = {Wang, Boyang and Blackburn-Matzen, Kevin and Saha, Oindrila and Gadelha, Matheus and Cheng, Zezhou},
  journal = {arXiv preprint arXiv:2611.31184},
  year    = {2026}
}
```
