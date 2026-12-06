"""Reference media loading for KG H3 Token Squash.

Re-decodes a reference picture / video exactly the way KG's H3 Ref to Vid did
before its VAE encode, so the codec mask is computed on the same pixels the
model was conditioned on.

Media are addressed by the file name recorded in the conditioning
(`kg_ref_source`), and always come from ComfyUI's input directory.
"""

import logging

import numpy as np
import torch
from PIL import Image, ImageOps, ImageSequence

import comfy.model_management
import folder_paths
import node_helpers
from comfy_api.latest import InputImpl

logger = logging.getLogger(__name__)

TARGET_FPS = 24  # H3 assumes 24 fps reference videos


def _resample_fps(frames, src_fps, dst_fps=TARGET_FPS):
    """Resample [N, H, W, C] to `dst_fps` with nearest frame slots."""
    n = frames.shape[0]
    if n <= 1 or not src_fps or abs(src_fps - dst_fps) < 1e-3:
        return frames
    duration = n / src_fps
    dst_n = max(1, int(round(duration * dst_fps)))
    idx = torch.linspace(0, n - 1, dst_n).round().long().clamp(0, n - 1).to(frames.device)
    logger.info("[TokenSquash] reference video %.3f fps -> %d fps, %d -> %d frames",
                src_fps, dst_fps, n, dst_n)
    return frames[idx]


def load_image(name):
    """Load a picture as an IMAGE tensor [N, H, W, C] (same path as LoadImage)."""
    path = folder_paths.get_annotated_filepath(name)
    dtype = comfy.model_management.intermediate_dtype()
    device = comfy.model_management.intermediate_device()

    try:
        components = InputImpl.VideoFromFile(path).get_components()
        if components.images.shape[0] > 0:
            return components.images.to(device=device, dtype=dtype)
    except Exception as e:
        logger.warning("[TokenSquash] pyav could not decode picture %s, falling back to pillow: %s",
                       name, e)

    img = node_helpers.pillow(Image.open, path)
    frames = []
    w = h = None
    for i in ImageSequence.Iterator(img):
        i = node_helpers.pillow(ImageOps.exif_transpose, i)
        rgb = i.convert("RGB")
        if w is None:
            w, h = rgb.size
        elif rgb.size != (w, h):
            continue
        arr = np.array(rgb).astype(np.float32) / 255.0
        frames.append(torch.from_numpy(arr)[None,])
    return torch.cat(frames, dim=0).to(device=device, dtype=dtype)


def load_video(name):
    """Load a video as (frames [N, H, W, C] at 24 fps, embedded AUDIO dict or None)."""
    path = folder_paths.get_annotated_filepath(name)
    comp = InputImpl.VideoFromFile(path).get_components()

    frames = comp.images
    if frames.shape[0] == 0:
        raise ValueError(f"[TokenSquash] reference video {name!r} has no decodable video frames")

    frames = frames.to(device=comfy.model_management.intermediate_device(),
                       dtype=comfy.model_management.intermediate_dtype())
    src_fps = float(comp.frame_rate) if comp.frame_rate else TARGET_FPS
    frames = _resample_fps(frames, src_fps)
    audio = comp.audio if getattr(comp, "audio", None) is not None else None
    return frames, audio
