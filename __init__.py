"""ComfyUI_KGH3TokenSquash — H.264 codec token pruning for MiniMax H3 references.

Two nodes:
  - KG H3 Token Squash:          conditioning side, computes the keep masks.
  - KG H3 Token Squash (Model):  model side, makes the DiT skip the dropped rows.

Codec pruning is adapted from CodecOPSD by Boyang Wang et al.; see NOTICE and
kg_codecopsd/LICENSE_CodecOPSD.txt.
"""

import logging

from comfy_api.latest import ComfyExtension

from .nodes.token_squash import KGH3TokenSquash, KGH3TokenSquashModel, reader_problem

logger = logging.getLogger(__name__)

_problem = reader_problem()
if _problem is not None:
    logger.warning("[TokenSquash] codec pruning is not ready: %s", _problem)


class KGH3TokenSquashExtension(ComfyExtension):
    async def get_node_list(self):
        return [KGH3TokenSquash, KGH3TokenSquashModel]


async def comfy_entrypoint() -> KGH3TokenSquashExtension:
    return KGH3TokenSquashExtension()


__all__ = ["comfy_entrypoint"]
