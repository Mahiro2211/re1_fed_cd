"""SAM (Segment Anything) teachers via the torchange-bundled predictor.

The encoder resizes any input to 1024x1024 internally, so features are
always [1, C, 64, 64] (stride 4 w.r.t. 256px patches). Checkpoints:
sam_vit_h_4b8939.pth / sam_vit_l_0b3195.pth / sam_vit_b_01ec64.pth in the
repo root (see teachers/README.md for the download source).
"""

import torch

from teachers import REPO_ROOT, TeacherSpec, register

# torchange is imported lazily inside _build_encoder so that environments
# without it can still import the registry (e.g. for --help).
SAM_REGISTRY = {
    "sam_vit_h": ("vit_h", "sam_vit_h_4b8939.pth", 256),
    "sam_vit_l": ("vit_l", "sam_vit_l_0b3195.pth", 256),
    "sam_vit_b": ("vit_b", "sam_vit_b_01ec64.pth", 256),
}


def _import_torchange_sam():
    """Import torchange's SAM without requiring a working ``datasets`` package.

    Same clash as analysis/anychange_zeroshot_eval.py::_import_anychange:
    torchange's package __init__ eagerly imports its HF data builder, which
    hard-imports ``datasets``; an old ``datasets`` vs huggingface_hub>=1.0
    breaks every bare ``import torchange.*``. Slipping in a stub module lets
    the real import succeed; genuine ``datasets`` users still fail loudly.
    """
    import sys
    import types

    try:
        import datasets  # noqa: F401
    except Exception:
        # a failed import is removed from sys.modules; a halted one (None) stays
        existing = sys.modules.get("datasets")
        if existing is None or "datasets" not in sys.modules:
            stub = types.ModuleType("datasets")

            def _missing(*_a, **_k):
                raise RuntimeError(
                    "torchange's HF data builder needs a working 'datasets' "
                    "install (pip install -U datasets huggingface_hub)"
                )

            stub.load_dataset = _missing
            stub.concatenate_datasets = _missing
            sys.modules["datasets"] = stub

    from torchange.models.segment_any_change.segment_anything import (
        sam_model_registry,
    )
    from torchange.models.segment_any_change.segment_anything.predictor import (
        SamPredictor,
    )

    return sam_model_registry, SamPredictor


def _build_encoder(model_type: str, checkpoint):
    def build(device):
        sam_model_registry, SamPredictor = _import_torchange_sam()

        sam = sam_model_registry[model_type](checkpoint=str(checkpoint)).to(device)
        predictor = SamPredictor(sam)

        class SamEncoder:
            """encode(img_uint8_rgb) -> [1, C, 64, 64]; .last_input_size mirrors
            the SAM predictor grid, saved into priors as informational metadata."""

            last_input_size = None

            def __call__(self, img):
                with torch.no_grad():
                    predictor.set_image(img)
                    self.last_input_size = predictor.input_size
                    return predictor.get_image_embedding()

        return SamEncoder()

    return build


for _name, (_mt, _ckpt, _dim) in SAM_REGISTRY.items():
    register(
        TeacherSpec(
            name=_name,
            feature_dim=_dim,
            checkpoint=REPO_ROOT / _ckpt,
            build_encoder=_build_encoder(_mt, REPO_ROOT / _ckpt),
            description=f"Segment Anything {_mt} image encoder (frozen)",
        )
    )
