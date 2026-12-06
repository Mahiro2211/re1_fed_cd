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


def _build_encoder(model_type: str, checkpoint):
    def build(device):
        from torchange.models.segment_any_change.segment_anything import (
            sam_model_registry,
        )
        from torchange.models.segment_any_change.segment_anything.predictor import (
            SamPredictor,
        )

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
