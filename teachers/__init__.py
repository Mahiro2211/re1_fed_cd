"""Teacher-model registry for prior distillation.

A "teacher" is any frozen foundation model that turns an RGB image into a
spatial feature tensor. Teachers never appear in training code — the
contract between teachers and training is the on-disk prior format:

    {prior_dir}/{image_stem}.safetensors
        't1'            fp16 [1, C, h, w]  feature of the phase-A image
        't2'            fp16 [1, C, h, w]  feature of the phase-B image
        'original_size' int64 [2]          (H, W) of the source images
        'input_size'    int64 [2]          encoder-side grid, informational

To add a teacher: create ``teachers/<name>.py``, build a ``TeacherSpec``
and call :func:`register`, then import the module at the bottom of this
file. ``analysis/precompute_priors.py --teacher <name>`` picks it up —
no changes anywhere else.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TeacherSpec:
    """Static description of a teacher model.

    Attributes:
        name: CLI identifier used by ``--teacher``.
        feature_dim: channel dimension C of the produced feature maps.
        checkpoint: default checkpoint location (absolute, or relative to the
            repo root); overridable via ``--checkpoint`` in precompute.
        build_encoder: factory ``build_encoder(device) -> encode`` where
            ``encode(img_uint8_rgb) -> tensor [1, C, h, w]`` runs on the given
            torch device. Heavy imports (torch backends, torchange, ...) and
            model construction belong inside the factory so that importing
            this package stays cheap.
        description: short human-readable note.
    """

    name: str
    feature_dim: int
    checkpoint: Path
    build_encoder: Callable[[], Callable]
    description: str = ""


_TEACHERS: dict = {}


def register(spec: TeacherSpec) -> None:
    if spec.name in _TEACHERS:
        raise ValueError(f"teacher '{spec.name}' registered twice")
    _TEACHERS[spec.name] = spec


def get_teacher(name: str) -> TeacherSpec:
    if name not in _TEACHERS:
        raise ValueError(f"unknown teacher '{name}'; available: {sorted(_TEACHERS)}")
    return _TEACHERS[name]


def available_teachers() -> list:
    return sorted(_TEACHERS)


# Built-in teachers. Import side effects populate the registry; each module's
# heavy dependencies are only imported inside its build_encoder factory.
from teachers import sam  # noqa: E402,F401
from teachers import dinov3  # noqa: E402,F401
from teachers import vpt_dinov3  # noqa: E402,F401
