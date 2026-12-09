"""Student-side adapters and assembly glue for prior distillation.

Three decoupled pieces make a distillation run:
  teacher  — frozen priors on disk (see teachers/ registry; ``--teacher``)
  student  — this module's adapter registry: how to pull per-temporal
             stride-4 feature maps out of a student model WITHOUT touching
             the model class
  bridge   — losses.PriorDistiller, which owns the student->teacher
             projector and the loss

To wire distillation into a trainer (see BIT/centralized_teacher_train.py
for the reference wiring):

    adapter  = get_distill_adapter(opt)              # None when no priors
    distiller = build_distiller(opt)                 # None when no priors
    ...
    output, f1, f2 = adapter.features(model, im1, im2)
    d_loss = (distiller(f1, t1_prior) + distiller(f2, t2_prior)) / 2

To support a new student: add an adapter class with
``features(model, im1, im2) -> (output, f1, f2)`` and ``student_dim(opt)``,
then register it in ``STUDENT_ADAPTERS`` — no model-class changes needed.
"""

import warnings

import torch.nn as nn

from losses.distill import PriorDistiller


# --------------------------------------------------------------------------
# Prior-dir resolution with legacy-name compatibility
# --------------------------------------------------------------------------


def resolve_prior_dir(opt):
    """Effective prior directory: --prior_dir (canonical) or --sam_prior_dir
    (legacy alias, kept so pre-refactor commands keep working)."""
    legacy = getattr(opt, "sam_prior_dir", None)
    canonical = getattr(opt, "prior_dir", None)
    if legacy is not None and canonical is None:
        warnings.warn(
            "--sam_prior_dir is deprecated, prefer --prior_dir (same meaning); "
            "the alias will be removed eventually",
            DeprecationWarning,
            stacklevel=2,
        )
        return legacy
    return canonical


# --------------------------------------------------------------------------
# Student adapters
# --------------------------------------------------------------------------


class BitAdapter:
    """BIT (models/bit_cd.py): forward(return_features=True) yields the
    siamese stride-4 maps [B,32,h,w] alongside the output."""

    name = "bit"

    def student_dim(self, opt):
        return 32  # BASE_Transformer dim, fixed for all net_name variants

    def features(self, model, im1, im2):
        output, f1, f2 = model(im1, im2, return_features=True)
        return output, f1, f2


class _NeckInputProbe:
    """Captures the input of a module each time it runs (forward_pre_hook)."""

    def __init__(self, module):
        self.captured = None
        self._handle = module.register_forward_pre_hook(self._hook)

    def _hook(self, module, args):
        self.captured = args[0] if len(args) == 1 else args

    def remove(self):
        self._handle.remove()


class CDDGNetAdapter:
    """CDDGNet / ChangeRWKV (CDDGNet/models/main_model.ChangeDetection).

    Both backbones return per-temporal stage features
    (x1..x4 = t1 branch, y1..y4 = t2 branch) which are consumed by the neck,
    so a forward_pre_hook on model.neck captures them without touching the
    model. x1/y1 are stride-4 maps with base_channels channels — the exact
    analogue of BIT's s4 features. EXPERIMENTAL: verified on the
    siamese_wavelet_resnet18 backbone; assume the tuple layout for changerwkv
    from its documented forward contract.
    """

    name = "cddgnet"
    _T1_STAGE1_IDX = 0  # x1 in (x1, x2, x3, x4, y1, y2, y3, y4)
    _T2_STAGE1_IDX = 4  # y1

    def student_dim(self, opt):
        return getattr(opt, "base_channels", 32)

    def features(self, model, im1, im2):
        probe = _NeckInputProbe(model.neck)
        try:
            output = model(im1, im2)
        finally:
            probe.remove()
        feats = probe.captured
        if not isinstance(feats, (tuple, list)) or len(feats) < 5:
            raise RuntimeError(
                "CDDGNetAdapter expected the neck input to be a tuple of "
                f"per-stage features (x1..x4, y1..y4), got: {type(feats)}"
            )
        return output, feats[self._T1_STAGE1_IDX], feats[self._T2_STAGE1_IDX]


STUDENT_ADAPTERS = {
    BitAdapter.name: BitAdapter,
    CDDGNetAdapter.name: CDDGNetAdapter,
}


def get_distill_adapter(opt):
    """Adapter for this run, or None when distillation is off (no priors)."""
    if resolve_prior_dir(opt) is None:
        return None
    explicit = getattr(opt, "student_adapter", None)
    if explicit is not None:
        if explicit not in STUDENT_ADAPTERS:
            raise ValueError(
                f"unknown student adapter '{explicit}'; available: {sorted(STUDENT_ADAPTERS)}"
            )
        return STUDENT_ADAPTERS[explicit]()
    # Auto-detect: CDDGNet-family trainers carry --backbone; BIT trainers don't.
    return STUDENT_ADAPTERS["cddgnet" if hasattr(opt, "backbone") else "bit"]()


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def build_distiller(opt, logger=None):
    """PriorDistiller for this run, or None when distillation is off.

    Validates the --teacher name (against the teachers/ registry) early, so
    a typo fails at startup instead of mid-training. The returned module's
    parameters must be added to the optimizer alongside the student's.
    """
    if resolve_prior_dir(opt) is None:
        return None
    from teachers import get_teacher  # lazy: keeps teachers/ optional

    spec = get_teacher(getattr(opt, "teacher", "sam_vit_h"))
    adapter = get_distill_adapter(opt)
    distiller = PriorDistiller(
        student_dim=adapter.student_dim(opt),
        teacher_dim=getattr(opt, "teacher_dim", 256),
    )
    if logger is not None:
        logger.info(
            f"distillation ON: teacher={spec.name} (dim={spec.feature_dim}), "
            f"student_adapter={adapter.name} (dim={adapter.student_dim(opt)}), "
            f"priors={resolve_prior_dir(opt)}"
        )
    return distiller
