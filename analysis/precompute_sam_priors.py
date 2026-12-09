"""Deprecated alias for precompute_priors.py — kept so existing commands
(analysis/precompute_sam_priors.py ...) keep working unchanged.

New code should call precompute_priors.py with --teacher (default sam_vit_h,
which reproduces the old behaviour exactly, including prior file format).
"""

import runpy
import sys
import warnings
from pathlib import Path

# Old --model_type sam_* values map onto the same teacher names.
legacy_args = {"--model_type": "--teacher"}
argv = [legacy_args.get(a, a) for a in sys.argv[1:]]
sys.argv = [sys.argv[0]] + argv

warnings.warn(
    "analysis/precompute_sam_priors.py is deprecated; "
    "use analysis/precompute_priors.py --teacher <name> instead",
    DeprecationWarning,
    stacklevel=2,
)
print(
    "[deprecation] use: analysis/precompute_priors.py (this wrapper forwards your args)"
)
runpy.run_path(
    str(Path(__file__).resolve().parent / "precompute_priors.py"), run_name="__main__"
)
