"""Fit the experimental adapter of a frozen TIPS model to measured thermochemistry (query mode 4).

    python -m tips.fit.adapter.post_train_experimental --base RUN_DIR --features FEATURES.pt --targets TARGET_DIR
        --out OUT_DIR [--terms static_offset,pressure_shift,electronic] [--element-references] [--folds cv,final]

Targets (TARGET_DIR, per atom, energies in kJ/mol-atom on the standard element reference, SER):
  calorimetric.parquet  Cp and S (J/(K mol-atom)), H_inc and H_atom at 1 bar, with dataset weights
  volume.parquet        V(T, P) (A^3/atom)
  pairs.parquet         dG(T, P) = G_b - G_a of polymorph pairs, and transition temperatures
  polymorphs.parquet    polymorph_id, chemical_system, fold (0-4, by chemical system) and metric groups

Loss: the weighted sum over terms (--weights) of the mean over polymorphs of each one's weighted mean absolute error,
divided by the term's value at the start.  Absolute energies are the UMA static energy plus the predicted residual minus
the composition-weighted element references, which start from a least-squares fit.

Outputs (OUT_DIR): args.json, log.jsonl, metrics.json (held-out metrics at each --eval-steps step), predictions/
(--save-predictions) and adapter_final/ (--save-adapter), which tips.api.load_model reads.
"""

from __future__ import annotations

from .cli import parse_args
from .run import train


def main(argv=None) -> int:
    return train(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
