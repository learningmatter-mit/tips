"""The fits that build TIP.  Each is one command with one config for both trunks (docs/training.md):

    python -m tips.fit.base --config configs/base/tip-0p1.yaml --name NEW             the base members (level pbe)
    python -m tips.fit.r2scan --parent BASE --recipe configs/r2scan/tip-0p1.yaml --name NEW        level r2scan
    python -m tips.fit.experimental --parent R2SCAN --recipe configs/experimental/tip-0p1.yaml --name NEW
    python -m tips.fit.alloy --alloy au-pt --trunk esen --name NEW                     the alloy calibration

A fit writes a plan, submits its jobs to Slurm or runs them on this machine (tips.fit.launch), and packages the model.
tips.fit.build holds the steps they share.  Experimental data are not released (docs/experimental_data.md).

Subpackages: ``train`` (training, evaluation, benchmark and interval calibrators of the base), ``cache`` (training
inputs), ``level`` (r2SCAN level), ``adapter`` (experimental level)
and ``jobs`` (job scripts).
"""
