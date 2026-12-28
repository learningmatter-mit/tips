"""The alloy calibration: fine-tuning TIP's experimental-level adapter on measured alloy phase boundaries, and the
phase diagram of an alloy from a model.

TIP free energies of homogeneous relaxed cells give a cluster expansion, Monte Carlo on it gives the boundaries, and
the gradient follows the chain rule from the boundaries through the expansion's linear fit to the adapter.
``python -m tips.fit.alloy`` runs a whole fit, docs/alloys.md describes the tools.

Cells and tables:

- ``common``: the alloy of a config; ``configs``: the 108-atom cells of a solid solution
- ``relax``: UMA relaxation and the files of the model inputs; ``members``: member models and their frozen inputs
- ``tipeval``, ``tables``: writing and reading the free energies of the cells

Thermodynamics of a model:

- ``surrogate``, ``lattice_mc``, ``reweight``: the cluster expansion, its Monte Carlo, reweighted boundaries
- ``baselines``: the phase diagram of a solid solution; ``dilute``: the solvus of a dilute alloy

The fit:

- ``loop``: the driver; ``options``, ``records``: its config, the member choice and its metrics
- ``targets``: the measured boundaries; ``fit_data``, ``boundary_loss``: the fitted cells and the loss
- ``replay``, ``recipe``: the experimental level's loss on its own tables
- ``mixreset``: the starting adapter's mixing reset
- ``report``: the alloy before and after the fit (``canvas`` saves its figure)
"""
