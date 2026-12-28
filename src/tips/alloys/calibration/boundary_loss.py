"""The boundary loss of a fit: Monte Carlo of the fitted alloy's expansion and the reweighted loss.

``sample`` runs flat-histogram walks at a reference adapter.  The loss at any other adapter follows from the same
samples by reweighting with the change of the coefficients, dJ_T = P dG_T, so its derivatives with respect to every
cell's G are exact.  Each measured composition gives one term, the pseudo-Huber loss of its standardized error.  The
solvus of a dilute solution is exact in the cells' G and needs no Monte Carlo.
"""

from __future__ import annotations

from tips.alloys.montecarlo.phases import coexistence

from .common import KB_EV
from .fit_data import Boundaries
from .lattice_mc import flat_histogram
from .reweight import binodal_torch, landscape_ess
from .targets import standardized


class BoundaryLoss:
    def __init__(self, cfg: dict, data: Boundaries):
        self.cfg, self.data = cfg, data
        self.J_ref: dict = {}  # {T: coefficients of the samples}
        self.walks: dict = {}  # {T: FlatHistogram}

    def sample(self, G: dict, steps: int, round_index: int, pool) -> dict:
        """New samples at the cells' free energies ``G`` {T: [cells]}; the compositions they give."""

        if self.data.projector is None:
            return {}
        mc, features = self.cfg["mc"], self.data.system.features
        self.J_ref = {T: self.data.projector @ G[T] for T in self.data.temperatures}
        self.walks = {
            T: flat_histogram(mc["repeat"], T, J[2:], triangle=bool(features.get("triangle")),
                              env_power=int(features.get("environment", 0)), steps=steps, keep=mc["keep"],
                              seed=1000 * round_index + int(T), pool=pool)
            for T, J in self.J_ref.items()}
        return {f"binodal_{int(T)}": [round(float(v), 4) for v in coexistence(walk.f).x]
                for T, walk in self.walks.items()}

    def rho(self, z):
        """The loss of a standardized error: 2 d^2 (sqrt(1 + (z/d)^2) - 1), z^2 for errors well below d."""

        import torch

        d = self.cfg["robust_delta"]
        return 2.0 * d * d * (torch.sqrt(1.0 + (z / d) ** 2) - 1.0)

    def __call__(self, G: dict) -> tuple:
        """(loss, terms, effective sample sizes) from the cells' free energies ``G`` {T: [cells]} (torch leaves or
        arrays); ``terms`` holds (model, target, loss) of every measured composition."""

        import torch

        G = {T: v if torch.is_tensor(v) else torch.as_tensor(v, dtype=torch.float64) for T, v in G.items()}
        total = torch.zeros((), dtype=torch.float64)
        terms, ess = {}, {}
        x = self._solvus(G) if self.data.projector is None else self._gap(G, ess)
        for t in self.data.targets:
            model = x[t.T_K, t.branch]
            term = self.rho(standardized(t, model))
            total = total + term
            terms[f"{t.T_K:g}:{t.branch}"] = (float(model.detach()), t.x, float(term.detach()))
        return total, terms, ess

    def _gap(self, G: dict, ess: dict) -> dict:
        """{(T, branch): x} of the miscibility gap; fills ``ess``."""

        import torch

        projector = torch.as_tensor(self.data.projector, dtype=torch.float64)
        out = {}
        for T, walk in self.walks.items():
            dJ = (projector @ G[T] - torch.as_tensor(self.J_ref[T]))[2:]
            out[T, "lo"], out[T, "hi"] = binodal_torch(walk, dJ)
            e = landscape_ess(walk, dJ.detach().numpy())
            ess[f"{T:g}"] = min(e["mean"], 2.0 * e["min_heavy"])
        return out

    def _solvus(self, G: dict) -> dict:
        """{(T, "lo"): x} of the solubility limit."""

        import torch

        out = {}
        for T, g in G.items():
            r = torch.exp(-sum(c * g[k] for k, c in self.data.combination.items()) / (KB_EV * T))
            out[T, "lo"] = r / (1.0 + r)
        return out
