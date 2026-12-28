"""The loss terms of the experimental adapter fit: calorimetry, volumes, polymorph pairs and formation enthalpies.

Every term is a mean over polymorphs (or pairs) of each one's weighted mean error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from tips.thermo import ThermoOutput

from .targets import J_PER_EV, attach, query_table


def entropy_poly_weights(cal: pd.DataFrame) -> pd.Series:
    """Per-polymorph weights of the entropy terms (s, s298): s_weight times poly_weight where given."""

    factor = cal.groupby("polymorph_id").s_weight.first().astype(float)
    if "poly_weight" in cal:
        factor = factor * cal.groupby("polymorph_id").poly_weight.first().astype(float)
    return factor


class Objective:
    """Differentiable loss terms over the target rows of a polymorph set (one batch).

    ``terms`` maps each term that has rows to its number of groups (polymorphs or pairs).  With row factors (column
    ``factor``) the formation term is their weighted mean over rows, otherwise the mean over polymorphs."""

    def __init__(self, t: dict, pids: list, terms: tuple, device: torch.device, static: dict):
        self.pids = list(pids)
        self.local = {p: i for i, p in enumerate(self.pids)}
        self.q = query_table(t, set(pids), dense=False)
        self.device = device
        self.T = self._tensor(self.q["T"])
        self.P = self._tensor(self.q["P"])
        self.graph = self._index(self.q.polymorph_id.map(self.local))
        self.static = self._tensor(self.q.polymorph_id.map(static))  # eV/atom of each query's structure
        self.terms: dict[str, int] = {}
        chosen, sel = set(terms), set(pids)
        cal = t["cal"][t["cal"].polymorph_id.isin(sel)]
        if len(cal) and {"cp", "s", "h"} & chosen:
            self._add_calorimetry(cal, chosen)
        if len(cal) and "s298" in terms:
            self._add_entropy_298(cal)
        vol = t["vol"][t["vol"].polymorph_id.isin(sel)]
        if len(vol) and "v" in terms:
            self.vol = self._volumes("v", vol, "P_GPa")
        cells = None if t["cells"] is None else t["cells"][t["cells"].polymorph_id.isin(sel)]
        if cells is not None and "train" in cells:
            cells = cells[cells.train.astype(bool)]
        if cells is not None and len(cells) and "vcell" in terms:
            self.cells = self._volumes("vcell", cells, 0.0)
        pairs = t["pairs"][t["pairs"].polymorph_a.isin(sel) & t["pairs"].polymorph_b.isin(sel)]
        if len(pairs) and "pair" in terms:
            self._add_pairs(pairs)
        form = t["form"][t["form"].polymorph_id.isin(sel)]
        if len(form) and "form" in terms:
            self._add_formation(form)

    def _tensor(self, a, dtype=torch.float32) -> torch.Tensor:
        return torch.as_tensor(np.asarray(a), dtype=dtype, device=self.device)

    def _index(self, a) -> torch.Tensor:
        return self._tensor(a, torch.long)

    def _add_calorimetry(self, cal: pd.DataFrame, chosen: set) -> None:
        cal = attach(attach(cal, self.q, "polymorph_id", "T", 0.0, "qi"), self.q, "polymorph_id", "H_ref_T", 0.0, "qr")
        codes, uniq = pd.factorize(cal.polymorph_id)
        self.cal = {"q": self._index(cal.qi), "qr": self._index(cal.qr), "poly": self._index(codes), "n": len(uniq),
                    "w": self._tensor(cal.weight), "cp": self._tensor(cal.Cp_atom), "s": self._tensor(cal.S_atom),
                    "h": self._tensor(cal.H_inc_meV)}
        if "poly_weight" in cal:
            self.cal["pw"] = self._tensor(cal.groupby("polymorph_id").poly_weight.first().reindex(uniq))
        if "s_weight" in cal:
            self.cal["pws"] = self._tensor(entropy_poly_weights(cal).reindex(uniq))
        self.terms.update({k: len(uniq) for k in ("cp", "s", "h") if k in chosen})

    def _add_entropy_298(self, cal: pd.DataFrame) -> None:
        at = cal[np.isclose(cal["T"], 298.15)]
        if not len(at):
            return
        at = attach(at, self.q, "polymorph_id", "T", 0.0, "qi")
        codes, uniq = pd.factorize(at.polymorph_id)
        self.s298 = {"q": self._index(at.qi), "poly": self._index(codes), "n": len(uniq),
                     "w": self._tensor(at.weight), "s": self._tensor(at.S_atom)}
        if "poly_weight" in at:
            self.s298["pw"] = self._tensor(at.groupby("polymorph_id").poly_weight.first().reindex(uniq))
        if "s_weight" in at:
            self.s298["pw"] = self._tensor(entropy_poly_weights(at).reindex(uniq))
        self.terms["s298"] = len(uniq)

    def _volumes(self, term: str, rows: pd.DataFrame, p) -> dict:
        rows = attach(rows, self.q, "polymorph_id", "T", p, "qi")
        codes, uniq = pd.factorize(rows.polymorph_id)
        self.terms[term] = len(uniq)
        return {"q": self._index(rows.qi), "poly": self._index(codes), "n": len(uniq),
                "v": self._tensor(rows.V_A3_atom)}

    def _add_pairs(self, pairs: pd.DataFrame) -> None:
        pairs = attach(attach(pairs, self.q, "polymorph_a", "T", "P_GPa", "qa"), self.q, "polymorph_b", "T", "P_GPa",
                       "qb")
        codes, uniq = pd.factorize(pairs.pair_id)
        self.pairs = {"qa": self._index(pairs.qa), "qb": self._index(pairs.qb), "poly": self._index(codes),
                      "n": len(uniq), "dg": self._tensor(pairs.dG_meV)}
        if "row_weight" in pairs:
            self.pairs["w"] = self._tensor(pairs.row_weight)
        self.terms["pair"] = len(uniq)

    def _add_formation(self, form: pd.DataFrame) -> None:
        form = attach(form, self.q, "polymorph_id", "T", 0.0, "qi")
        codes, uniq = pd.factorize(form.polymorph_id)
        self.form = {"q": self._index(form.qi), "poly": self._index(codes), "n": len(uniq),
                     "w": self._tensor(form.weight), "h": self._tensor(form.H_meV),
                     "graph": self._index(form.polymorph_id.map(self.local))}
        if "factor" in form:
            self.form["wf"] = self._tensor(form.weight * form.factor)
        self.terms["form"] = len(uniq)

    @staticmethod
    def poly_mean(values, weights, poly, n, poly_weights=None):
        """Mean over groups of each group's weighted mean.  Groups whose row weights sum to 0 drop out.
        ``poly_weights`` (one per group) weight the outer mean."""

        num = torch.zeros(n, device=values.device).index_add(0, poly, weights * values)
        den = torch.zeros(n, device=values.device).index_add(0, poly, weights)
        keep = den > 0
        if poly_weights is None:
            return (num[keep] / den[keep]).mean()
        pw = poly_weights[keep]
        return ((num[keep] / den[keep]) * pw).sum() / pw.sum().clamp_min(1e-12)

    def raw(self, out: ThermoOutput, reference: torch.Tensor | None, offset: torch.Tensor) -> dict:
        """Unscaled loss of each term: Cp and S in J/(K mol-atom), H_inc, dG and H_SER in meV/atom, V in %.

        ``reference`` is each structure's composition-weighted element reference (eV/atom).  The absolute energies pass
        gradients only to ``offset``, each structure's mean static offset (eV/atom), so thermal data alone fit the
        thermal terms."""

        res = {}
        S = out.entropy_eV_per_atom_K * J_PER_EV
        Cp = out.heat_capacity_cp_eV_per_atom_K * J_PER_EV
        H = (out.gibbs_residual_eV_per_atom + self.T * out.entropy_eV_per_atom_K) * 1.0e3
        if "cp" in self.terms:
            c = self.cal
            res["cp"] = self.poly_mean((Cp[c["q"]] - c["cp"]).abs(), c["w"], c["poly"], c["n"], c.get("pw"))
        if "s" in self.terms:
            c = self.cal
            res["s"] = self.poly_mean((S[c["q"]] - c["s"]).abs(), c["w"], c["poly"], c["n"], c.get("pws", c.get("pw")))
        if "s298" in self.terms:
            c = self.s298
            res["s298"] = self.poly_mean((S[c["q"]] - c["s"]).abs(), c["w"], c["poly"], c["n"], c.get("pw"))
        if "h" in self.terms:
            c = self.cal
            res["h"] = self.poly_mean((H[c["q"]] - H[c["qr"]] - c["h"]).abs(), c["w"], c["poly"], c["n"],
                                      c.get("pw"))
        V = out.volume_A3_per_atom
        for key in ("v", "vcell"):
            if key in self.terms:
                d = self.vol if key == "v" else self.cells
                rel = (V[d["q"]] / d["v"] - 1.0).abs() * 100.0
                res[key] = self.poly_mean(rel, torch.ones_like(rel), d["poly"], d["n"])
        G = out.gibbs_residual_eV_per_atom * 1.0e3 + self.static * 1.0e3
        Habs = H + self.static * 1.0e3
        moved = (offset - offset.detach()).index_select(0, self.graph) * 1.0e3
        G, Habs = G.detach() + moved, Habs.detach() + moved
        if "pair" in self.terms:
            p = self.pairs
            err = (G[p["qb"]] - G[p["qa"]] - p["dg"]).abs()
            res["pair"] = self.poly_mean(err, p.get("w", torch.ones_like(err)), p["poly"], p["n"])
        if "form" in self.terms and reference is not None:
            f = self.form
            err = (Habs[f["q"]] - reference[f["graph"]] * 1.0e3 - f["h"]).abs()
            if "wf" in f:
                res["form"] = (f["wf"] * err).sum() / f["wf"].sum().clamp_min(1e-12)
            else:
                res["form"] = self.poly_mean(err, f["w"], f["poly"], f["n"])
        return res


