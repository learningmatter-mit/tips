"""tips.alloys: the Monte Carlo, its estimators and the cluster expansion against ideal mixing and exact enumeration of
small cells, model files, and the measured boundaries of the configs."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp


def test_model_paths_are_relative_to_the_file(tmp_path, monkeypatch):
    from tips.alloys.calibration.members import model_spec

    record = tmp_path / "models" / "alloys" / "test" / "model.json"
    record.parent.mkdir(parents=True)
    base = tmp_path / "models" / "base"
    record.write_text(json.dumps({
        "name": "test",
        "pbe": ["../../base"],
        "experimental": [[".", "../../overlay"]],
        "mixing_reset": {"start": [str(base), "data:initial/overlay"], "pairs": [[29, 47]]},
    }))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TIPS_CATALOG", raising=False)
    monkeypatch.setenv("TIPS_DATA_ROOT", str(tmp_path / "data"))
    spec = model_spec(record.relative_to(tmp_path))
    assert spec["experimental"] == [(str(record.parent), str(base.parent / "overlay"))]
    assert spec["pbe"] == [str(base)]
    assert spec["mixing_reset"] == {"start": [str(base), str(tmp_path / "data/initial/overlay")], "pairs": [[29, 47]]}


def test_single_member_model_loads_outside_package(tmp_path, monkeypatch):
    from tips import api
    from tips.alloys.calibration.members import load_members, member_model

    if not (api.MODEL_DIR / "manifest.json").is_file():
        pytest.skip("needs a TIP model package")
    record = tmp_path / "before" / "model.json"
    record.parent.mkdir()
    record.write_text(json.dumps(member_model("before", "tip-esen", 9)))
    monkeypatch.chdir(tmp_path)
    for level in ("pbe", "experimental"):
        assert len(load_members(level, str(record), device="cpu")) == 1


def test_configs_give_their_measured_boundaries(tmp_path, monkeypatch):
    """The Au-Pt diagrams are averaged; the other alloys select the rows of a table by system and temperature."""

    from tips.alloys.calibration.common import System
    from tips.alloys.calibration.targets import measured
    from tips.fit import alloy

    monkeypatch.delenv("TIPS_CATALOG", raising=False)
    monkeypatch.setenv("TIPS_DATA_ROOT", str(tmp_path))
    table = tmp_path / "experimental/alloys/boundaries/boundaries.csv"
    table.parent.mkdir(parents=True)
    rows = [("Ag-Cu", "solvus", T, "Ag-rich fcc", 0.02, "Cu-rich fcc", "") for T in (794, 909, 1020, 1033)]
    rows += [("Ag-Cu", "binodal", 980, "Cu-rich fcc", 0.97, "Ag-rich fcc", 0.05),
             ("Au-Ni", "binodal", 980, "", 0.3, "", "")]
    rows += [("Al-Sc", "solvus", T, "fcc", 1e-6 * T, "Al3Sc", "") for T in range(743, 914, 10)]
    table.write_text("\n".join(["system,kind,T_K,phase_1,x_1,phase_2,x_2", *(",".join(map(str, r)) for r in rows)]))

    found = {}
    for path in sorted(alloy.CONFIGS.glob("*.yaml")):
        cfg = alloy.load_config(path)
        found[path.stem] = measured(cfg, System(**cfg["system"]), cfg["fit"]["T_K"])
        measured(cfg, System(**cfg["system"]), cfg["heldout"]["T_K"])
    gap = {(t.T_K, t.branch): (t.x, t.sigma, t.log10) for t in found["au-pt"]}
    assert len(gap) == 4 and gap[1000.0, "lo"] == (pytest.approx(0.2202), pytest.approx(0.0188, rel=1e-3), False)
    assert [(t.T_K, t.branch, t.x) for t in found["ag-cu"]] == [(909.0, "lo", 0.02), (980.0, "hi", 0.97),
                                                                (980.0, "lo", 0.05)]
    first = found["al-sc"][0]
    assert (first.T_K, first.x, first.sigma) == (853.0, pytest.approx(8.53e-4), 0.1)
    cfg = alloy.load_config(alloy.CONFIGS / "ag-cu.yaml")
    with pytest.raises(ValueError, match="no Ag-Cu composition at 700 K"):
        measured(cfg, System(**cfg["system"]), [700.0])


def ideal(n_sites: int) -> np.ndarray:
    """beta F(n) of an ideal solution: -ln C(N, n)."""

    n = np.arange(n_sites + 1)
    return -(gammaln(n_sites + 1) - gammaln(n + 1) - gammaln(n_sites - n + 1))


class Ring:
    """A periodic chain with random pair and site energies, small enough to enumerate; also a walker's backend."""

    def __init__(self, n_sites: int, temperature_K: float, seed: int = 0):
        from tips.alloys.montecarlo.estimator import beta_of

        self.n_sites, self.temperature_K = n_sites, temperature_K
        rng = np.random.default_rng(seed)
        pair, site = rng.normal(0.0, 0.05, n_sites), rng.normal(0.0, 0.03, n_sites)
        self.configs = np.array(list(itertools.product((0, 1), repeat=n_sites)))
        self.place = 1 << np.arange(n_sites)[::-1]  # configs[c @ place] == c
        self.n = self.configs.sum(axis=1)
        self.G = (self.configs != np.roll(self.configs, 1, axis=1)) @ pair + self.configs @ site
        log_weight = -beta_of(temperature_K) * self.G
        self.f = -np.array([logsumexp(log_weight[self.n == n]) for n in range(n_sites + 1)])
        self.p = np.exp(log_weight + self.f[self.n])  # canonical probability at the configuration's n
        self.occupation = (np.arange(n_sites) < n_sites // 2).astype(int)

    def _propose(self, kind: str, *sites: int):
        from tips.alloys.montecarlo.sampler import Proposal

        new = self.occupation.copy()
        new[list(sites)] = 1 - new[list(sites)]
        return Proposal(kind, sites, float(self.G[new @ self.place] - self.G[self.occupation @ self.place]), new)

    def propose_flip(self, site: int):
        return self._propose("flip", site)

    def propose_swap(self, i: int, j: int):
        return self._propose("swap", i, j)

    def accept(self, proposal) -> None:
        self.occupation = proposal.payload


def test_bar_chain_equals_exact_counting():
    """With every flip of every configuration weighted by its exact probability, the chained BAR estimate is the exact
    F(n), also when another temperature sampled the configurations."""

    from tips.alloys.montecarlo.estimator import FlipRecords, estimate

    ring, hot = Ring(8, 600.0), Ring(8, 900.0)
    start = np.repeat(np.arange(len(ring.configs)), ring.n_sites)
    site = np.tile(np.arange(ring.n_sites), len(ring.configs))
    end = start ^ ring.place[site]
    for sampled, options in ((ring, {}), (hot, {"G_sampling": hot.G})):
        records = FlipRecords(start, end, ring.n[start], ring.n[end], sampled.temperature_K, count=sampled.p[start])
        result = estimate(ring.G, records, n_sites=ring.n_sites, temperature_K=ring.temperature_K, **options)
        np.testing.assert_allclose(result.f, ring.f - ring.f[0], atol=1e-8)


def test_walker_samples_the_canonical_distribution():
    """The visits of a biased walk reproduce the canonical probability of every configuration at fixed n."""

    from tips.alloys.montecarlo.sampler import FlatHistogramWalker, WalkerSettings

    ring = Ring(6, 600.0, seed=1)
    visits = np.zeros(len(ring.configs))

    class Counter:
        def proposal(self, *args):
            pass

        def visit(self, walker):
            visits[ring.occupation @ ring.place] += 1

    walker = FlatHistogramWalker(ring, WalkerSettings(ring.temperature_K, (0, ring.n_sites), refresh_interval=2000),
                                 seed=2, recorder=Counter())
    walker.run(60_000)
    by_n = np.bincount(ring.n, weights=visits)
    assert by_n.min() > 0.5 * by_n.mean()
    np.testing.assert_allclose(visits / by_n[ring.n], ring.p, atol=0.03)


def test_lattice_free_energy_equals_exact_counting_and_reweights():
    """beta F(n) of the compiled walk on 32 sites: ideal mixing without interactions, the sum over all configurations
    up to three solute atoms with them, and the same sum after a change dJ of the coefficients."""

    import torch

    from tips.alloys.calibration.lattice_mc import flat_histogram
    from tips.alloys.calibration.reweight import reweighted_f
    from tips.alloys.expansion import ce
    from tips.alloys.montecarlo.estimator import beta_of

    T, options = 900.0, {"triangle": True, "env_power": 2, "processes": 1}
    n_features = ce.features(np.zeros((1, 32)), ce.FeatureSet(True, 2), (2, 2, 2)).shape[1]
    free = flat_histogram(2, T, np.zeros(n_features), steps=20_000, **options)
    np.testing.assert_allclose(free.f, ideal(32), atol=1e-8)

    rng = np.random.default_rng(0)
    J, dJ = 0.005 * rng.normal(size=n_features), 0.001 * rng.normal(size=n_features)
    walk = flat_histogram(2, T, J, steps=400_000, keep=2000, stride=4, **options)
    reweighted = reweighted_f(walk, torch.as_tensor(dJ)).numpy()

    def exact(coef, n):
        sites = np.array(list(itertools.combinations(range(32), n)), dtype=int)
        occupations = np.zeros((len(sites), 32), dtype=np.int8)
        np.put_along_axis(occupations, sites, 1, axis=1)
        return -logsumexp(-beta_of(T) * ce.features(occupations, ce.FeatureSet(True, 2), (2, 2, 2)) @ coef)

    for n in (1, 2, 3):
        assert walk.f[n] - walk.f[0] == pytest.approx(exact(J, n) - exact(J, 0), abs=0.03)
        assert reweighted[n] - reweighted[0] == pytest.approx(exact(J + dJ, n) - exact(J + dJ, 0), abs=0.03)


def test_cluster_expansion_recovers_its_own_energies():
    from tips.alloys.calibration.surrogate import design, fit_expansion

    rng = np.random.default_rng(0)
    occupations = (rng.random((60, 108)) < rng.random((60, 1))).astype(np.int8)
    features = {"triangle": True, "environment": 2}
    X = design(occupations, features)
    G = X @ rng.normal(0.0, 0.01, (X.shape[1], 2))
    fit = fit_expansion(occupations, ["random"] * 60, G, [300.0, 900.0], features)
    np.testing.assert_allclose(X @ fit.coef.T, G, atol=1e-5)
    np.testing.assert_allclose(fit.walker_coef(600.0), fit.coef[:, 2:].mean(axis=0), rtol=1e-12)
    assert fit.cv_meV.max() < 1e-3


def test_cumulant_of_an_ideal_solution():
    """p(n) is binomial; its variance is largest at x = 1/2, where U = 1 - m4 / (3 m2^2) = 2 / (3 N)."""

    from tips.alloys.montecarlo.tc_pipeline import max_variance

    for n_sites in (108, 256):
        result = max_variance(ideal(n_sites))
        assert abs(result["mu"]) < 1e-6
        assert abs(result["x_mean"] - 0.5) < 1e-6
        assert abs(result["U"] / (2.0 / (3.0 * n_sites)) - 1.0) < 1e-6


def test_coexistence_of_a_symmetric_regular_solution():
    """A regular solution beyond its critical interaction coexists at the potential of the end members, with
    compositions symmetric about 1/2; below it the landscape has one phase."""

    from tips.alloys.montecarlo.phases import coexistence

    n_sites = 108
    n = np.arange(n_sites + 1)
    for w, two_phase in ((3.0, True), (1.0, False)):
        f = ideal(n_sites) + w * n * (n_sites - n) / n_sites
        c = coexistence(f)
        assert c.two_phase is two_phase
        if two_phase:
            assert abs(c.mu) < 1e-6
            assert abs(c.x[0] + c.x[1] - 1.0) < 1e-9 and c.x[0] < 0.15
        else:
            assert c.status == "single" and abs(c.x[0] - 0.5) < 1e-9


def test_boundary_gradients_match_finite_differences():
    """The binodal differentiates through its implicit potential."""

    import torch

    from tips.alloys.montecarlo.phases import coexistence_torch

    n = np.arange(109)
    f0 = ideal(108) + 2.6 * n * (108 - n) / 108 + 0.3 * n * (108 - n) * (108 - 2 * n) / 108**2
    direction = np.sin(n / 9.0)
    for name, observable in (("x_lo", lambda f: coexistence_torch(f)[1]), ("x_hi", lambda f: coexistence_torch(f)[2])):
        t = torch.zeros((), dtype=torch.float64, requires_grad=True)
        observable(torch.as_tensor(f0) + t * torch.as_tensor(direction)).backward()
        h = 1e-4
        up, down = (float(observable(torch.as_tensor(f0 + sign * h * direction))) for sign in (1, -1))
        assert float(t.grad) == pytest.approx((up - down) / (2 * h), rel=1e-4), name
