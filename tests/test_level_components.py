"""The bulk-modulus correction of the r2SCAN level (r2scan_eos_shift with r2scan_eos_volume "kept")."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from test_levels import (
    _assert_maxwell,
    _assert_same,
    _coefficients,
    _encode,
    _evaluate,
    _shifted_level,
    _structure_mean,
    _with,
)

from tips.fit.level.overlay import static_parameters
from tips.model import QUERY_MODE_CLASSICAL, R2SCAN_EOS_LOG_BULK_BOUND
from tips.model.layers import structure_means
from tips.thermo import murnaghan_volume_and_integral


def _static_cell(model, level) -> tuple[torch.Tensor, torch.Tensor]:
    """Per structure the volume and the Reuss bulk modulus of the static isotherm at the level's pressure shift."""

    batch = level.atom_to_graph
    v0, b0, b1 = static_parameters(model, level)
    pressure = level.pressure_shift.double()[batch]
    _, volume, bulk = murnaghan_volume_and_integral(v0.double(), b0.double(), b1.double(), pressure)
    total, compliance = (torch.zeros(2, dtype=torch.float64).index_add_(0, batch, x) for x in (volume, volume / bulk))
    return total, total / compliance


def _bounded_mean(model, encoded) -> torch.Tensor:
    """The structure mean of the eos component's bounded first column."""

    raw = encoded.r2scan[:, model.head.r2scan.columns["eos"].start]
    return _structure_mean(R2SCAN_EOS_LOG_BULK_BOUND * torch.tanh(raw / R2SCAN_EOS_LOG_BULK_BOUND),
                           encoded.atom_to_graph)


def test_bulk_correction_scales_b0_and_the_pressure_shift_so_the_cell_stays() -> None:
    """r2scan_eos_volume "kept": each structure's d scales its atoms' static B0 and its pressure shift by e^d, so the
    static cell and energy at P = 0 stay and the static bulk modulus there scales by e^d."""

    model = _shifted_level()
    kept = _with(model, r2scan_eos_volume="kept", r2scan_eos_shift=True)
    overlay = kept.head.r2scan
    for mode in (0, 1, 3):
        _assert_same(_evaluate(kept, mode, "r2scan"), _evaluate(model, mode, "r2scan"))  # zero outputs
    torch.manual_seed(11)
    with torch.no_grad():
        overlay.eos_network[-1].weight.normal_(0.0, 0.05)
        overlay.eos_network[-1].bias.copy_(torch.tensor([-0.15, 0.6]))  # the dB' column is unused here
    encoded = _encode(kept)
    batch = encoded.atom_to_graph
    d = _bounded_mean(kept, encoded).double()
    assert bool((d < -0.02).all())
    torch.testing.assert_close(structure_means(kept.head.overlay_log_bulk(encoded).double(), batch), d)
    level, reference = _coefficients(kept), _coefficients(model)
    old, new = reference.equation_of_state.double(), level.equation_of_state.double()
    offset = kept.config.bulk_init_offset_GPa
    torch.testing.assert_close(F.softplus(new[:, 3] + offset), F.softplus(old[:, 3] + offset) * torch.exp(d[batch]))
    others = [0, 1, 2, 4, 5, 6, 7, 8]  # with B' (6) and gamma (7, 8)
    assert torch.equal(new[:, others], old[:, others])
    torch.testing.assert_close(level.pressure_shift.double(), reference.pressure_shift.double() * torch.exp(d))
    (volume, bulk), (volume0, bulk0) = _static_cell(kept, level), _static_cell(model, reference)
    torch.testing.assert_close(volume, volume0, rtol=1e-6, atol=0.0)
    torch.testing.assert_close(bulk, bulk0 * torch.exp(d), rtol=1e-5, atol=0.0)
    zero, both = torch.zeros(2), torch.arange(2)
    with torch.no_grad():
        cold, cold0 = (m.evaluate(c, zero, zero, both, torch.full((2,), QUERY_MODE_CLASSICAL))
                       for m, c in ((kept, level), (model, reference)))
    torch.testing.assert_close(cold.volume_A3_per_atom, cold0.volume_A3_per_atom, rtol=1e-5, atol=0.0)
    torch.testing.assert_close(cold.bulk_modulus_GPa.double(), cold0.bulk_modulus_GPa.double() * torch.exp(d),
                               rtol=1e-4, atol=0.0)
    torch.testing.assert_close(cold.gibbs_residual_eV_per_atom, cold0.gibbs_residual_eV_per_atom, rtol=1e-6, atol=1e-6)
    hot, hot0 = _evaluate(kept, 3, "r2scan"), _evaluate(model, 3, "r2scan")
    assert bool((hot.bulk_modulus_GPa[1:] < hot0.bulk_modulus_GPa[1:]).all())
    assert bool((hot.thermal_expansion_1_per_K[1:] > hot0.thermal_expansion_1_per_K[1:]).all())
    _assert_maxwell(kept, 3)
