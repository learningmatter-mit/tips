"""The DOS and magnetic heads fitted to computed labels (tips.fit.adapter.distill_physics)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from adapter_utils import fit_args, models, on, randomize, save_adapter, tensors

from tips.checkpoint import load_model_bundle
from tips.fit.adapter import distill_physics as physics
from tips.fit.adapter.start import experimental_model
from tips.fit.level.teacher_set import TeacherSet


def test_curves_align_by_material_and_are_zero_on_the_full_grid(tmp_path):
    """b is zero on the fitted temperatures and nonzero at 50 K, so its curve does not count as zero."""

    grid = [0, 50, *physics.FIT_T]
    table = pa.table({
        "material_id": ["b", "a", "c"],
        "supported": [True, True, False],
        "electronic_entropy_J_per_K_mol": [[0, 1] + [0] * 12, [0] * 14, None],
    }).replace_schema_metadata({"temperatures_K": ",".join(map(str, grid))})
    path = tmp_path / "curves.parquet"
    pq.write_table(table, path)
    y, have, zero = physics.electronic_labels(path, ["a", "c", "b", "d"])
    assert y.shape == (4, 12) and not y.any()
    assert have.tolist() == [True, False, True, False]
    assert zero.tolist() == [True, False, False, False]


def test_masked_sites_supervise_zero_curves_only():
    class Teacher:
        def __len__(self):
            return 5

        def batch(self, part):
            graph = torch.arange(len(part)).repeat_interleave(2)
            return None, SimpleNamespace(atom_to_graph=graph, local_composition=None), None, None

    mask = torch.tensor([1, 1, 1, 0, 0, 0, 0, 1, 1, 1], dtype=torch.float32)
    adapter = SimpleNamespace(electronic_scale_columns=lambda *args: torch.stack([mask, mask], dim=1))
    keep = physics.trusted_curves(Teacher(), adapter, np.array([1, 1, 1, 1, 0], bool),
                                  np.array([0, 1, 1, 0, 0], bool))
    assert keep.tolist() == [True, True, False, False, False]


def test_moments_follow_the_site_order_of_the_cache(tmp_path):
    teacher = TeacherSet.__new__(TeacherSet)
    teacher.frame = pd.DataFrame({"material_id": ["a", "b"]})
    teacher.device = torch.device("cpu")
    teacher.counts = torch.tensor([2, 1])
    teacher.node_ptr = torch.tensor([0, 2, 3])
    teacher.numbers = torch.tensor([26, 8, 28])
    path = tmp_path / "magnetic.parquet"
    sites = pd.DataFrame({"material_id": ["b", "a", "a"], "site": [0, 1, 0], "atomic_number": [28, 8, 26],
                          "chgnet_moment_muB": [1., 1., 1.], "moment_muB": [0.5, 0., 2.]})
    sites.to_parquet(path)
    y = physics.magnetic_labels(path, teacher)
    np.testing.assert_allclose(y[teacher.atom_indices(np.array([1, 0]))], np.log1p([0.5, 2., 0.]))
    sites.assign(atomic_number=[29, 8, 26]).to_parquet(path)
    with pytest.raises(ValueError, match="site indices or atomic numbers"):
        physics.magnetic_labels(path, teacher)


def test_fitted_heads_join_a_static_adapter(tmp_path):
    """--physics-adapter copies both heads and their scales into an adapter that starts from --init-adapter."""

    _, static = models(**on("pressure_shift", "composition_offset"))
    _, heads = models(**on("electronic_dos", "electronic_scale", "magnetic", "magnetic_scale"),
                      experimental_electronic_dos_rule="mp_atom")
    randomize(static)
    randomize(heads)
    start, physics_adapter = save_adapter(tmp_path, static, "static"), save_adapter(tmp_path, heads, "physics")
    base, _ = load_model_bundle(tmp_path / "base")
    model = experimental_model(base, fit_args(
        f"--init-adapter {start} --physics-adapter {physics_adapter} --add-terms element_electronic "
        "--electronic-pressure-exponent 1.5 --element-electronic-scope atom_masked --element-electronic-cap 4"))
    state = model.head.experimental.state_dict()
    for key, value in {**tensors(start), **tensors(physics_adapter)}.items():
        assert torch.equal(state[key], value), key
    assert model.config.experimental_electronic_dos_rule == "mp_atom"
    assert model.config.experimental_electronic_pressure_exponent == 1.5
    assert model.config.experimental_element_electronic_scope == "atom_masked"
    assert model.config.experimental_element_electronic_cap_J == 4.0


def test_training_rows_ignore_static_validity():
    frame = pd.DataFrame({"material_id": ["a", "b", "c", "d"], "valid": [False, True, True, True],
                          "split": ["train", "validation", "test", "train"]})
    assert physics.training_indices(frame, ["d"]).tolist() == [0]
