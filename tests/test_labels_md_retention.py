from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tips.labels.md.retention import (
    BUNDLE_FORMAT,
    RetentionError,
    material_bundle_path,
    payload_bytes,
    put_material_record,
    put_state,
    read_material_bundle,
)

SILICON = {"mpid": "mp-149", "composition": "Si", "source_row_index": 4}


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """Bundle with an accepted NPT state at 300.125 K."""

    path = material_bundle_path(tmp_path, SILICON["mpid"])
    put_state(
        path,
        material=SILICON,
        temperature_K=300.125,
        record={"npt": {"status": "passed", "averaged_cell_A": np.eye(3).tolist()}},
        payloads={"fl_reference_extxyz": b"reference", "final_snapshot": b"snapshot"},
    )
    return path


def test_updates_keep_the_other_records_and_payloads(bundle: Path) -> None:
    put_state(bundle, material=SILICON, temperature_K=900.0, record={"npt": {"status": "failed"}})
    put_state(bundle, material=SILICON, temperature_K=900.0, record={"npt": {"status": "rejected"}})
    put_state(bundle, material=SILICON, temperature_K=300.125, record={"fl": {"status": "complete"}})
    put_material_record(
        bundle,
        material=SILICON,
        name="pre_npt_relaxation",
        record={"status": "complete"},
        payloads={"center": b"relaxed center"},
    )

    metadata, payloads = read_material_bundle(bundle)

    assert metadata["format"] == BUNDLE_FORMAT
    assert sorted(metadata["states"]) == ["T000300125mK", "T000900000mK"]
    assert metadata["states"]["T000900000mK"]["npt"] == {"status": "rejected"}
    state = metadata["states"]["T000300125mK"]
    assert state["npt"] == {"status": "passed", "averaged_cell_A": np.eye(3).tolist()}
    assert state["fl"] == {"status": "complete"}
    assert payload_bytes(payloads, state["payloads"]["fl_reference_extxyz"]) == b"reference"
    assert payload_bytes(payloads, state["payloads"]["final_snapshot"]) == b"snapshot"
    relaxation = metadata["pre_npt_relaxation"]
    assert relaxation["status"] == "complete"
    assert payload_bytes(payloads, relaxation["payloads"]["center"]) == b"relaxed center"


def test_a_bundle_belongs_to_one_material(bundle: Path) -> None:
    with pytest.raises(RetentionError, match="composition"):
        put_state(bundle, material={**SILICON, "composition": "Ge"}, temperature_K=500.0, record={"npt": {}})
