"""Fit the static energy of the level r2scan, an experimental adapter on a frozen base member, to the energies and
pressures of an r2SCAN teacher.

    python -m tips.fit.level.distill_experimental --base RUN --inputs DIR --targets TARGETS --out OUT

TARGETS holds targets.parquet and baseline.json. The target of each structure is the teacher's energy minus the PBE
energy and the baseline of its elements. The structure offset fits the target without its +U part, which the constants
of baseline.json give, and the pressure shift fits -P of the teacher at the PBE cell. A composition network fits the
whole target alone. The level uses it for all-metal structures. Writes OUT/adapter_distilled,
OUT/adapter_composition_aux (with the composition network), OUT/metrics.json and OUT/log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from tips.checkpoint import load_model_bundle, save_experimental_adapter
from tips.fit.level.distill_losses import distillation_losses, evaluate, polymorph_loss
from tips.fit.level.fitting import pick_device
from tips.fit.level.overlay import extend
from tips.fit.level.teacher_set import TeacherSet
from tips.model import ThermoModel

TERMS = ("static_offset", "composition_offset", "hubbard_offset", "pressure_shift", "electronic")
# The adapter's settings (ModelConfig).
SETTINGS = {
    **{f"experimental_{term}": True for term in TERMS},
    "experimental_element_references": True, "experimental_adapter_width": 64, "experimental_adapter_layers": 2,
    "experimental_static_width": 512, "experimental_static_layers": 4, "experimental_static_features": "uma",
    "experimental_static_local": True, "experimental_local_rules": True,
    "experimental_local_request": "atom", "experimental_local_means": True, "experimental_local_means_passes": 6,
    "experimental_local_means_weights": "balanced", "experimental_hubbard_fraction": 0.05,
    "experimental_hubbard_fraction_start": 0.025, "experimental_hubbard_nonmetal_start": 0.07,
    "experimental_hubbard_nonmetal_end": 0.11}
POLYMORPH_WEIGHT = 30.0
WARMUP = 200  # steps


def adapter_model(base: ThermoModel, hubbard_eV: dict[str, float], seed: int) -> ThermoModel:
    """``base`` with a new adapter, of which only the networks are trainable."""

    torch.manual_seed(seed)
    model = extend(base, "head.experimental.", **SETTINGS)
    adapter = model.head.experimental
    model.requires_grad_(False)
    adapter.networks.requires_grad_(True)
    with torch.no_grad():
        for z, value in hubbard_eV.items():
            adapter.hubbard_offset_eV[int(z)] = float(value)
    return model


def train(model: ThermoModel, teacher: TeacherSet, args, log) -> None:
    """AdamW with a linear warm-up and a cosine decay to 1 % of the learning rate."""

    parameters = list(model.head.experimental.networks.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    fit = np.flatnonzero(teacher.fit)
    rng = np.random.default_rng(args.seed)
    for step in range(1, args.steps + 1):
        factor = min(1.0, step / WARMUP) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / args.steps)))
        optimizer.param_groups[0]["lr"] = args.lr * max(factor, 0.01)
        losses = distillation_losses(model, teacher, rng.choice(fit, size=min(args.batch, len(fit)), replace=False))
        loss = sum(losses.values())
        if teacher.polymorph_groups:
            losses["polymorph"] = polymorph_loss(model, teacher, teacher.static_target, rng)
            loss = loss + POLYMORPH_WEIGHT * losses["polymorph"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 10.0)
        optimizer.step()
        if step % 200 == 0 or step == 1:
            log(event="train", step=step, loss=float(loss.detach()), **{k: float(v.detach()) for k, v in losses.items()})


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="training run of the base member")
    parser.add_argument("--inputs", required=True, help="its adapter inputs (extract_adapter_inputs)")
    parser.add_argument("--targets", required=True, help="folder of targets.parquet and baseline.json")
    parser.add_argument("--exclude-ids", default=None, help="text file with material ids to leave out, one per line")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=2048, help="structures per step")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    (out / "log.jsonl").unlink(missing_ok=True)
    start = time.time()

    def log(**record) -> None:
        line = json.dumps({"time": round(time.time() - start, 1), **record}, default=float)
        with (out / "log.jsonl").open("a") as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    device = pick_device()
    base, _ = load_model_bundle(args.base, device=device, backend="torch")
    base.eval()
    baseline = json.loads((Path(args.targets) / "baseline.json").read_text())
    model = adapter_model(base, baseline["hubbard_eV"], args.seed).to(device).eval()
    adapter = model.head.experimental
    exclude = set(Path(args.exclude_ids).read_text().split()) if args.exclude_ids else set()
    teacher = TeacherSet(args.inputs, args.targets, device, uma_config=model.config, exclude=exclude)
    log(event="neighborhood_inputs", **teacher.set_neighborhood_inputs(base, model.config))
    mean, std = teacher.invariant_statistics(args.seed)
    with torch.no_grad():
        adapter.static_uma_mean.copy_(mean)
        adapter.static_uma_std.copy_(std)
    log(event="data", structures=len(teacher), fit=int(teacher.fit.sum()), atoms=int(teacher.counts.sum()),
        polymorph_groups=len(teacher.polymorph_groups))
    train(model, teacher, args, log)
    metadata = {"targets": str(args.targets), "inputs": str(args.inputs), "steps": args.steps, "seed": args.seed}
    results = {"composition": evaluate(model, teacher, "validation")}
    save_experimental_adapter(out / "adapter_composition_aux", model, base_bundle=args.base, metadata=metadata)
    with torch.no_grad():  # the structure offset and the +U constants hold the whole target
        adapter.networks["composition"][-1].weight.zero_()
        adapter.networks["composition"][-1].bias.zero_()
    results.update({split: evaluate(model, teacher, split) for split in ("train", "validation", "test")})
    log(event="done", **results)
    save_experimental_adapter(out / "adapter_distilled", model, base_bundle=args.base, metadata=metadata)
    (out / "metrics.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
