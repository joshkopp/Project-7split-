"""Command-line entry point: run scenarios x mechanisms over one or more seeds.

Writes, per run, a CSV and a dashboard PNG, and per (scenario, mechanism) pair a
JSON summary aggregated over seeds.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .ai_distributed import MECHANISMS
from .metrics import aggregate
from .scenarios import SCENARIOS, run_scenario

MIN_DRONES, MAX_DRONES = 40, 200


def _int_in(low: int, high: int | None = None):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
        if value < low or (high is not None and value > high):
            bounds = f">= {low}" if high is None else f"in {low}..{high}"
            raise argparse.ArgumentTypeError(f"must be {bounds}, got {value}")
        return value
    return parse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m swarm_sim.main",
        description="Civilian drone-swarm resilience simulation (synthetic data only).",
    )
    p.add_argument("--scenario", required=True, choices=[*SCENARIOS, "all"])
    p.add_argument("--mechanism", required=True, choices=[*MECHANISMS, "all"])
    p.add_argument("--n_drones", required=True, type=_int_in(MIN_DRONES, MAX_DRONES))
    p.add_argument("--seed", required=True, type=_int_in(0))
    p.add_argument("--steps", type=_int_in(1), default=60)
    p.add_argument("--seeds", type=_int_in(1), default=1,
                   help="number of consecutive seeds, starting at --seed")
    p.add_argument("--out", type=Path, default=Path("out"))
    return p


def _jsonable(obj):
    """Convert numpy types to plain Python; non-finite floats become null."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scenarios = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    mechanisms = list(MECHANISMS) if args.mechanism == "all" else [args.mechanism]
    seeds = list(range(args.seed, args.seed + args.seeds))
    args.out.mkdir(parents=True, exist_ok=True)

    for scenario in scenarios:
        for mechanism in mechanisms:
            stem = f"{scenario}_{mechanism}_n{args.n_drones}"
            summaries = []
            for seed in seeds:
                log = run_scenario(scenario, mechanism, args.n_drones, seed, steps=args.steps)
                log.to_csv(args.out / f"{stem}_seed{seed}.csv")
                log.plot_dashboard(args.out / f"{stem}_seed{seed}.png")
                summaries.append(log.summary())
            result = _jsonable({
                "scenario": scenario, "mechanism": mechanism, "n_drones": args.n_drones,
                "steps": args.steps, "seeds": seeds, "aggregate": aggregate(summaries),
            })
            text = json.dumps(result, indent=2, allow_nan=False)
            (args.out / f"{stem}_summary.json").write_text(text + "\n")
            print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
