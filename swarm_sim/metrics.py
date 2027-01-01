"""Per-step metrics log, run summaries, seed aggregation and plots.

Energy and latency values are modelled by the simulator, not measured.
"""
from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from .entities import DroneClass, StepRecord, Swarm

_COLORS = ("#257de0", "#f47230", "#00b894")  # blue, orange, aqua: fixed order

CONVERGENCE_FRACTION = 0.9
# Physics dashboard panels (high fidelity only): title, y label, ((column, label), ...).
_PHYSICS_PANELS = (
    ("Link SNR", "dB", (("snr_db_mean", "mean"), ("snr_db_p10", "10th percentile"))),
    ("Packet error rate", "fraction", (("per_mean", "mean"),)),
    ("Battery state of charge", "fraction", (("soc_mean", "mean"), ("soc_min", "minimum"))),
    ("Thermal throttling", "fraction of drones", (("throttle_fraction", "throttled"),)),
    ("Propulsion power per drone", "W", (("hover_w", "hover"), ("transit_w", "transit"))),
    ("Latency breakdown", "s", (("latency_compute_s", "compute"), ("latency_queue_s", "queue"),
                                ("latency_transmit_s", "transmit"))),
    ("Detection range", "m", (("detect_range_m", "range"),)),
    ("Sensor noise used", "classifier input units", (("noise_std_used", "std"),)),
)


def convergence_round(rows: list[dict], fraction: float = CONVERGENCE_FRACTION) -> float:
    """1-based number of the first round whose accuracy reaches `fraction` of the
    same round's reference (baseline_accuracy). NaN if no round does."""
    for i, r in enumerate(rows, start=1):
        acc, ref = r.get("accuracy", np.nan), r.get("baseline_accuracy", np.nan)
        if np.isfinite(acc) and np.isfinite(ref) and acc >= fraction * ref:
            return float(i)
    return float("nan")


def _finite(values) -> np.ndarray:
    a = np.asarray(list(values), dtype=float)
    return a[np.isfinite(a)]


def _mean(values) -> float:
    a = _finite(values)
    return float(a.mean()) if a.size else float("nan")


def _pct(values, q: float) -> float:
    a = _finite(values)
    return float(np.percentile(a, q)) if a.size else float("nan")


def _save(fig, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


class MetricsLog:
    """One run: one row per StepRecord."""

    def __init__(self, meta: dict):
        self.meta = dict(meta)
        self.rows: list[dict] = []
        self.extra_keys: dict[str, None] = {}   # ordered set of high-fidelity columns

    def add(self, record: StepRecord, swarm: Swarm, network, extra: dict | None = None) -> None:
        """Store the record plus swarm state. `network` may be None.

        `extra` adds columns (high fidelity); it may not overwrite a standard one."""
        row = asdict(record)
        row["alive_fraction"] = swarm.alive_fraction()
        for cls in DroneClass:
            # All drones of the class, dead ones included, so failures do not skew the mean.
            ds = [d for d in swarm.drones if d.cls == cls]
            row[f"energy_left_{cls.value}_j"] = _mean(d.energy_j for d in ds)
            row[f"energy_used_{cls.value}_j"] = _mean(d.spec.battery_j - d.energy_j for d in ds)
        row["network_total_bytes"] = getattr(network, "total_bytes", float("nan"))
        if extra:
            clash = sorted(set(extra) & (set(row) | set(self.meta)))
            if clash:
                raise ValueError(f"extra columns overwrite standard ones: {clash}")
            row.update(extra)
            self.extra_keys.update(dict.fromkeys(extra))
        self.rows.append(row)

    def _col(self, key: str) -> list:
        return [r[key] for r in self.rows]

    def to_csv(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fields = list(self.meta)
        keys = dict.fromkeys(k for r in self.rows for k in r)
        fields += [k for k in keys if k not in self.meta]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows({**self.meta, **r} for r in self.rows)

    def summary(self) -> dict:
        """Numbers only. total_bytes and total_energy_j sum what the records report;
        energy_used_*, alive_fraction and network_total_bytes are end-of-run values.

        Only when extra columns were logged: each numeric one is added as its mean over
        steps (soc_mean: last value, soc_min: run minimum), plus convergence_round
        for federated runs."""
        last = self.rows[-1] if self.rows else {}
        recovery = _finite(self._col("recovery_time_s"))
        out = {
            "steps": len(self.rows),
            "success_rate": _mean(self._col("success")),
            "latency_mean_s": _mean(self._col("latency_s")),
            "latency_p50_s": _pct(self._col("latency_s"), 50),
            "latency_p95_s": _pct(self._col("latency_s"), 95),
            "total_bytes": int(sum(self._col("bytes"))),
            "total_energy_j": float(sum(self._col("energy_j"))),
            "n_recoveries": int(recovery.size),
            "recovery_time_s": _mean(recovery),
        }
        for key in ("accuracy", "false_positive_rate", "baseline_accuracy", "participating"):
            out[key] = _mean(self._col(key))
        for key in ["alive_fraction", "network_total_bytes"] + [
                f"energy_used_{c.value}_j" for c in DroneClass]:
            out[key] = last.get(key, float("nan"))
        for key in self.extra_keys:
            values = [r.get(key, float("nan")) for r in self.rows]
            if not all(isinstance(v, (int, float, np.number)) for v in values):
                continue
            if key == "soc_mean":
                out[key] = float(values[-1])
            elif key == "soc_min":
                finite = _finite(values)
                out[key] = float(finite.min()) if finite.size else float("nan")
            else:
                out[key] = _mean(values)
        if self.extra_keys and self.rows and self.rows[0].get("mechanism") == "federated":
            out["convergence_round"] = convergence_round(self.rows)
        return out

    def plot_physics(self, path) -> None:
        """Second dashboard, for the high-fidelity columns. Missing data is labelled."""
        t = np.asarray(self._col("t"), dtype=float)
        fig, axes = plt.subplots(2, 4, figsize=(20, 8))
        for ax, (title, unit, series) in zip(axes.ravel(), _PHYSICS_PANELS):
            drawn = False
            for (key, label), color in zip(series, _COLORS):
                y = np.asarray([r.get(key, np.nan) for r in self.rows], dtype=float)
                if np.isfinite(y).any():
                    ax.plot(t, y, color=color, label=label, linewidth=2, marker=".")
                    drawn = True
            _style(ax, f"{title} (modelled)", "time (s)", unit)
            if drawn:
                ax.legend(frameon=False)
            else:
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")
        if self.meta:
            fig.suptitle(", ".join(f"{k}={v}" for k, v in self.meta.items()))
        _save(fig, path)

    def plot_dashboard(self, path) -> None:
        t = np.asarray(self._col("t"), dtype=float)
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        acc, fpr, lat, alive, energy, rec = axes.ravel()
        line = dict(linewidth=2, marker=".")

        acc.plot(t, self._col("accuracy"), color=_COLORS[0], label="swarm", **line)
        acc.plot(t, self._col("baseline_accuracy"), color="#777777", linestyle="--",
                 linewidth=2, label="centralized baseline")
        _style(acc, "Accuracy", "time (s)", "fraction correct")
        acc.legend(frameon=False)

        fpr.plot(t, self._col("false_positive_rate"), color=_COLORS[0], **line)
        _style(fpr, "False-positive rate", "time (s)", "rate")
        for ax in (acc, fpr):
            ax.set_ylim(-0.02, 1.02)
        for ax, key in ((acc, "accuracy"), (fpr, "false_positive_rate")):
            if not _finite(self._col(key)).size:
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")

        latencies = _finite(self._col("latency_s"))
        _style(lat, "Latency distribution (modelled)", "latency (s)", "steps")
        if latencies.size:
            lat.hist(latencies, bins=20, color=_COLORS[0], edgecolor="white")
            for q, ls in ((50, "-"), (95, "--")):
                v = _pct(latencies, q)
                lat.axvline(v, color="#333333", linestyle=ls, label=f"p{q} = {v:.3g} s")
            lat.set_ylim(top=lat.get_ylim()[1] * 1.3)  # headroom for the legend
            lat.legend(frameon=False, loc="upper center", ncols=2)
        else:
            lat.text(0.5, 0.5, "no latency data", transform=lat.transAxes, ha="center")

        alive.plot(t, self._col("alive_fraction"), color=_COLORS[0], **line)
        _style(alive, "Fraction of drones alive", "time (s)", "fraction")
        alive.set_ylim(-0.02, 1.02)

        for cls, color in zip(DroneClass, _COLORS):
            energy.plot(t, self._col(f"energy_used_{cls.value}_j"), color=color,
                        linewidth=2, label=cls.value)
        _style(energy, "Compute + radio energy per drone (modelled)" if self.meta.get("fidelity") == "high"
               else "Mean energy used per drone (modelled)", "time (s)", "J")
        energy.legend(frameon=False)

        times = np.asarray(self._col("recovery_time_s"), dtype=float)
        hit = np.isfinite(times)
        _style(rec, "Fault-recovery time", "time of rebuild (s)", "recovery time (s)")
        if hit.any():
            rec.vlines(t[hit], 0, times[hit], color=_COLORS[0], linewidth=2)
            rec.plot(t[hit], times[hit], "o", color=_COLORS[0], markersize=8)
            rec.set_xlim(alive.get_xlim())
            rec.set_ylim(bottom=0)
        else:
            rec.text(0.5, 0.5, "no recoveries recorded", transform=rec.transAxes, ha="center")

        if self.meta:
            fig.suptitle(", ".join(f"{k}={v}" for k, v in self.meta.items()))
        _save(fig, path)


def aggregate(summaries: list[dict]) -> dict:
    """{key: {"mean", "ci95", "n"}} over seeds. ci95 is the Student-t half-width,
    NaN when fewer than two finite values exist. Non-numeric entries are skipped."""
    keys = dict.fromkeys(k for s in summaries for k, v in s.items()
                         if isinstance(v, (int, float, np.number)))
    out = {}
    for key in keys:
        a = _finite(s.get(key, float("nan")) for s in summaries)
        n = int(a.size)
        ci = float(stats.t.ppf(0.975, n - 1) * stats.sem(a)) if n > 1 else float("nan")
        out[key] = {"mean": float(a.mean()) if n else float("nan"), "ci95": ci, "n": n}
    return out


def plot_load_vs_size(results: dict[int, dict], path) -> None:
    """results: {n_drones: aggregate(...)}. Error bars are 95% CIs over seeds."""
    sizes = sorted(results)
    missing = {"mean": float("nan"), "ci95": float("nan")}

    def series(ax, key, label=None, color=_COLORS[0], per_drone_step=False):
        means, cis = [], []
        for n in sizes:
            stat = results[n].get(key, missing)
            scale = 1.0
            if per_drone_step:
                scale = n * results[n].get("steps", missing)["mean"]
            means.append(stat["mean"] / scale)
            cis.append(np.nan_to_num(stat["ci95"]) / scale)
        ax.errorbar(sizes, means, yerr=cis, color=color, label=label,
                    linewidth=2, marker="o", markersize=8, capsize=4)

    fig, (total, each, lat) = plt.subplots(1, 3, figsize=(15, 4.5))
    series(total, "total_bytes")
    _style(total, "Total communication load", "swarm size (drones)", "bytes per run")
    series(each, "total_bytes", per_drone_step=True)
    _style(each, "Load per drone", "swarm size (drones)", "bytes per drone per step")
    series(lat, "latency_p50_s", "p50", _COLORS[0])
    series(lat, "latency_p95_s", "p95", _COLORS[1])
    _style(lat, "Latency (modelled)", "swarm size (drones)", "seconds")
    lat.legend(frameon=False)
    for ax in (total, each, lat):
        ax.set_ylim(bottom=0)
    _save(fig, path)
