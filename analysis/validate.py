"""Check each model against something outside itself. Writes results/validation.json and plots.

Run: python analysis/validate.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm_sim import ai_distributed as ai
from swarm_sim.comm import MeshNetwork
from swarm_sim.entities import make_swarm, rng_streams
from swarm_sim.jamming import Interferer, backhaul_loss, link_quality

OUT = Path("results")
SEEDS = range(2000, 2010)
R = {}


def setup(n=60, seed=0, jammer=None):
    rngs = rng_streams(seed)
    swarm = make_swarm(n, rngs["swarm"])
    return rngs, swarm, MeshNetwork(swarm, rngs["comm"], jammer)


def save(name):
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=110)
    plt.close()


def percolation():
    """Largest-component fraction under node loss, against plain random geometric graphs."""
    losses = [0, .1, .2, .3, .4, .5, .6, .7]
    sim, rgg = [], []
    for loss in losses:
        a, b = [], []
        for seed in SEEDS:
            _, swarm, net = setup(100, seed)
            pick = np.random.default_rng(seed)
            swarm.fail(pick.choice(100, int(100 * loss), replace=False).tolist())
            net.update(0)
            a.append(net.largest_component_fraction())
            # External reference: a plain disc graph on the same positions with one radius,
            # chosen so it has as many links as the mesh.
            pts = {i: d.pos for i, d in enumerate(swarm.alive())}
            dists = np.sort(pdist(np.array(list(pts.values()))))
            radius = dists[max(net.graph.number_of_edges() - 1, 0)]
            g = nx.random_geometric_graph(len(pts), radius, pos=pts)
            b.append(max(map(len, nx.connected_components(g))) / len(g))
        sim.append(float(np.mean(a)))
        rgg.append(float(np.mean(b)))
    plt.plot(losses, sim, "o-", label="simulated mesh")
    plt.plot(losses, rgg, "s--", label="random geometric graph (same link count)")
    plt.xlabel("fraction of drones failed")
    plt.ylabel("largest component fraction")
    save("percolation")
    R["percolation"] = {"loss": losses, "mesh": sim, "rgg": rgg}


def jam_curves():
    tx, rx = np.array([0., 0.]), np.array([100., 0.])
    dist = [0, 10, 25, 50, 100, 200, 400, 1000, 10000]
    curves = {}
    for mode in ("barrage", "spot"):
        curves[mode] = [link_quality(tx, rx, 20, jammer=Interferer(rx + [d, 0], 20, mode=mode))[1] for d in dist]
        plt.semilogx([max(d, 1) for d in dist], curves[mode], "o-", label=mode)
    plt.xlabel("jammer to receiver (m)")
    plt.ylabel("packet loss, 100 m worker link")
    save("jam_distance")
    offsets = [0, 2, 5, 9, 10, 11, 12, 20]
    off = [link_quality(tx, rx, 20, jammer=Interferer(rx + [50, 0], 20, center_hz=2.4e9 + f * 1e6))[1]
           for f in offsets]
    R["jam"] = {"distance_m": dist, **curves, "offset_mhz": offsets, "loss_vs_offset": off,
                "clean": link_quality(tx, rx, 20)[1]}


def jam_sweep():
    """Power x bandwidth: what fraction of mesh links survive, and when the backhaul dies."""
    powers = [0, 10, 20, 30, 40, 50]
    res = {}
    for bw in (2e6, 20e6, 80e6):
        links, back = [], []
        for p in powers:
            f, b = [], []
            for seed in SEEDS:
                _, swarm, clean = setup(100, seed)
                j = Interferer(np.full(2, swarm.area_m / 2), p, bandwidth_hz=bw)
                _, _, jammed = setup(100, seed, j)
                f.append(jammed.graph.number_of_edges() / clean.graph.number_of_edges())
                b += [backhaul_loss(d.pos, jammer=j) for d in jammed.swarm.alive() if d.spec.has_backhaul]
            links.append(float(np.mean(f)))
            back.append(float(np.mean(b)))
        res[f"{bw / 1e6:g}MHz"] = {"power_dbm": powers, "links_left": links, "backhaul_loss": back}
        plt.plot(powers, links, "o-", label=f"mesh links left, {bw / 1e6:g} MHz")
        plt.plot(powers, back, "x:", label=f"backhaul loss, {bw / 1e6:g} MHz")
    plt.xlabel("jammer power (dBm)")
    plt.ylabel("fraction")
    save("jam_sweep")
    R["jam_sweep"] = res


def split_checks():
    rng = np.random.default_rng(0)
    model = ai.train(ai.full_cnn(rng), *ai.make_patches(2500, rng), rng, epochs=6)
    rows = []
    for length in (2, 3, 4, 5):
        got, est = [], []
        for seed in SEEDS:
            rngs, swarm, net = setup(60, seed)
            m = ai.make_mechanism("split", swarm, net, rngs["ai"], model=model,
                                  min_chain=length, max_chain=length)
            m.step(0)
            r = m.step(1)
            if not r.success or r.participating != length:
                continue
            compute = sum(sum(m.unit_flops[m.cuts[k]:m.cuts[k + 1]]) / swarm[n].flops_per_s
                          for k, n in enumerate(m.chain))
            sizes = [m.boundary_bytes[m.cuts[k]] for k in range(1, length)] + [m.frame_patches + ai.HEADER_BYTES]
            hops_to = list(zip(m.chain, m.chain[1:])) + [(m.chain[-1], m.chain[0])]
            air = sum(8 * s / net.graph.edges[e]["bandwidth_bps"] + 0.005
                      for s, (a, b) in zip(sizes, hops_to)
                      for e in zip(net.path(a, b), net.path(a, b)[1:]))
            got.append(r.latency_s)
            est.append(compute + air)
        rows.append({"chain": length, "runs": len(got), "simulated_s": float(np.mean(got)) if got else None,
                     "analytic_s": float(np.mean(est)) if est else None})
    R["split_latency"] = rows

    # Deliberately kill a chain member (camera, then last node) and measure the cost.
    kills = []
    for seed in range(2000, 2020):
        rngs, swarm, net = setup(60, seed)
        m = ai.make_mechanism("split", swarm, net, rngs["ai"], model=model)
        m.step(0)
        normal = m.step(1)
        if not m.chain:
            continue
        swarm.fail([m.chain[-1 if seed % 2 else 0]])
        net.update(2)
        r = m.step(2)
        kills.append((r.success, r.recovery_time_s, r.bytes - normal.bytes))
    ok = [k for k in kills if k[0]]
    R["chain_kill"] = {"trials": len(kills), "recovered": len(ok),
                       "recovery_s_min": min(k[1] for k in ok), "recovery_s_mean": float(np.mean([k[1] for k in ok])),
                       "recovery_s_max": max(k[1] for k in ok), "extra_bytes_mean": float(np.mean([k[2] for k in ok]))}

    stress = []
    for loss in (.3, .5, .7):
        before, after = [], []
        for seed in SEEDS:
            rngs, swarm, net = setup(60, seed)
            m = ai.make_mechanism("split", swarm, net, rngs["ai"], model=model)
            before += [m.step(t).success for t in range(5)]
            swarm.fail(np.random.default_rng(seed).choice(60, int(60 * loss), replace=False).tolist())
            for t in range(5, 20):
                swarm.step(1)
                net.update(t)
                after.append(m.step(t).success)
        stress.append({"loss": loss, "success_before": float(np.mean(before)), "success_after": float(np.mean(after))})
    R["split_node_loss"] = stress

    scen = {}
    for name, power in (("clean", None), ("interference_35dBm", 35)):
        ok = []
        for seed in range(2000, 2020):
            jam = None if power is None else Interferer(np.full(2, 100 * np.sqrt(60) / 2), power)
            rngs, swarm, net = setup(60, seed, jam)
            m = ai.make_mechanism("split", swarm, net, rngs["ai"], model=model)
            for t in range(20):
                swarm.step(1)
                net.update(t)
                ok.append(m.step(t).success)
        scen[name] = float(np.mean(ok))
    R["split_random_camera_success"] = scen


def data_checks():
    """Is the task trivial or leaking? Compare with brightness-only, linear and shuffled labels."""
    rng = np.random.default_rng(7)
    x, y = ai.make_patches(4000, rng)
    xt, yt = ai.make_patches(2000, rng)

    def linear(a):
        return np.c_[a.reshape(len(a), -1), np.ones(len(a))]

    w = np.linalg.lstsq(linear(x), 2 * y - 1, rcond=None)[0]
    bright, bright_t = x.mean(axis=(1, 2, 3)), xt.mean(axis=(1, 2, 3))
    cuts = np.quantile(bright, np.linspace(.01, .99, 99))
    cut = cuts[np.argmax([((bright > c) == y).mean() for c in cuts])]
    full = ai.train(ai.full_cnn(rng), x, y, rng, epochs=6)
    shuffled = ai.train(ai.full_cnn(rng), x, rng.permutation(y), rng, epochs=6)
    R["data"] = {"brightness_only": float(((bright_t > cut) == yt).mean()),
                 "linear_pixels": float(((linear(xt) @ w > 0) == yt).mean()),
                 "cnn": ai.score(full.forward(xt), yt)[0],
                 "cnn_trained_on_shuffled_labels": ai.score(shuffled.forward(xt), yt)[0]}


def ensemble_baselines():
    """Is the ensemble better than a fair single detector, not just its average member?"""
    rng = np.random.default_rng(11)
    data, models = [], []
    for _ in range(5):
        x, y = ai.make_patches(1500, rng)
        x = x + rng.normal(0, 0.15, x.shape).astype(np.float32)
        data.append((x, y))
        models.append(ai.train(ai.light_cnn(rng), x, y, rng, epochs=8))
    pooled = ai.train(ai.light_cnn(rng), np.concatenate([d[0] for d in data]),
                      np.concatenate([d[1] for d in data]), rng, epochs=8)
    xv, yv = ai.make_patches(2000, rng)
    xv = xv + rng.normal(0, 0.15, xv.shape).astype(np.float32)
    best = int(np.argmax([ai.score(mm.forward(xv), yv)[0] for mm in models]))
    rows = {"mean_member": [], "best_member": [], "ensemble": [], "one_model_pooled_data": []}
    for seed in SEEDS:
        rngs, swarm, net = setup(60, seed)
        m = ai.make_mechanism("ensemble", swarm, net, rngs["ai"], models=models)
        for _ in range(20):
            scene, y = ai.make_patches(64, rngs["ai"])
            views = m.views(scene, 4)
            logits = np.array([np.clip(models[i].forward(views[i]), -8, 8) for i in range(4)])
            acc = ((logits > 0) == (y > 0)).mean(axis=1)
            rows["mean_member"].append(acc.mean())
            rows["best_member"].append(((models[best].forward(views[0]) > 0) == (y > 0)).mean())
            rows["ensemble"].append(((logits.mean(0) > 0) == (y > 0)).mean())
            rows["one_model_pooled_data"].append(ai.score(pooled.forward(views[0]), y)[0])
    R["ensemble_baselines"] = {k: float(np.mean(val)) for k, val in rows.items()}


def federated_iid():
    curves = {}
    for iid in (True, False):
        runs = []
        for seed in range(2000, 2005):
            rngs, swarm, net = setup(60, seed)
            m = ai.make_mechanism("federated", swarm, net, rngs["ai"], iid=iid)
            runs.append([m.step(t).accuracy for t in range(60)])
        curves["iid" if iid else "non_iid"] = np.mean(runs, axis=0)
    for name, c in curves.items():
        plt.plot(c, label=name)
    plt.xlabel("round")
    plt.ylabel("global test accuracy")
    save("federated_iid")
    R["federated"] = {k: {"rounds_1_20": float(v[:20].mean()), "last_10": float(v[-10:].mean())}
                      for k, v in curves.items()}


def airtime():
    """Radio seconds demanded per 1 s step. Above 1 means a real shared channel would queue."""
    res = []
    for n in (40, 80, 120, 160, 200):
        row = {"n": n}
        for mech in ai.MECHANISMS:
            rngs, swarm, net = setup(n, 2000)
            m = ai.make_mechanism(mech, swarm, net, rngs["ai"])
            recs = [m.step(t) for t in range(15)]
            row[mech] = {"kB_per_step": float(np.mean([r.bytes for r in recs]) / 1e3),
                         "airtime_s_at_2Mbps": float(np.mean([r.bytes for r in recs]) * 8 / 2e6),
                         "latency_s": float(np.nanmean([r.latency_s for r in recs]))}
        res.append(row)
    for mech in ai.MECHANISMS:
        plt.plot([r["n"] for r in res], [r[mech]["kB_per_step"] for r in res], "o-", label=mech)
    plt.xlabel("swarm size")
    plt.ylabel("kB on air per step")
    plt.yscale("log")
    save("load_vs_size")
    R["size_sweep"] = res


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (percolation, jam_curves, jam_sweep, split_checks, data_checks, ensemble_baselines, federated_iid, airtime):
        f()
        print(f.__name__, "done", flush=True)
    (OUT / "validation.json").write_text(json.dumps(R, indent=1, default=float) + "\n")
    print(json.dumps(R, default=lambda v: float(v)))
