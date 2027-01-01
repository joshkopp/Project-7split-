"""Distributed inference and learning for a simulated civilian search swarm.

Task (fully synthetic): binary "is a lost hiker in this 16x16 image patch".
Mechanisms, one `step` per simulation tick:
  federated  one FedAvg round over reachable clients with non-IID local data
  split      one frame pushed through a CNN partitioned over a chain of drones
  ensemble   overlapping views of one scene fused into a collective decision

Compute time and energy are modelled from FLOP counts and DroneSpec constants;
transfer time and energy come from the network object. Nothing is wall-clock.
"""
from __future__ import annotations

from itertools import combinations, permutations
from typing import Callable, Sequence

import networkx as nx
import numpy as np

from .entities import Drone, DroneClass, StepRecord, Swarm

MECHANISMS = ("federated", "split", "ensemble")
PATCH = 16
N_TERRAINS = 4
# Per terrain: mean brightness, clutter contrast. Synthetic.
_TERRAIN = np.array([[0.25, 0.10], [0.40, 0.20], [0.55, 0.15], [0.35, 0.30]])
SENSOR_NOISE = 0.08
HEADER_BYTES = 16
NAN = float("nan")


# --------------------------------------------------------------------- data

def make_patches(n: int, rng: np.random.Generator, pos_fraction: float = 0.5,
                 terrain: int | None = None, sensor_noise: float = SENSOR_NOISE
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic patches, shape (n, 16, 16, 1), and labels in {0, 1}.

    Positives hold an upright warm blob (body + head). Most negatives hold a
    similar-brightness distractor (round or lying flat), so shape matters.
    """
    y = (rng.random(n) < pos_fraction).astype(np.float32)
    kind = rng.integers(0, N_TERRAINS, n) if terrain is None else np.full(n, terrain)
    base, clutter = _TERRAIN[kind, 0], _TERRAIN[kind, 1]
    coarse = rng.normal(size=(n, 6, 6))
    pos = np.linspace(0, 4.999, PATCH)
    i0 = pos.astype(int)
    frac = pos - i0
    interp = np.zeros((PATCH, 6))
    interp[np.arange(PATCH), i0] = 1 - frac
    interp[np.arange(PATCH), i0 + 1] = frac
    img = base[:, None, None] + clutter[:, None, None] * 0.5 * (interp @ coarse @ interp.T)

    rows, cols = np.mgrid[0:PATCH, 0:PATCH]
    cy, cx = rng.uniform(5.5, 10.5, n), rng.uniform(4, 12, n)
    strength = rng.uniform(0.25, 0.6, n)

    def blob(oy, ox, sy, sx):
        dy = (rows[None] - oy[:, None, None]) / sy[:, None, None]
        dx = (cols[None] - ox[:, None, None]) / sx[:, None, None]
        return np.exp(-(dx ** 2 + dy ** 2))

    hiker = blob(cy, cx, rng.uniform(2.6, 3.6, n), rng.uniform(1.1, 1.7, n))
    hiker = np.maximum(hiker, blob(cy - 4.0, cx, np.full(n, 1.1), np.full(n, 1.1)))
    flat = rng.random(n) < 0.5
    other = blob(cy, cx, np.where(flat, 1.3, 2.2), np.where(flat, 3.2, 2.2))
    other *= (rng.random(n) < 0.75)[:, None, None]
    img = img + strength[:, None, None] * np.where(y[:, None, None] > 0, hiker, other)
    img = img + rng.normal(0, sensor_noise, img.shape)
    return img[..., None].astype(np.float32), y


def score(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(accuracy, false positive rate)."""
    pred = logits > 0
    neg = y == 0
    fpr = float(pred[neg].mean()) if neg.any() else NAN
    return float((pred == (y > 0)).mean()), fpr


# ---------------------------------------------------------------------- CNN

def _windows(x: np.ndarray) -> np.ndarray:
    """Zero-padded 3x3 neighbourhoods, shape (N*H*W, 9*C)."""
    n, h, w, c = x.shape
    p = np.zeros((n, h + 2, w + 2, c), x.dtype)
    p[:, 1:-1, 1:-1] = x
    cols = [p[:, i:i + h, j:j + w] for i in range(3) for j in range(3)]
    return np.stack(cols, axis=3).reshape(n * h * w, 9 * c)


class TinyCNN:
    """Small CNN stored as a list of units, so it can be cut between units.

    A unit is conv3x3 + ReLU (+ 2x2 max pool), or dense (+ ReLU). The last unit
    outputs one logit.
    """

    def __init__(self, rng: np.random.Generator, channels=(8, 8, 16), pools=(1, 1, 0),
                 hidden: int = 32):
        self.params: list[list[np.ndarray]] = []
        self.pools = tuple(pools)
        self.n_conv = len(channels)
        self.unit_flops: list[int] = []    # forward pass, per patch
        self.unit_values: list[int] = []   # output activations, per patch
        size, c_in = PATCH, 1
        for c, pool in zip(channels, pools):
            self._add(rng, 9 * c_in, c)
            self.unit_flops.append(2 * 9 * c_in * c * size * size)
            size = size // 2 if pool else size
            self.unit_values.append(size * size * c)
            c_in = c
        width = size * size * c_in
        for out in (hidden, 1):
            self._add(rng, width, out)
            self.unit_flops.append(2 * width * out)
            self.unit_values.append(out)
            width = out

    def _add(self, rng, fan_in, fan_out):
        w = rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)).astype(np.float32)
        self.params.append([w, np.zeros(fan_out, np.float32)])

    @property
    def n_units(self) -> int:
        return len(self.params)

    @property
    def flops(self) -> int:
        return sum(self.unit_flops)

    def unit_weight_bytes(self, u: int) -> int:
        return 4 * sum(p.size for p in self.params[u])

    @property
    def weight_bytes(self) -> int:
        return sum(self.unit_weight_bytes(u) for u in range(self.n_units))

    def get_vector(self) -> np.ndarray:
        return np.concatenate([p.ravel() for unit in self.params for p in unit])

    def set_vector(self, v: np.ndarray) -> None:
        k = 0
        for unit in self.params:
            for i, p in enumerate(unit):
                unit[i] = v[k:k + p.size].reshape(p.shape).astype(p.dtype)
                k += p.size

    def forward(self, x: np.ndarray, start: int = 0, stop: int | None = None,
                cache: list | None = None) -> np.ndarray:
        """Run units [start, stop). Running all units returns logits, shape (N,)."""
        stop = self.n_units if stop is None else stop
        if start == 0:
            x = x - 0.4
        for u in range(start, stop):
            w, b = self.params[u]
            if u < self.n_conv:
                n, h, wd, _ = x.shape
                flat = _windows(x)
                out = np.maximum(flat @ w + b, 0).reshape(n, h, wd, -1)
                full = out
                if self.pools[u]:
                    out = out.reshape(n, h // 2, 2, wd // 2, 2, -1).max(axis=(2, 4))
                if cache is not None:
                    cache.append((x.shape, flat, full, out))
            else:
                flat = x.reshape(len(x), -1)
                out = flat @ w + b
                if u < self.n_units - 1:
                    out = np.maximum(out, 0)
                if cache is not None:
                    cache.append((x.shape, flat, out, out))
            x = out
        return x[:, 0] if stop == self.n_units else x

    def gradients(self, x: np.ndarray, y: np.ndarray) -> list[list[np.ndarray]]:
        """Gradient of mean binary cross-entropy with respect to all parameters."""
        cache: list = []
        z = self.forward(x, cache=cache)
        g = ((1 / (1 + np.exp(-np.clip(z, -30, 30))) - y) / len(y))[:, None].astype(z.dtype)
        grads: list = [None] * self.n_units
        for u in reversed(range(self.n_units)):
            shape, flat, full, out = cache[u]
            w = self.params[u][0]
            if u < self.n_conv:
                g = g.reshape(out.shape)
                if self.pools[u]:
                    up = out.repeat(2, axis=1).repeat(2, axis=2)
                    g = g.repeat(2, axis=1).repeat(2, axis=2) * (full == up)
                g = g * (full > 0)
                gf = g.reshape(-1, g.shape[-1])
                grads[u] = [flat.T @ gf, gf.sum(0)]
                if u > 0:
                    f = w.shape[1]
                    flipped = w.reshape(9, shape[-1], f)[::-1].transpose(0, 2, 1)
                    g = (_windows(g) @ flipped.reshape(9 * f, -1)).reshape(shape)
            else:
                if u < self.n_units - 1:
                    g = g.reshape(out.shape) * (out > 0)
                grads[u] = [flat.T @ g, g.sum(0)]
                g = g @ w.T
        return grads


def full_cnn(rng: np.random.Generator) -> TinyCNN:
    return TinyCNN(rng)


def light_cnn(rng: np.random.Generator) -> TinyCNN:
    return TinyCNN(rng, channels=(4, 8), pools=(1, 1), hidden=16)


def train(model: TinyCNN, x: np.ndarray, y: np.ndarray, rng: np.random.Generator,
          epochs: int = 8, lr: float = 0.01, batch: int = 64) -> TinyCNN:
    """Centralized Adam training."""
    flat = [p for unit in model.params for p in unit]
    m = [np.zeros_like(p) for p in flat]
    v = [np.zeros_like(p) for p in flat]
    k = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for s in range(0, len(x), batch):
            idx = order[s:s + batch]
            grads = [g for unit in model.gradients(x[idx], y[idx]) for g in unit]
            k += 1
            for p, g, mi, vi in zip(flat, grads, m, v):
                mi += 0.1 * (g - mi)
                vi += 0.001 * (g * g - vi)
                p -= lr * (mi / (1 - 0.9 ** k)) / (np.sqrt(vi / (1 - 0.999 ** k)) + 1e-8)
    return model


def sgd(model: TinyCNN, x: np.ndarray, y: np.ndarray, rng: np.random.Generator,
        epochs: int, lr: float, batch: int = 16) -> None:
    """Plain local SGD, as run on a federated client."""
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for s in range(0, len(x), batch):
            idx = order[s:s + batch]
            for unit, grads in zip(model.params, model.gradients(x[idx], y[idx])):
                unit[0] -= lr * grads[0]
                unit[1] -= lr * grads[1]


# ----------------------------------------------------------------- mechanism

class _Costs:
    """Running totals for one step."""

    def __init__(self):
        self.latency_s = 0.0
        self.energy_j = 0.0
        self.bytes = 0


class Mechanism:
    name = ""

    def __init__(self, swarm: Swarm, network, rng: np.random.Generator):
        self.swarm, self.network, self.rng = swarm, network, rng
        self.last_info: dict = {}   # extra diagnostics for the latest step
        # High-fidelity hooks, all unset in low fidelity.
        self.compute_model = None    # compute.ComputeModel
        self.visibility = None       # (camera ids, spot xy) -> bool mask
        self.breakdown = {"compute": 0.0, "queue": 0.0, "transmit": 0.0}   # summed over operations

    def step(self, t: float, noise_std: float = 0.0) -> StepRecord:
        raise NotImplementedError

    def _perturb(self, x: np.ndarray, noise_std: float) -> np.ndarray:
        if noise_std <= 0:
            return x
        return x + self.rng.normal(0, noise_std, x.shape).astype(np.float32)

    def _live_graph(self) -> nx.Graph:
        g = self.network.graph
        return g.subgraph([i for i in g if self.swarm[i].alive])

    def _distances(self, src: int) -> dict[int, float]:
        """Expected small-packet latency from src to every drone it can reach."""
        g = self._live_graph()
        if src not in g:
            return {}
        return nx.single_source_dijkstra_path_length(
            g, src, weight=lambda a, b, e: e.get("latency_s", 1.0) / max(1 - e.get("loss", 0.0), 0.05))

    def _send(self, src: int, dst: int, nbytes: int, cost: _Costs) -> tuple[bool, float]:
        """Mesh transfer. Failed attempts still cost energy and bytes."""
        if src == dst:
            return self.swarm[src].alive, 0.0
        if not (self.swarm[src].alive and self.swarm[dst].alive):
            return False, 0.0
        return self._book(self.network.send(src, dst, int(nbytes)), cost)

    def _book(self, tx, cost: _Costs) -> tuple[bool, float]:
        queue = getattr(tx, "queue_s", 0.0)
        if np.isfinite(tx.latency_s):
            self.breakdown["queue"] += queue
            self.breakdown["transmit"] += max(tx.latency_s - queue, 0.0)
        cost.energy_j += tx.energy_j
        cost.bytes += tx.bytes_on_air
        return tx.delivered, tx.latency_s if np.isfinite(tx.latency_s) else 0.0

    def _compute(self, drone: Drone, flops: float, cost: _Costs) -> tuple[bool, float]:
        """Charge modelled compute. False if the drone is dead or runs flat."""
        if not drone.alive:
            return False, 0.0
        if self.compute_model is None:
            seconds, joules = flops / drone.flops_per_s, flops * drone.spec.j_per_flop
        else:
            seconds, joules = self.compute_model.run(drone.id, flops)
        self.breakdown["compute"] += seconds
        cost.energy_j += min(joules, drone.energy_j)
        return drone.consume(joules), seconds


# ----------------------------------------------------------------- federated

def fedavg(vectors: Sequence[np.ndarray], n_samples: Sequence[int]) -> np.ndarray:
    """Sample-weighted average of client parameter vectors."""
    if not len(vectors):
        raise ValueError("fedavg needs at least one client")
    weights = np.asarray(n_samples, dtype=np.float64)
    return (weights / weights.sum()) @ np.stack(vectors)


class FederatedLearning(Mechanism):
    """One FedAvg round per step, aggregated in two tiers.

    Clients (camera drones) talk to their cheapest-to-reach gateway over the
    mesh. Gateways forward a partial average to one coordinator over the mesh,
    or over backhaul when the mesh is split. Without gateways a worker takes
    over as the only head. Clients are sampled from all alive camera drones and
    unreachable ones simply do not contribute.
    """
    name = "federated"

    def __init__(self, swarm, network, rng, clients_per_round: int = 12, local_epochs: int = 2,
                 lr: float = 0.3, label_alpha: float = 0.5, samples_range=(30, 120),
                 test_size: int = 600, baseline_epochs: int = 8, iid: bool = False):
        super().__init__(swarm, network, rng)
        self.clients_per_round, self.local_epochs, self.lr = clients_per_round, local_epochs, lr
        self.data: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for d in swarm.drones:
            if d.spec.has_camera:
                # Non-IID: terrain follows start quadrant, label mix is Beta-skewed.
                # iid=True is the control: balanced labels, mixed terrain.
                east, north = (d.pos > swarm.area_m / 2).astype(int)
                share = float(rng.beta(label_alpha, label_alpha))
                self.data[d.id] = make_patches(int(rng.integers(*samples_range)), rng,
                                               0.5 if iid else share,
                                               None if iid else int(east + 2 * north))
        self.test = make_patches(test_size, rng)
        self.model = light_cnn(rng)
        self.weights = self.model.get_vector()
        self.initial_weights = self.weights.copy()
        self.coordinator: int | None = None
        self.copies: dict[int, np.ndarray] = {}   # last global model each head received
        # Reference: same architecture, trained centrally on the pooled client data.
        self.central = light_cnn(rng)
        if self.data:
            x = np.concatenate([v[0] for v in self.data.values()])
            y = np.concatenate([v[1] for v in self.data.values()])
            keep = rng.permutation(len(x))[:4000]
            train(self.central, x[keep], y[keep], rng, epochs=baseline_epochs)

    def _heads(self) -> list[int]:
        gateways = [d.id for d in self.swarm.alive(DroneClass.GATEWAY)]
        if gateways:
            return gateways
        # No gateway left: the best-connected worker in the component with most clients.
        g = self._live_graph()
        workers = [d.id for d in self.swarm.alive(DroneClass.WORKER) if d.id in g]
        if not workers:
            return []
        clients_near = {i: sum(j in self.data for j in comp)
                        for comp in nx.connected_components(g) for i in comp}
        return [max(workers, key=lambda i: (clients_near[i], g.degree(i), -i))]

    def _between_heads(self, src: int, dst: int, nbytes: int, cost: _Costs) -> tuple[bool, float]:
        """Head to head: mesh first, else up and down over backhaul."""
        if src == dst:
            return self.swarm[src].alive, 0.0
        ok, lat = self._send(src, dst, nbytes, cost)
        if ok:
            return True, lat
        for g in (src, dst):
            if not (self.swarm[g].alive and self.swarm[g].spec.has_backhaul):
                return False, lat
            ok, leg = self._book(self.network.backhaul_send(g, int(nbytes)), cost)
            lat += leg
            if not ok:
                return False, lat
        return True, lat

    def step(self, t, noise_std=0.0):
        cost = _Costs()
        alive = [i for i in self.data if self.swarm[i].alive]
        k = min(self.clients_per_round, len(alive))
        selected = [int(i) for i in self.rng.choice(alive, k, replace=False)] if k else []
        groups: dict[int, list[int]] = {}
        heads = self._heads()
        for c in selected:
            dist = self._distances(c)
            near = [h for h in heads if h in dist]
            if near:
                groups.setdefault(min(near, key=lambda h: (dist[h], h)), []).append(c)

        nbytes = self.model.weight_bytes + HEADER_BYTES
        partial, counts, contributed = [], [], 0
        slowest_group = backbone_s = 0.0
        if groups:
            coord = self.coordinator
            if coord is None or not self.swarm[coord].alive:
                new = max(groups, key=lambda h: (len(groups[h]), -h))
                if coord is not None:
                    self.weights = self.copies.get(new, self.initial_weights).copy()
                coord = self.coordinator = new
            for head, members in groups.items():
                ok, lat = self._between_heads(coord, head, nbytes, cost)
                backbone_s += lat
                if not ok:
                    continue
                self.copies[head] = self.weights.copy()
                vecs, ns, radio_s, train_s = [], [], 0.0, 0.0
                for c in members:
                    ok, lat = self._send(head, c, nbytes, cost)
                    radio_s += lat           # a head's radio serves one client at a time
                    if not ok:
                        continue
                    x, y = self.data[c]
                    flops = 3 * self.model.flops * len(x) * self.local_epochs
                    ok, lat = self._compute(self.swarm[c], flops, cost)
                    train_s = max(train_s, lat)
                    if not ok:
                        continue
                    self.model.set_vector(self.weights)
                    sgd(self.model, self._perturb(x, noise_std), y, self.rng,
                        self.local_epochs, self.lr)
                    ok, lat = self._send(c, head, nbytes, cost)
                    radio_s += lat
                    if ok:
                        vecs.append(self.model.get_vector())
                        ns.append(len(x))
                slowest_group = max(slowest_group, radio_s + train_s)
                if not vecs:
                    continue
                ok, lat = self._between_heads(head, coord, nbytes, cost)
                backbone_s += lat
                if ok:
                    partial.append(fedavg(vecs, ns))
                    counts.append(sum(ns))
                    contributed += len(vecs)
        if partial:
            self.weights = fedavg(partial, counts)
        self.model.set_vector(self.weights)     # unchanged when nobody contributed
        xt = self._perturb(self.test[0], noise_std)
        acc, fpr = score(self.model.forward(xt), self.test[1])
        base, _ = score(self.central.forward(xt), self.test[1])
        self.last_info = {"selected": len(selected), "groups": groups, "samples": sum(counts)}
        return StepRecord(t, self.name, bool(partial),
                          latency_s=backbone_s + slowest_group if partial else NAN,
                          energy_j=cost.energy_j, bytes=cost.bytes, accuracy=acc,
                          false_positive_rate=fpr, participating=contributed,
                          baseline_accuracy=base)


# --------------------------------------------------------------------- split

def partition(unit_flops: Sequence[float], boundary_bytes: Sequence[float],
              budgets: Sequence[float], speeds: Sequence[float],
              transfer_s: Callable[[int, int, float], float]
              ) -> tuple[float, tuple[int, ...]] | None:
    """Best contiguous assignment of units to an ordered chain.

    Node 0 is the camera and may hold no units; every other node holds at least
    one. `boundary_bytes[u]` is the size of the input to unit u. `budgets` caps
    each node's FLOPs per frame. Returns (latency_s, cuts), where node k runs
    units [cuts[k], cuts[k+1]), or None if no assignment fits the budgets.
    """
    n_units, n_nodes = len(unit_flops), len(budgets)
    prefix = np.concatenate([[0.0], np.cumsum(unit_flops)])
    best = None
    for inner in combinations(range(n_units), n_nodes - 1):
        cuts = (0, *inner, n_units)
        work = [prefix[cuts[k + 1]] - prefix[cuts[k]] for k in range(n_nodes)]
        if any(w > b for w, b in zip(work, budgets)):
            continue
        lat = sum(w / s for w, s in zip(work, speeds))
        lat += sum(transfer_s(k, k + 1, boundary_bytes[cuts[k + 1]]) for k in range(n_nodes - 1))
        if np.isfinite(lat) and (best is None or lat < best[0]):
            best = (float(lat), cuts)
    return best


def quantize(x: np.ndarray) -> np.ndarray:
    """8-bit round trip applied to every tensor that crosses a link."""
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return x
    step = (hi - lo) / 255
    return (np.round((x - lo) / step) * step + lo).astype(np.float32)


class SplitComputing(Mechanism):
    """CNN partitioned over a chain of drones, rebuilt when a member is lost.

    Each drone offers `budget_s` seconds of its compute per frame, so a frame
    normally does not fit on one drone. A drone fast enough to run it alone is
    still split over `min_chain` members while a partner is reachable. Block weights are sent from the camera
    drone when a chain is built. A lost member costs a detection timeout, a
    replanning delay and the weight transfer; that sum, plus any earlier steps
    without a working chain, is `recovery_time_s`.
    """
    name = "split"

    def __init__(self, swarm, network, rng, frame_patches: int = 256, budget_s: float = 0.03,
                 min_chain: int = 2, max_chain: int = 3, max_candidates: int = 6, detect_timeout_s: float = 0.5,
                 replan_s: float = 0.05, max_rebuilds: int = 3, train_size: int = 2500,
                 epochs: int = 6, model: TinyCNN | None = None):
        super().__init__(swarm, network, rng)
        self.frame_patches, self.budget_s = frame_patches, budget_s
        self.budget_flops: float | None = None   # high fidelity: fixed per-drone work cap
        self.min_chain, self.max_chain = min_chain, max_chain
        self.max_candidates = max_candidates
        self.detect_timeout_s, self.replan_s = detect_timeout_s, replan_s
        self.max_rebuilds = max_rebuilds
        if model is None:
            model = train(full_cnn(rng), *make_patches(train_size, rng), rng, epochs=epochs)
        self.model = model
        self.unit_flops = [f * frame_patches for f in model.unit_flops]
        values = [PATCH * PATCH] + model.unit_values[:-1]
        self.boundary_bytes = [v * frame_patches + HEADER_BYTES for v in values]
        self.chain: list[int] | None = None
        self.cuts: tuple[int, ...] = ()
        self.planned_latency_s = NAN
        self._source = -1
        self._outage_since: float | None = None

    def _transfer_estimate(self, a: int, b: int) -> tuple[float, float]:
        """(fixed seconds, seconds per byte) for the current route a -> b.

        Edge latency_s includes one small packet, so this is slightly pessimistic.
        """
        path = self.network.path(a, b)
        if path is None:
            return float("inf"), 0.0
        fixed = per_byte = 0.0
        for e in zip(path, path[1:]):
            attr = self.network.graph.edges[e]
            fixed += attr.get("latency_s", 0.0)
            per_byte += 8 / (attr["bandwidth_bps"] * max(1 - attr.get("loss", 0.0), 0.05))
        return fixed, per_byte

    def plan(self, exclude: set[int] = frozenset()) -> bool:
        """Choose camera drone, chain and cut points with the lowest estimated latency."""
        self.chain = None
        smallest = min(self.unit_flops)
        # The camera is whichever drone is watching the scene, not the best-placed one.
        # It is drawn at random and replaced only if it dies.
        if self._source < 0 or not self.swarm[self._source].alive:
            alive_cams = [d.id for d in self.swarm.alive() if d.spec.has_camera]
            if not alive_cams:
                return False
            self._source = int(self.rng.choice(alive_cams))
        exclude = set(exclude) - {self._source}
        for cam in [self.swarm[self._source]]:
            link: dict[tuple[int, int], tuple[float, float]] = {}
            near = self._distances(cam.id)
            hosts = []
            for d in self.swarm.alive():
                if (d.id in near and d.id != cam.id and d.id not in exclude
                        and self._budget(d) >= smallest):
                    hosts.append((near[d.id] + sum(self.unit_flops) / d.flops_per_s, d.id))
            pool = [i for _, i in sorted(hosts)[:self.max_candidates]]
            for b in pool:
                link[cam.id, b] = self._transfer_estimate(cam.id, b)
            for a, b in permutations(pool, 2):
                link[a, b] = self._transfer_estimate(a, b)
            best = None
            # Shorter chains than min_chain are a last resort, tried only if nothing else fits.
            lengths = [*range(self.min_chain, self.max_chain + 1), *range(self.min_chain - 1, 0, -1)]
            for length in lengths:
                if best and length < self.min_chain:
                    break
                for rest in permutations(pool, length - 1):
                    nodes = (cam.id, *rest)
                    drones = [self.swarm[i] for i in nodes]

                    def transfer(i, j, nbytes):
                        fixed, per_byte = link[nodes[i], nodes[j]]
                        return fixed + per_byte * nbytes

                    res = partition(self.unit_flops, self.boundary_bytes,
                                    [self._budget(d) for d in drones],
                                    [d.flops_per_s for d in drones], transfer)
                    if res and (best is None or res[0] < best[0]):
                        best = (res[0], list(nodes), res[1])
            if best:
                self.planned_latency_s, self.chain, self.cuts = best
                return True
        return False

    def _budget(self, drone: Drone) -> float:
        return drone.flops_per_s * self.budget_s if self.budget_flops is None else self.budget_flops

    def _distribute(self, cost: _Costs) -> tuple[int | None, float]:
        """Send block weights to the chain. Returns (unreachable node or None, seconds)."""
        total = 0.0
        for k, node in enumerate(self.chain[1:], start=1):
            nbytes = HEADER_BYTES + sum(self.model.unit_weight_bytes(u)
                                        for u in range(self.cuts[k], self.cuts[k + 1]))
            ok, lat = self._send(self.chain[0], node, nbytes, cost)
            total += lat
            if not ok:
                return node, total
        return None, total

    def _infer(self, x: np.ndarray, cost: _Costs) -> tuple[np.ndarray | None, int | None, float]:
        """One pass through the chain. Returns (logits, failed node, seconds)."""
        elapsed, chain = 0.0, self.chain
        for k, node in enumerate(chain):
            if k:
                nbytes = self.boundary_bytes[self.cuts[k]]
                for _ in range(2):          # one end-to-end retry before giving up on a node
                    ok, lat = self._send(chain[k - 1], node, nbytes, cost)
                    elapsed += lat
                    if ok:
                        break
                if not ok:
                    lost = node if self.swarm[chain[k - 1]].alive else chain[k - 1]
                    return None, lost, elapsed
                x = quantize(x)
            work = sum(self.unit_flops[self.cuts[k]:self.cuts[k + 1]])
            ok, lat = self._compute(self.swarm[node], work, cost)
            elapsed += lat
            if not ok:
                return None, node, elapsed
            x = self.model.forward(x, self.cuts[k], self.cuts[k + 1]) if work else x
        ok, lat = self._send(chain[-1], chain[0], self.frame_patches + HEADER_BYTES, cost)
        elapsed += lat
        return (x, None, elapsed) if ok else (None, chain[-1], elapsed)

    def step(self, t, noise_std=0.0):
        cost = _Costs()
        clean, y = make_patches(self.frame_patches, self.rng)
        x = self._perturb(clean, noise_std)
        base, _ = score(self.model.forward(x), y)
        elapsed = ready_at = 0.0
        exclude: set[int] = set()
        logits, rebuilds = None, 0
        recovering = self._outage_since is not None

        while True:
            if self.chain is None:
                if rebuilds > self.max_rebuilds or not self.plan(exclude):
                    break
                rebuilds += 1
                elapsed += self.replan_s
                lost, lat = self._distribute(cost)
                elapsed += lat
                ready_at = elapsed
            else:
                lost = next((i for i in self.chain if not self.swarm[i].alive), None)
            if lost is None:
                logits, lost, lat = self._infer(x, cost)
                elapsed += lat
                if logits is not None:
                    break
            recovering = True
            exclude.add(lost)
            elapsed += self.detect_timeout_s
            self.chain = None

        self.last_info = {"rebuilds": rebuilds, "excluded": sorted(exclude),
                          "chain": list(self.chain or []), "cuts": self.cuts}
        if logits is None:
            self.chain = None
            if self._outage_since is None:
                self._outage_since = t
            return StepRecord(t, self.name, False, energy_j=cost.energy_j, bytes=cost.bytes,
                              baseline_accuracy=base)
        recovery = NAN
        if recovering:
            since = t if self._outage_since is None else self._outage_since
            recovery = (t - since) + ready_at
        self._outage_since = None
        acc, fpr = score(logits, y)
        return StepRecord(t, self.name, True, latency_s=elapsed, energy_j=cost.energy_j,
                          bytes=cost.bytes, accuracy=acc, false_positive_rate=fpr,
                          participating=len(self.chain), baseline_accuracy=base,
                          recovery_time_s=recovery)


# ------------------------------------------------------------------ ensemble

class EnsembleDetection(Mechanism):
    """Camera drones with overlapping views vote on the same scene.

    Observation noise has standard deviation `view_noise_std`, of which a
    fraction `noise_correlation` of the variance is common to all views (haze,
    lighting, occlusion). At 1.0 extra views add no new evidence and only model
    diversity helps. `baseline_accuracy` is the mean accuracy of the same voters
    working alone, on the same inputs.
    """
    name = "ensemble"

    def __init__(self, swarm, network, rng, noise_correlation: float = 0.5,
                 view_noise_std: float = 0.15, max_members: int = 7, quorum: int = 2,
                 n_models: int = 5, scene_patches: int = 64, candidate_scenes: int = 8,
                 train_size: int = 1500, epochs: int = 8,
                 models: list[TinyCNN] | None = None):
        super().__init__(swarm, network, rng)
        if not 0 <= noise_correlation <= 1:
            raise ValueError("noise_correlation must be in [0, 1]")
        self.noise_correlation, self.view_noise_std = noise_correlation, view_noise_std
        self.max_members, self.quorum = max_members, quorum
        self.scene_patches, self.candidate_scenes = scene_patches, candidate_scenes
        if models is None:
            models = []
            for _ in range(n_models):        # own initialisation and own training data
                x, y = make_patches(train_size, rng)
                x = x + rng.normal(0, view_noise_std, x.shape).astype(np.float32)
                models.append(train(light_cnn(rng), x, y, rng, epochs=epochs))
        self.models = models

    def views(self, scene: np.ndarray, n: int, noise_std: float = 0.0) -> np.ndarray:
        """n noisy views of one scene with the configured noise correlation."""
        sigma = np.hypot(self.view_noise_std, noise_std)
        rho = self.noise_correlation
        shared = self.rng.normal(size=scene.shape)
        own = self.rng.normal(size=(n, *scene.shape))
        return (scene + sigma * (np.sqrt(rho) * shared + np.sqrt(1 - rho) * own)).astype(np.float32)

    def _observers(self) -> list[int]:
        """Drones covering the best-covered of a few random scene locations."""
        cams = [d for d in self.swarm.alive() if d.spec.has_camera]
        if not cams:
            return []
        pos = np.array([d.pos for d in cams])
        rng_m = np.array([d.spec.sensor_range_m for d in cams])
        spots = self.rng.uniform(0, self.swarm.area_m, (self.candidate_scenes, 2))
        dist = np.linalg.norm(pos[None] - spots[:, None], axis=2)
        seen = dist <= rng_m
        if self.visibility is not None:     # terrain occlusion
            for k, spot in enumerate(spots):
                idx = np.nonzero(seen[k])[0]
                if len(idx):
                    seen[k, idx] = self.visibility([cams[j].id for j in idx], spot)
        s = int(np.argmax(seen.sum(axis=1)))
        order = [k for k in np.argsort(dist[s]) if seen[s, k]]
        return [cams[k].id for k in order[:self.max_members]]

    def step(self, t, noise_std=0.0):
        cost = _Costs()
        members = self._observers()
        scene, y = make_patches(self.scene_patches, self.rng)
        if not members:
            self.last_info = {"observers": 0}
            return StepRecord(t, self.name, False)
        # The observer with the most compute collects the votes.
        leader = max(members, key=lambda i: (self.swarm[i].flops_per_s, -i))
        views = self.views(scene, len(members), noise_std)
        votes, compute_s, radio_s = [], 0.0, 0.0
        for view, i in zip(views, members):
            model = self.models[i % len(self.models)]
            ok, lat = self._compute(self.swarm[i], model.flops * self.scene_patches, cost)
            compute_s = max(compute_s, lat)
            if not ok:
                continue
            ok, lat = self._send(i, leader, self.scene_patches + HEADER_BYTES, cost)
            radio_s += lat                    # votes share one receiver
            if ok:
                logit = np.clip(model.forward(view), -8, 8)
                votes.append(np.round(logit * 127 / 8) * 8 / 127)   # one signed byte each
        ok = self.swarm[leader].alive and len(votes) >= self.quorum
        self.last_info = {"observers": len(members), "leader": leader}
        if not ok:
            return StepRecord(t, self.name, False, energy_j=cost.energy_j, bytes=cost.bytes,
                              participating=len(votes))
        votes = np.array(votes)
        acc, fpr = score(votes.mean(axis=0), y)
        wrong = (votes > 0) != (y > 0)
        self.last_info["error_correlation"] = error_correlation(wrong)
        return StepRecord(t, self.name, True, latency_s=compute_s + radio_s,
                          energy_j=cost.energy_j, bytes=cost.bytes, accuracy=acc,
                          false_positive_rate=fpr, participating=len(votes),
                          baseline_accuracy=float(1 - wrong.mean()))


def error_correlation(wrong: np.ndarray) -> float:
    """Mean pairwise correlation of error indicators, shape (detectors, samples)."""
    w = wrong[wrong.std(axis=1) > 0].astype(float)
    if len(w) < 2:
        return NAN
    c = np.corrcoef(w)
    return float(c[np.triu_indices(len(w), 1)].mean())


_CLASSES = {c.name: c for c in (FederatedLearning, SplitComputing, EnsembleDetection)}


def make_mechanism(name: str, swarm: Swarm, network, rng: np.random.Generator, **options) -> Mechanism:
    """Build a mechanism by name; `options` override its constructor defaults."""
    if name not in _CLASSES:
        raise ValueError(f"unknown mechanism {name!r}, expected one of {MECHANISMS}")
    return _CLASSES[name](swarm, network, rng, **options)
