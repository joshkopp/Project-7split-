"""Abstract mesh and backhaul communication model (synthetic; no real radio interfaces).

Latency and energy are modelled, not measured.
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.spatial.distance import pdist, squareform

from .entities import DroneClass, Swarm

MAX_TRIES = 3
MAX_EDGE_LOSS = 0.9          # links at or above this loss are unusable
HOP_OVERHEAD_S = 0.005       # per-attempt processing and medium access
REF_PACKET_BYTES = 1024      # mesh packet size; loss and retries apply to each packet
BACKHAUL_LATENCY_S = 0.6
BACKHAUL_RATE_BPS = 1e6
BACKHAUL_ENERGY_FACTOR = 5.0  # backhaul tx costs more per byte than mesh tx


@dataclass
class TxResult:
    delivered: bool
    latency_s: float      # time spent on air, also for failed sends
    bytes_on_air: int     # every attempt counts, including retries
    energy_j: float       # energy actually drawn from batteries
    hops: int             # links successfully crossed
    path: list[int]       # planned route; empty if there was none


class MeshNetwork:
    def __init__(self, swarm: Swarm, rng: np.random.Generator, jammer=None):
        self.swarm = swarm
        self.rng = rng
        self.jammer = jammer
        self.t = 0.0
        self.total_bytes = 0
        self.graph = nx.Graph()
        self.update(0.0)

    def update(self, t: float) -> None:
        """Rebuild the link graph from current positions and interference at time t."""
        from .jamming import link_quality

        self.t = t
        graph = nx.Graph()
        alive = self.swarm.alive()
        graph.add_nodes_from(d.id for d in alive)
        if len(alive) > 1:
            dist = squareform(pdist(np.array([d.pos for d in alive])))
            ranges = np.array([d.spec.comm_range_m for d in alive])
            in_range = np.triu(dist <= np.minimum.outer(ranges, ranges), k=1)
            for i, j in zip(*np.nonzero(in_range)):
                a, b = alive[i], alive[j]
                # A hop needs data one way and an acknowledgement back: use the worse direction.
                loss = max(
                    link_quality(x.pos, y.pos, x.spec.tx_power_dbm, t=t, jammer=self.jammer)[1]
                    for x, y in ((a, b), (b, a))
                )
                if loss < MAX_EDGE_LOSS:
                    bps = min(a.spec.bandwidth_bps, b.spec.bandwidth_bps)
                    graph.add_edge(a.id, b.id, distance_m=float(dist[i, j]), loss=float(loss),
                                   latency_s=HOP_OVERHEAD_S + 8 * REF_PACKET_BYTES / bps,
                                   bandwidth_bps=bps)
        self.graph = graph

    def _live_graph(self) -> nx.Graph:
        """The graph without drones that died or were failed since the last update."""
        return self.graph.subgraph([i for i in self.graph if self.swarm[i].alive])

    def largest_component_fraction(self) -> float:
        n_alive = len(self.swarm.alive())
        if n_alive == 0:
            return 0.0
        largest = max((len(c) for c in nx.connected_components(self._live_graph())), default=0)
        return largest / n_alive

    def path(self, src: int, dst: int) -> list[int] | None:
        graph = self._live_graph()
        if src not in graph or dst not in graph:
            return None
        try:
            # Expected time to get across a link when retrying: latency / success probability.
            return nx.dijkstra_path(graph, src, dst,
                                    weight=lambda u, v, e: e["latency_s"] / (1.0 - e["loss"]))
        except nx.NetworkXNoPath:
            return None

    def send(self, src: int, dst: int, nbytes: int) -> TxResult:
        route = self.path(src, dst)
        if route is None:
            return TxResult(False, 0.0, 0, 0.0, 0, [])
        latency, on_air, energy, hops = 0.0, 0, 0.0, 0
        for u, v in zip(route, route[1:]):
            tx, rx = self.swarm[u], self.swarm[v]
            edge = self.graph[u][v]
            latency += HOP_OVERHEAD_S
            remaining = int(nbytes)
            got_through = True
            while got_through and remaining > 0:
                size = min(remaining, REF_PACKET_BYTES)
                remaining -= size
                got_through = False
                for attempt in range(MAX_TRIES):
                    if not (tx.alive and rx.alive):
                        break
                    before = tx.energy_j + rx.energy_j
                    sent = tx.consume(size * tx.spec.tx_j_per_byte)
                    heard = sent and rx.consume(size * rx.spec.rx_j_per_byte)
                    energy += before - tx.energy_j - rx.energy_j
                    latency += (HOP_OVERHEAD_S if attempt else 0.0) + 8 * size / edge["bandwidth_bps"]
                    on_air += size
                    if heard and self.rng.random() >= edge["loss"]:
                        got_through = True
                        break
            if not got_through:
                break
            hops += 1
        self.total_bytes += on_air
        return TxResult(hops == len(route) - 1, latency, on_air, energy, hops, route)

    def backhaul_send(self, gateway_id: int, nbytes: int) -> TxResult:
        """Send from a gateway over the slow, jam-resistant backhaul."""
        from .jamming import backhaul_loss

        gateway = self.swarm[gateway_id]
        if gateway.cls != DroneClass.GATEWAY:
            raise ValueError(f"drone {gateway_id} is not a gateway")
        if not gateway.alive:
            return TxResult(False, 0.0, 0, 0.0, 0, [])
        loss = backhaul_loss(gateway.pos, t=self.t, jammer=self.jammer)
        latency, on_air, energy, delivered = 0.0, 0, 0.0, False
        for _ in range(MAX_TRIES):
            if not gateway.alive:
                break
            before = gateway.energy_j
            sent = gateway.consume(nbytes * gateway.spec.tx_j_per_byte * BACKHAUL_ENERGY_FACTOR)
            energy += before - gateway.energy_j
            latency += BACKHAUL_LATENCY_S + 8 * nbytes / BACKHAUL_RATE_BPS
            on_air += nbytes
            if sent and self.rng.random() >= loss:
                delivered = True
                break
        self.total_bytes += on_air
        return TxResult(delivered, latency, on_air, energy, int(delivered), [gateway_id])


# ------------------------------------------------------------------ high fidelity
# Nothing above this line depends on anything below it.

HIFI_MAX_TRIES = 4                # first attempt plus 3 link-layer retries, 1-8
HIFI_MAX_EDGE_LOSS = 0.5          # links with a worse mean packet loss are not used, 0.1-0.9
HIFI_BACKHAUL_PEAK_DBI = 12.0     # upward-looking terminal antenna, 5-35 dBi
HIFI_BACKHAUL_BEAM_DEG = 60.0
HIFI_BACKHAUL_K_DB = 15.0         # clear sky, little fading
DEFAULT_ALT_M = 30.0              # above ground, used when a drone has no alt_m
JAMMER_ALT_M = 2.0                # above ground, used when the jammer has no alt_m


@dataclass
class HifiTxResult(TxResult):
    queue_s: float = 0.0          # part of latency_s spent waiting for the channel
    airtime_s: float = 0.0        # channel time used, including retries and acknowledgements


class HighFidelityMesh(MeshNetwork):
    """Link budget, fading, hidden-node interference and a shared channel with limited airtime.

    Airtime is booked per transmitter and step. A transmission contends with every drone that its
    sender or receiver can hear. Waiting is the M/G/1 mean at the larger of this step's load so far
    and the previous step's. A message fails if its neighbourhood or either radio runs out of airtime,
    or if it would take longer than the step. Nothing is carried over to the next step.
    """

    def __init__(self, swarm: Swarm, rng: np.random.Generator, env=None, jammer=None,
                 params=None, dt_s: float = 1.0):
        from . import rf

        self.rf = rf
        self.env = env
        self.params = p = params or rf.RadioParams()
        self.dt_s = dt_s
        n = len(swarm)
        self._channels_hz = (p.center_hz + (np.arange(p.n_channels) - (p.n_channels - 1) / 2)
                             * p.channel_spacing_hz)
        self._shadow = None                      # (n, n) unit-variance, symmetric
        self._last_pos = None
        self._air, self._air_sq = np.zeros(n), np.zeros(n)          # per transmitter, this step
        self._prev_air, self._prev_sq = np.zeros(n), np.zeros(n)    # the step before
        self._radio_s = np.zeros(n)              # time each radio spent sending or receiving
        self._last_used = np.zeros(n)
        self.last_queue_s = 0.0
        self.step_airtime_s = 0.0
        self._tdma = rf.TdmaQueue(BACKHAUL_RATE_BPS, dt_s=dt_s)
        super().__init__(swarm, rng, jammer)

    # -------------------------------------------------------------- per step

    def begin_step(self, t: float, dt_s: float) -> None:
        """Start a step with an empty channel. The finished step's load is kept as a forecast."""
        self.t, self.dt_s = t, dt_s
        self._prev_air, self._prev_sq = self._air, self._air_sq
        self._air, self._air_sq = np.zeros_like(self._air), np.zeros_like(self._air)
        self._radio_s = np.zeros_like(self._radio_s)
        self.step_airtime_s = 0.0
        self._tdma.begin_step(dt_s)

    def update(self, t: float, dt_s: float | None = None) -> None:
        """Rebuild links at time t. dt_s defaults to the time since the last update."""
        if dt_s is None:
            dt_s = t - self.t if t > self.t else self.dt_s
        self.begin_step(t, dt_s)
        rf, p, drones = self.rf, self.params, self.swarm.drones
        n = len(drones)
        alive = np.array([d.alive for d in drones])
        pos = self._positions(drones, DEFAULT_ALT_M)
        specs = [d.spec for d in drones]
        rate = np.array([s.bandwidth_bps for s in specs])
        gain = np.array([getattr(s, "antenna_gain_dbi", p.antenna_gain_dbi) for s in specs])
        eirp = np.array([s.tx_power_dbm for s in specs]) + gain
        self._advance_shadowing(pos)

        # Received power for every ordered pair, dBm; rows send, columns receive.
        i, j = np.nonzero(np.triu(alive[:, None] & alive, k=1))
        noise = float(rf.noise_dbm(p.channel_bw_hz, p.noise_figure_db))
        dist = np.linalg.norm(pos[i] - pos[j], axis=1)
        fixed = np.full(len(i), -p.misc_loss_db) - rf.rain_loss_db(dist, self._rain(), p.center_hz)
        shadow = self._shadow[i, j]
        clear = rf.path_loss_db(pos[i], pos[j], True, p) - p.shadow_los_db * shadow
        los = np.ones(len(i), bool)
        if self.env is not None:
            # Pairs below the noise even on a clear path cannot link, so skip their terrain check.
            check = np.maximum(eirp[i] + gain[j], eirp[j] + gain[i]) + fixed - clear > noise
            los[~check] = False
            if check.any():
                los[check] = self.env.line_of_sight(pos[i[check]], pos[j[check]])
        loss_db = np.where(los, clear, rf.path_loss_db(pos[i], pos[j], False, p) - p.shadow_nlos_db * shadow)
        loss_db = np.maximum(loss_db, 0.0)
        power = np.full((n, n), -np.inf)
        power[i, j] = eirp[i] + gain[j] + fixed - loss_db
        power[j, i] = eirp[j] + gain[i] + fixed - loss_db
        mw = rf.db_to_mw(power)
        self._los = np.zeros((n, n), bool)
        self._los[i, j] = self._los[j, i] = los

        hears = power.T >= p.carrier_sense_dbm                 # hears[a, b]: a senses b
        np.fill_diagonal(hears, True)
        self._hears = hears
        beacon = 8 * (p.beacon_bytes + p.header_bytes) / rate
        self._beacon_air = alive * beacon * p.beacon_hz * dt_s
        self._beacon_sq = self._beacon_air * beacon
        self._budget_s = p.mac_efficiency * dt_s

        # Hidden transmitters: those the sender cannot hear, at last step's activity.
        active = alive * np.minimum(1.0, (self._prev_air + self._beacon_air) / dt_s)
        hidden = (~hears * active) @ mw / p.n_channels
        self._hit, jam_mw = self._jam_at(pos, gain, self._channels_hz)
        pair_rate = np.minimum.outer(rate, rate)
        gain_db = rf.despread_gain_db(pair_rate, p)
        clean_sinr = rf.sinr_db(power, noise, hidden)
        jam_sinr = rf.sinr_db(power, noise, hidden + jam_mw) if self._hit else clean_sinr
        self._clean_db, self._jam_db = clean_sinr + gain_db, jam_sinr + gain_db   # Es/N0
        self._loss_cache: dict[tuple[int, int, int], float] = {}
        self._routes: dict[int, tuple] = {}

        size = REF_PACKET_BYTES
        pair_loss = np.ones(len(i))
        for clear_path, k_db in ((True, p.rician_k_los_db), (False, None)):
            m = los == clear_path
            pair_loss[m] = np.maximum(self._exchange_loss(i[m], j[m], size, k_db),
                                      self._exchange_loss(j[m], i[m], size, k_db))
        keep = pair_loss < HIFI_MAX_EDGE_LOSS
        i, j, pair_loss, dist = i[keep], j[keep], pair_loss[keep], dist[keep]
        # Expected wait on each link from the last step's load, so routing avoids busy areas.
        load, square = self._load()
        either = hears[i] | hears[j]
        wait = self._wait(either @ load - load[i], either @ square - square[i])
        bps = pair_rate[i, j]
        latency = HOP_OVERHEAD_S + wait + self._airtime(size, bps)
        snr = np.minimum(*((1 - self._hit) * clean_sinr[a, b] + self._hit * jam_sinr[a, b]
                           for a, b in ((i, j), (j, i))))
        graph = nx.Graph()
        graph.add_nodes_from(np.flatnonzero(alive).tolist())
        graph.add_edges_from(
            (a, b, dict(distance_m=d, loss=e, latency_s=s, bandwidth_bps=r, snr_db=q))
            for a, b, d, e, s, r, q in zip(*(x.tolist() for x in (i, j, dist, pair_loss, latency, bps, snr))))
        self.graph = graph
        self._edges = (i, j, latency / (1.0 - pair_loss))
        self._snr, self._per = snr, pair_loss
        self._pos, self._gain = pos, gain

    def _positions(self, items, default_height_m: float) -> np.ndarray:
        """(M, 3) positions. alt_m is the absolute z; without it, a default height above the terrain."""
        pos = np.array([(*d.pos[:2], getattr(d, "alt_m", np.nan)) for d in items], float)
        unset = np.isnan(pos[:, 2])
        if unset.any():
            pos[unset, 2] = default_height_m
            if hasattr(self.env, "terrain_height"):
                pos[unset, 2] += self.env.terrain_height(pos[unset, :2])
        return pos

    def _rain(self) -> float:
        return float(getattr(self.env, "rain_mm_h", 0.0) or 0.0)

    def _advance_shadowing(self, pos: np.ndarray) -> None:
        """Symmetric link shadowing, correlated over the distance the two ends have moved."""
        n = len(pos)
        fresh = np.triu(self.rng.normal(size=(n, n)), k=1)
        fresh = fresh + fresh.T
        if self._shadow is None:
            self._shadow = fresh
        else:
            moved = np.linalg.norm(pos - self._last_pos, axis=1)
            keep = np.exp(-np.add.outer(moved, moved) / self.params.shadow_corr_m)
            self._shadow = keep * self._shadow + np.sqrt(1.0 - keep ** 2) * fresh
        self._last_pos = pos

    def _jam_at(self, pos: np.ndarray, rx_gain_db, centers_hz) -> tuple[float, np.ndarray]:
        """(fraction of packets hit, in-band interference in mW at each position while hit)."""
        from .jamming import hit_profile

        jam, rf, p = self.jammer, self.rf, self.params
        hit, share = hit_profile(jam, centers_hz, p.channel_bw_hz, self.t, self.dt_s)
        if not hit:
            return 0.0, np.zeros(len(pos))
        at = np.broadcast_to(self._positions([jam], JAMMER_ALT_M), pos.shape)
        los = True if self.env is None else self.env.line_of_sight(at, pos)
        rain = rf.rain_loss_db(np.linalg.norm(at - pos, axis=1), self._rain(), p.center_hz)
        level = jam.power_dbm + rx_gain_db - rf.path_loss_db(at, pos, los, p) - rain
        return hit, rf.db_to_mw(level) * share

    # -------------------------------------------------------------- link helpers

    def _exchange_loss(self, tx, rx, size: int, k_db):
        """Chance that a packet or its acknowledgement is lost, averaged over fading and hits."""
        p, rf = self.params, self.rf

        def both_arrive(es_db):
            data = rf.faded_per(es_db[tx, rx], size + p.header_bytes, k_db, p.modulation, p.coding_gain_db)
            ack = rf.faded_per(es_db[rx, tx], p.ack_bytes, k_db, p.modulation, p.coding_gain_db)
            return (1.0 - data) * (1.0 - ack)

        ok = both_arrive(self._clean_db)
        if self._hit:
            ok = (1.0 - self._hit) * ok + self._hit * both_arrive(self._jam_db)
        return 1.0 - ok

    def _packet_loss(self, tx: int, rx: int, size: int) -> float:
        key = (tx, rx, size)
        if key not in self._loss_cache:
            k_db = self.params.rician_k_los_db if self._los[tx, rx] else None
            self._loss_cache[key] = float(self._exchange_loss(tx, rx, size, k_db))
        return self._loss_cache[key]

    def _airtime(self, size: int, bps):
        return 8 * (size + self.params.header_bytes + self.params.ack_bytes) / bps

    def _load(self) -> tuple[np.ndarray, np.ndarray]:
        """Forecast airtime, and sum of squared airtimes, of each transmitter in this step."""
        return (np.maximum(self._air, self._prev_air) + self._beacon_air,
                np.maximum(self._air_sq, self._prev_sq) + self._beacon_sq)

    def _wait(self, load, square):
        """Mean M/G/1 wait per packet on one of the channels, which share the load evenly."""
        capacity = self.params.n_channels * self._budget_s
        rho = np.minimum(load / capacity, 0.95)      # the airtime budget handles overload
        return square / capacity / (2.0 * (1.0 - rho))

    # -------------------------------------------------------------- public API

    def path(self, src: int, dst: int) -> list[int] | None:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra

        if not (src in self.graph and dst in self.graph
                and self.swarm[src].alive and self.swarm[dst].alive):
            return None
        if src == dst:
            return [src]
        alive = np.array([d.alive for d in self.swarm.drones])
        cached = self._routes.get(src)
        if cached is None or not np.array_equal(cached[0], alive):
            i, j, w = self._edges
            ok = alive[i] & alive[j]
            n = len(alive)
            _, previous = dijkstra(csr_matrix((w[ok], (i[ok], j[ok])), shape=(n, n)), directed=False,
                                   indices=src, return_predecessors=True)
            cached = self._routes[src] = (alive, previous)
        route = [dst]
        while route[-1] != src:
            step = int(cached[1][route[-1]])
            if step < 0:
                return None
            route.append(step)
        return route[::-1]

    def send(self, src: int, dst: int, nbytes: int) -> HifiTxResult:
        route = self.path(src, dst)
        self.last_queue_s = 0.0
        if route is None:
            return HifiTxResult(False, 0.0, 0, 0.0, 0, [])
        out = HifiTxResult(False, 0.0, 0, 0.0, 0, route)
        for u, v in zip(route, route[1:]):
            if not self._hop(u, v, int(nbytes), out):
                break
            out.hops += 1
        out.delivered = out.hops == len(route) - 1
        self.total_bytes += out.bytes_on_air
        self.last_queue_s = out.queue_s
        return out

    def _hop(self, u: int, v: int, nbytes: int, out: HifiTxResult) -> bool:
        """Send every packet of a message over one link, adding the cost to out."""
        tx, rx = self.swarm[u], self.swarm[v]
        bps = self.graph[u][v]["bandwidth_bps"]
        near = self._hears[u] | self._hears[v]
        load, square = self._load()
        wait = float(self._wait(near @ load - load[u], near @ square - square[u]))
        capacity = self.params.n_channels * self._budget_s
        used = float(near @ (self._air + self._beacon_air))
        # A radio also has to send its own beacons; time spent hearing others' is ignored.
        radio = max(self._radio_s[u] + self._beacon_air[u], self._radio_s[v] + self._beacon_air[v])
        out.latency_s += HOP_OVERHEAD_S
        remaining = nbytes
        while remaining > 0:
            size = min(remaining, REF_PACKET_BYTES)
            remaining -= size
            air = float(self._airtime(size, bps))
            loss = self._packet_loss(u, v, size)
            for attempt in range(HIFI_MAX_TRIES):
                if not (tx.alive and rx.alive):
                    return False
                if used + air > capacity or radio + air > self._budget_s:
                    return False                     # no airtime left in this step
                if out.latency_s + wait + air > self.dt_s:
                    return False                     # would not arrive before the step ends
                on_air = size + self.params.header_bytes
                before = tx.energy_j + rx.energy_j
                sent = tx.consume(on_air * tx.spec.tx_j_per_byte)
                heard = sent and rx.consume(on_air * rx.spec.rx_j_per_byte)
                out.energy_j += before - tx.energy_j - rx.energy_j
                out.latency_s += (HOP_OVERHEAD_S if attempt else 0.0) + wait + air
                out.queue_s += wait
                out.airtime_s += air
                out.bytes_on_air += on_air
                used += air
                radio += air
                self._air[u] += air
                self._air_sq[u] += air * air
                self._radio_s[u] += air
                self._radio_s[v] += air
                self.step_airtime_s += air
                if heard and self.rng.random() >= loss:
                    break
            else:
                return False
        return True

    def backhaul_send(self, gateway_id: int, nbytes: int) -> HifiTxResult:
        """Send from a gateway over the slow TDMA backhaul. Each retry round resends lost packets."""
        gateway = self.swarm[gateway_id]
        if gateway.cls != DroneClass.GATEWAY:
            raise ValueError(f"drone {gateway_id} is not a gateway")
        self.last_queue_s = 0.0
        if not gateway.alive:
            return HifiTxResult(False, 0.0, 0, 0.0, 0, [])
        out = HifiTxResult(False, 0.0, 0, 0.0, 0, [gateway_id])
        loss = self.backhaul_packet_loss(gateway_id)
        packets = max(1, int(np.ceil(nbytes / REF_PACKET_BYTES)))
        per_packet = nbytes / packets
        for _ in range(MAX_TRIES):
            size = int(np.ceil(packets * per_packet))
            slot = self._tdma.submit(gateway_id, size, self.rng.random())
            if slot is None or not gateway.alive:
                break
            wait, air = slot
            before = gateway.energy_j
            sent = gateway.consume(size * gateway.spec.tx_j_per_byte * BACKHAUL_ENERGY_FACTOR)
            out.energy_j += before - gateway.energy_j
            out.latency_s += BACKHAUL_LATENCY_S + wait + air
            out.queue_s += wait
            out.airtime_s += air
            out.bytes_on_air += size
            packets = int(self.rng.binomial(packets, loss)) if sent else packets
            if packets == 0:
                out.delivered, out.hops = True, 1
                break
        self.total_bytes += out.bytes_on_air
        self.last_queue_s = out.queue_s
        return out

    def backhaul_packet_loss(self, gateway_id: int) -> float:
        """Fixed clear-sky margin. Interference enters through the sidelobes of an upward antenna."""
        from .jamming import BACKHAUL_SNR_DB

        rf, p = self.rf, self.params
        d = self.swarm[gateway_id]
        pos = self._positions([d], DEFAULT_ALT_M)
        noise = float(rf.noise_dbm(p.channel_bw_hz, p.noise_figure_db))
        gain = 0.0
        if self.jammer is not None:
            to_jam = self._positions([self.jammer], JAMMER_ALT_M)[0] - pos[0]
            up = to_jam[2] / max(float(np.linalg.norm(to_jam)), 1e-9)
            gain = rf.antenna_gain_dbi(np.degrees(np.arccos(np.clip(up, -1, 1))), "directional",
                                       HIFI_BACKHAUL_PEAK_DBI, HIFI_BACKHAUL_BEAM_DEG)
        hit, jam_mw = self._jam_at(pos, gain, [p.center_hz])
        spread = float(rf.despread_gain_db(BACKHAUL_RATE_BPS, p))

        def loss(interference):
            es = float(rf.sinr_db(noise + BACKHAUL_SNR_DB, noise, interference)) + spread
            return float(rf.faded_per(es, REF_PACKET_BYTES, HIFI_BACKHAUL_K_DB, p.modulation, p.coding_gain_db))

        return (1.0 - hit) * loss(0.0) + (hit * loss(float(jam_mw[0])) if hit else 0.0)

    # -------------------------------------------------------------- diagnostics

    def link_snr_db(self) -> np.ndarray:
        """SNIR in the channel bandwidth of each usable link, worse direction, averaged over hits."""
        return self._snr.copy()

    def per_values(self) -> np.ndarray:
        """Mean packet loss of each usable link for a full-size packet, before retries."""
        return self._per.copy()

    def channel_load(self) -> np.ndarray:
        """Share of the local airtime budget used so far this step, per drone (1 = full)."""
        return self._hears @ (self._air + self._beacon_air) / (self.params.n_channels * self._budget_s)
