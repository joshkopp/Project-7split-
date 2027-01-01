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
