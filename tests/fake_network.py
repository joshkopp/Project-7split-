"""Lossless, range-limited stand-in for MeshNetwork, used by the AI tests."""
import networkx as nx
import numpy as np

from swarm_sim.entities import Drone, DroneClass, SPECS, Swarm


class Tx:
    def __init__(self, delivered, latency_s=0.0, bytes_on_air=0, energy_j=0.0, hops=0, path=()):
        self.delivered, self.latency_s, self.bytes_on_air = delivered, latency_s, bytes_on_air
        self.energy_j, self.hops, self.path = energy_j, hops, list(path)


class FakeNetwork:
    def __init__(self, swarm, range_m=1e9):
        self.swarm, self.range_m = swarm, range_m
        self.blocked = set()            # drones with no links
        self.backhaul_ok = True
        self.backhaul_calls = 0
        self.total_bytes = 0
        self.update(0.0)

    def update(self, t):
        g = self.graph = nx.Graph()
        alive = [d for d in self.swarm.alive()]
        g.add_nodes_from(d.id for d in alive)
        for i, a in enumerate(alive):
            for b in alive[i + 1:]:
                dist = float(np.linalg.norm(a.pos - b.pos))
                if dist <= self.range_m and not {a.id, b.id} & self.blocked:
                    g.add_edge(a.id, b.id, distance_m=dist, loss=0.0, latency_s=0.005,
                               bandwidth_bps=min(a.spec.bandwidth_bps, b.spec.bandwidth_bps))

    def path(self, src, dst):
        try:
            return nx.shortest_path(self.graph, src, dst)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def send(self, src, dst, nbytes):
        path = self.path(src, dst)
        if path is None or not all(self.swarm[i].alive for i in path):
            return Tx(False)
        lat = energy = 0.0
        for a, b in zip(path, path[1:]):
            lat += 0.005 + nbytes * 8 / self.graph.edges[a, b]["bandwidth_bps"]
            for node, j in ((a, self.swarm[a].spec.tx_j_per_byte), (b, self.swarm[b].spec.rx_j_per_byte)):
                self.swarm[node].consume(j * nbytes)
                energy += j * nbytes
        hops = len(path) - 1
        self.total_bytes += nbytes * hops
        return Tx(True, lat, nbytes * hops, energy, hops, path)

    def backhaul_send(self, gateway_id, nbytes):
        self.backhaul_calls += 1
        if not self.backhaul_ok:
            return Tx(False, 0.6)
        self.total_bytes += nbytes
        return Tx(True, 0.6, nbytes, 0.01, 1, [gateway_id])


def line_swarm(classes, spacing=50.0):
    """Static drones on a line, one per class name given."""
    drones = []
    for i, c in enumerate(classes):
        c = DroneClass(c)
        drones.append(Drone(i, c, np.array([i * spacing, 0.0]), np.zeros(2),
                            SPECS[c].battery_j, SPECS[c].flops_per_s))
    return Swarm(drones, spacing * len(classes))
