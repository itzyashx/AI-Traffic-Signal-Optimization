"""Seeded Poisson traffic demand. Identical (scenario, seed) gives identical vehicles."""
import random
from pathlib import Path

import sumolib

from simulation.common import NET_FILE, ROUTE_DIR, load_config

STRAIGHT_SHARE = 0.6


def fringe_edges(net):
    """Return (entry_edges, exit_edges) on the network boundary."""
    entries, exits = [], []
    for edge in net.getEdges():
        if edge.getFromNode().getType() != "traffic_light":
            entries.append(edge)
        if edge.getToNode().getType() != "traffic_light":
            exits.append(edge)
    return sorted(entries, key=lambda e: e.getID()), sorted(exits, key=lambda e: e.getID())


def is_north_south(edge) -> bool:
    (x0, y0), (x1, y1) = edge.getFromNode().getCoord(), edge.getToNode().getCoord()
    return abs(y1 - y0) > abs(x1 - x0)


def _opposite(entry, exits):
    """The exit reached by driving straight through the grid."""
    axis = 0 if is_north_south(entry) else 1
    start = entry.getFromNode().getCoord()
    for ex in exits:
        end = ex.getToNode().getCoord()
        if (is_north_south(ex) == is_north_south(entry) and abs(end[axis] - start[axis]) < 1
                and ex.getToNode() != entry.getFromNode()):
            return ex
    raise ValueError(f"No straight exit for {entry.getID()}")


def generate_traffic(scenario: str, seed: int, duration: int) -> Path:
    demand = load_config()["demand_veh_per_hour_per_entry"][scenario]
    net = sumolib.net.readNet(str(NET_FILE))
    entries, exits = fringe_edges(net)
    rng = random.Random(seed)
    trips = []
    for entry in entries:
        rate = demand["ns" if is_north_south(entry) else "ew"] / 3600
        straight = _opposite(entry, exits)
        others = [e for e in exits if e != straight and e.getToNode() != entry.getFromNode()]
        t = rng.expovariate(rate)
        while t < duration:
            target = straight if rng.random() < STRAIGHT_SHARE else rng.choice(others)
            trips.append((t, entry.getID(), target.getID()))
            t += rng.expovariate(rate)
    ROUTE_DIR.mkdir(parents=True, exist_ok=True)
    path = ROUTE_DIR / f"{scenario}_seed{seed}.rou.xml"
    lines = [f'  <trip id="v{i}" depart="{t:.2f}" from="{a}" to="{b}" departLane="best" departSpeed="max"/>'
             for i, (t, a, b) in enumerate(sorted(trips))]
    path.write_text("<routes>\n" + "\n".join(lines) + "\n</routes>\n")
    return path
