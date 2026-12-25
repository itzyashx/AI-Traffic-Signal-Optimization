import pytest

from controllers.safety_controller import SafetyController
from experiments.evaluate import improvement
from simulation.common import NET_FILE
from simulation.environment import TrafficEnvironment
from simulation.generate_network import generate_network
from simulation.generate_traffic import generate_traffic


def test_min_green_and_clearance():
    s = SafetyController(["Gr", "rG"], min_green=3, max_green=8, yellow=2, all_red=1)
    states = [s.step(True) for _ in range(9)]
    assert states == ["Gr"] * 3 + ["yr"] * 2 + ["rr"] + ["rG"] * 3


def test_max_green_forces_switch():
    s = SafetyController(["Gr", "rG"], min_green=2, max_green=4, yellow=1, all_red=1)
    assert [s.step(False) for _ in range(5)] == ["Gr"] * 4 + ["yr"]


def test_improvement_direction():
    assert improvement(100, 80) == 20
    assert improvement(100, 120, higher_is_better=True) == 20


def test_traffic_is_reproducible_and_runs():
    if not NET_FILE.exists():
        generate_network()
    first = generate_traffic("low", 7, 60).read_text()
    route = generate_traffic("low", 7, 60)
    assert route.read_text() == first
    with TrafficEnvironment(route, 7) as env:
        assert len(env.signals) == 4
        from controllers.fixed_time import FixedTime
        assert env.run(FixedTime(), 60)["vehicle_count"] > 0
