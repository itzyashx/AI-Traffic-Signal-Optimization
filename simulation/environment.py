"""TraCI wrapper around the four-intersection digital twin."""
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import mean

import sumolib
import traci

from controllers.safety_controller import SafetyController
from simulation.common import NET_FILE, load_config, sumo_binary
from simulation.generate_traffic import is_north_south


class TrafficEnvironment:
    def __init__(self, route_file: Path, seed: int, gui: bool = False):
        self.route_file, self.seed, self.gui = route_file, seed, gui
        self.net = sumolib.net.readNet(str(NET_FILE))
        self.signal_cfg = load_config()["signal"]

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tripinfo = Path(self.tmp.name) / "tripinfo.xml"
        traci.start([
            sumo_binary("sumo-gui" if self.gui else "sumo"),
            "-n", str(NET_FILE), "-r", str(self.route_file), "--seed", str(self.seed),
            "--tripinfo-output", str(self.tripinfo), "--tripinfo-output.write-unfinished",
            "--time-to-teleport", "-1", "--no-step-log", "--no-warnings",
        ] + (["--start"] if self.gui else []))
        self.signals, self.lanes = {}, {}
        for tls in traci.trafficlight.getIDList():
            links = traci.trafficlight.getControlledLinks(tls)
            incoming = [self.net.getLane(link[0][0]) for link in links]
            greens = []
            for want_ns in (True, False):
                state = ""
                for lane, link in zip(incoming, links):
                    if is_north_south(lane.getEdge()) != want_ns:
                        state += "r"
                    else:  # left turns are permissive (g): they must yield
                        conn = next(c for c in lane.getOutgoing() if c.getToLane().getID() == link[0][1])
                        state += "g" if conn.getDirection() in ("l", "L") else "G"
                greens.append(state)
            self.signals[tls] = SafetyController(greens, **self.signal_cfg)
            self.lanes[tls] = [sorted({l.getID() for l in incoming if is_north_south(l.getEdge()) == ns})
                               for ns in (True, False)]
        return self

    def queues(self, tls):
        """Halted vehicles per phase group (simulator ground truth, not camera estimates)."""
        return [sum(traci.lane.getLastStepHaltingNumber(l) for l in group) for group in self.lanes[tls]]

    def step(self, controller):
        for tls, signal in self.signals.items():
            q = self.queues(tls)
            want = controller.request_switch(signal.elapsed, q[signal.phase], q[1 - signal.phase])
            traci.trafficlight.setRedYellowGreenState(tls, signal.step(want))
        traci.simulationStep()

    def run(self, controller, duration: int) -> dict:
        queue_samples, arrived = [], 0
        for _ in range(duration):
            self.step(controller)
            arrived += traci.simulation.getArrivedNumber()
            queue_samples.append(mean(sum(self.queues(t)) for t in self.signals))
        backlog = len(traci.simulation.getPendingVehicles())
        if self.gui:
            input("Simulation finished. Press Enter to close SUMO...")
        traci.close()  # flushes tripinfo
        trips = ET.parse(self.tripinfo).getroot().findall("tripinfo")

        def avg(key):
            return mean(float(t.get(key)) for t in trips) if trips else 0.0

        return {
            "avg_waiting_time_s": avg("waitingTime"),
            "avg_queue_veh": mean(queue_samples),
            "avg_travel_time_s": avg("duration"),
            "avg_delay_s": avg("timeLoss"),
            "avg_stops": avg("waitingCount"),
            "avg_insertion_delay_s": avg("departDelay"),
            "throughput_veh": arrived,
            "vehicle_count": len(trips),
            "not_inserted_veh": backlog,
        }

    def __exit__(self, *exc):
        if traci.isLoaded():
            traci.close()
        self.tmp.cleanup()
