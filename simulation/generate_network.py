"""Build the 2x2 (four-intersection) network with netgenerate."""
import logging
import subprocess

from simulation.common import NET_FILE, sumo_binary


def generate_network() -> None:
    NET_FILE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sumo_binary("netgenerate"), "--grid", "--grid.number=2", "--grid.length=300",
        "--grid.attach-length=200", "--default.lanenumber=2", "--default.speed=13.89",
        "--default-junction-type=traffic_light", "--no-turnarounds=true",
        "-o", str(NET_FILE),
    ], check=True, capture_output=True)
    logging.info("Network written to %s", NET_FILE)
