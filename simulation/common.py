"""Shared paths, configuration and SUMO discovery (Windows and Linux)."""
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NET_FILE = ROOT / "simulation" / "network" / "grid.net.xml"
ROUTE_DIR = ROOT / "simulation" / "routes"


def load_config() -> dict:
    return json.loads((ROOT / "config.json").read_text())


def sumo_binary(name: str) -> str:
    """Find a SUMO executable via SUMO_HOME, the eclipse-sumo package or PATH."""
    homes = [os.environ.get("SUMO_HOME")]
    try:
        import sumo
        homes.append(sumo.SUMO_HOME)
    except ImportError:
        pass
    for home in filter(None, homes):
        found = shutil.which(name, path=str(Path(home) / "bin"))
        if found:
            return found
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(f"'{name}' not found. Run 'pip install eclipse-sumo' or set SUMO_HOME.")
