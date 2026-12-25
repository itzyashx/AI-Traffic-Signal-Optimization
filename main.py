"""python main.py evaluate | python main.py gui --scenario uneven --controller rule_based"""
import argparse
import logging

from controllers.fixed_time import FixedTime
from controllers.rule_based import RuleBased
from simulation.common import NET_FILE, load_config
from simulation.environment import TrafficEnvironment
from simulation.generate_network import generate_network
from simulation.generate_traffic import generate_traffic


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["evaluate", "gui"])
    parser.add_argument("--scenario", default="medium", choices=["low", "medium", "high", "uneven"])
    parser.add_argument("--controller", default="fixed_time", choices=["fixed_time", "rule_based"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if not NET_FILE.exists():
            generate_network()
        if args.command == "evaluate":
            from experiments.evaluate import evaluate
            evaluate()
        else:
            cfg = load_config()
            route = generate_traffic(args.scenario, 1, cfg["duration_s"])
            cls = FixedTime if args.controller == "fixed_time" else RuleBased
            with TrafficEnvironment(route, 1, gui=True) as env:
                logging.info(env.run(cls(**cfg[args.controller]), cfg["duration_s"]))
    except RuntimeError as err:
        raise SystemExit(f"Error: {err}")


if __name__ == "__main__":
    main()
