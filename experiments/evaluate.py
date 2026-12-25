"""Run every baseline on identical traffic and save raw, summary and statistical results."""
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

from controllers.fixed_time import FixedTime
from controllers.rule_based import RuleBased
from simulation.common import ROOT, load_config
from simulation.environment import TrafficEnvironment
from simulation.generate_traffic import generate_traffic

LOWER_BETTER = ["avg_waiting_time_s", "avg_queue_veh", "avg_travel_time_s", "avg_delay_s", "avg_stops"]


def improvement(baseline: float, proposed: float, higher_is_better=False) -> float:
    if baseline == 0:
        return float("nan")
    diff = proposed - baseline if higher_is_better else baseline - proposed
    return diff / baseline * 100


def evaluate() -> None:
    cfg = load_config()
    makers = {"fixed_time": lambda: FixedTime(**cfg["fixed_time"]),
              "rule_based": lambda: RuleBased(**cfg["rule_based"])}
    rows = []
    for scenario in cfg["demand_veh_per_hour_per_entry"]:
        for seed in cfg["seeds"]:
            route = generate_traffic(scenario, seed, cfg["duration_s"])
            for name, make in makers.items():
                with TrafficEnvironment(route, seed) as env:
                    result = env.run(make(), cfg["duration_s"])
                rows.append({"scenario": scenario, "seed": seed, "controller": name, **result})
                logging.info("%s seed=%d %s wait=%.1fs", scenario, seed, name, result["avg_waiting_time_s"])

    out = ROOT / "results"
    for sub in ("csv", "graphs", "reports"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "csv" / "baseline_runs.csv", index=False)
    raw.to_json(out / "csv" / "baseline_runs.json", orient="records", indent=2)
    metrics = [c for c in raw.columns if c not in ("scenario", "seed", "controller")]
    raw.groupby(["scenario", "controller"])[metrics].agg(["mean", "std"]).to_csv(
        out / "csv" / "baseline_summary.csv")

    tests = []
    for scenario, group in raw.groupby("scenario"):
        for metric in LOWER_BETTER + ["throughput_veh"]:
            p = group.pivot(index="seed", columns="controller", values=metric)
            a, b = p["fixed_time"], p["rule_based"]
            tests.append({"scenario": scenario, "metric": metric,
                          "fixed_mean": a.mean(), "rule_mean": b.mean(),
                          "improvement_pct": improvement(a.mean(), b.mean(), metric == "throughput_veh"),
                          "paired_t_p": stats.ttest_rel(a, b).pvalue if (a - b).std() > 0 else float("nan")})
    pd.DataFrame(tests).to_csv(out / "reports" / "rule_vs_fixed.csv", index=False)

    for metric in ["avg_waiting_time_s", "avg_queue_veh", "avg_travel_time_s", "throughput_veh"]:
        g = raw.groupby(["scenario", "controller"])[metric]
        g.mean().unstack().plot.bar(yerr=g.std().unstack(), rot=0, capsize=3)
        plt.ylabel(metric)
        plt.title(f"{metric} (mean ± std, {len(cfg['seeds'])} seeds)")
        plt.tight_layout()
        plt.savefig(out / "graphs" / f"{metric}.png", dpi=150)
        plt.close()
