"""Compare order-up-to, HDPO, and PPO on the held-out test weeks.

Usage:
    uv run python src/compare.py
    uv run python src/compare.py --seeds 0 1 2 --steps 200 --ppo-steps 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data import DEV_END, RAW_DIR, TEST_END, load_data
from train import (
    TrainStats,
    cost_per_unit,
    evaluate,
    train_neural_policy,
    train_ppo_policy,
    tune_order_up_to,
)

REQUIRED_FILES = (
    "sales_history.csv",
    "prices_promos.csv",
    "skus.csv",
    "suppliers.csv",
)


def missing_raw_files(raw_dir: Path = RAW_DIR) -> list[str]:
    return [name for name in REQUIRED_FILES if not (raw_dir / name).is_file()]


def summarise(result) -> dict[str, float]:
    return {
        "lost_margin": result.lost_margin.sum().item(),
        "spoilage": result.spoilage.sum().item(),
        "holding": result.holding.sum().item(),
        "total_cost": result.cost.sum().item(),
        "demand_served": (result.sales.sum() / result.demand.sum()).item(),
        "cost_per_unit": cost_per_unit(result).item(),
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    std = tensor.std(unbiased=False).item() if len(values) > 1 else 0.0
    return tensor.mean().item(), std


def print_metric_table(rows: dict[str, list[dict[str, float]]]) -> None:
    print(
        f"\nTest weeks {DEV_END}-{TEST_END - 1}  "
        "(mean over seeds; demand served as a percentage)"
    )
    headers = ["lost margin", "spoilage", "holding", "total cost", "served"]
    print(f"{'Policy':<16}" + "".join(f"{h:>14}" for h in headers))
    for name, metrics in rows.items():
        lost, _ = mean_std([m["lost_margin"] for m in metrics])
        spoil, _ = mean_std([m["spoilage"] for m in metrics])
        hold, _ = mean_std([m["holding"] for m in metrics])
        total, total_std = mean_std([m["total_cost"] for m in metrics])
        served, _ = mean_std([m["demand_served"] for m in metrics])
        print(
            f"{name:<16}{lost:14,.0f}{spoil:14,.0f}{hold:14,.0f}"
            f"{total:14,.0f}{served:13.1%}"
        )
        if len(metrics) > 1:
            print(f"{'':<16}{'':>42}{'±' + format(total_std, ',.0f'):>14}")


def print_efficiency(name: str, stats: list[TrainStats]) -> None:
    weeks, weeks_std = mean_std([s.simulated_weeks for s in stats])
    steps, steps_std = mean_std([s.env_steps for s in stats])
    seconds, seconds_std = mean_std([s.wall_seconds for s in stats])
    best, _ = mean_std([s.best_step for s in stats])
    print(
        f"{name:<16} best step {best:6.1f}   "
        f"sim weeks {weeks:10,.0f} ± {weeks_std:,.0f}   "
        f"env steps {steps:12,.0f} ± {steps_std:,.0f}   "
        f"wall {seconds:7.1f}s ± {seconds_std:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200, help="HDPO training steps")
    parser.add_argument("--ppo-steps", type=int, default=200, help="PPO episodes")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2], help="network seeds"
    )
    parser.add_argument(
        "--data-seed", type=int, default=0, help="demand-estimation seed"
    )
    args = parser.parse_args()

    missing = missing_raw_files()
    if missing:
        raise SystemExit(
            "Cannot run the comparison: data/raw is missing "
            + ", ".join(missing)
            + ". The CSV files are not in git."
        )

    data = load_data(seed=args.data_seed)
    baseline_rows: list[dict[str, float]] = []
    hdpo_rows: list[dict[str, float]] = []
    ppo_rows: list[dict[str, float]] = []
    baseline_stats: list[TrainStats] = []
    hdpo_stats: list[TrainStats] = []
    ppo_stats: list[TrainStats] = []

    for seed in args.seeds:
        print(f"\n=== seed {seed} ===")
        torch.manual_seed(seed)
        baseline, base_stats = tune_order_up_to(data, return_stats=True)
        print("HDPO")
        neural, neural_stats = train_neural_policy(
            data, args.steps, return_stats=True
        )
        print("PPO")
        ppo_policy, ppo_train_stats = train_ppo_policy(
            data, args.ppo_steps, return_stats=True
        )

        baseline_rows.append(summarise(evaluate(baseline, data, DEV_END, TEST_END)))
        hdpo_rows.append(summarise(evaluate(neural, data, DEV_END, TEST_END)))
        ppo_rows.append(summarise(evaluate(ppo_policy, data, DEV_END, TEST_END)))
        baseline_stats.append(base_stats)
        hdpo_stats.append(neural_stats)
        ppo_stats.append(ppo_train_stats)

        for label, row in (
            ("Order-up-to", baseline_rows[-1]),
            ("Neural (HDPO)", hdpo_rows[-1]),
            ("PPO", ppo_rows[-1]),
        ):
            print(
                f"{label:<16} cost {row['total_cost']:,.0f}  "
                f"served {row['demand_served']:.1%}"
            )

    print_metric_table(
        {
            "Order-up-to": baseline_rows,
            "Neural (HDPO)": hdpo_rows,
            "PPO": ppo_rows,
        }
    )
    print("\nSample efficiency to best validation cost, and wall-clock time")
    print_efficiency("Order-up-to", baseline_stats)
    print_efficiency("Neural (HDPO)", hdpo_stats)
    print_efficiency("PPO", ppo_stats)


if __name__ == "__main__":
    main()
