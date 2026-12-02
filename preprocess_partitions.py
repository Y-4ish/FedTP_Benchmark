"""Generate all fixed partitions before running FATE baselines.

Run on the training server, where data/PeMS04/distance.csv and the normal
Python dependencies are available:

    python preprocess_partitions.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

from lib.partitioning import build_partition, write_partition_artifacts


EXPERIMENTS = {
    "PeMS04": ("metis", "louvain", "geographic", "sensorid"),
    "TaxiBJ": ("grid", "louvain", "geographic", "sensorid"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute deterministic FATE client partitions.")
    parser.add_argument("--dataset", choices=tuple(EXPERIMENTS), default="all")
    parser.add_argument("--strategy", default="all", help="One strategy or 'all'.")
    options = parser.parse_args()
    root = Path(__file__).resolve().parent
    for dataset_name, strategies in EXPERIMENTS.items():
        if options.dataset != "all" and options.dataset != dataset_name:
            continue
        for strategy in strategies:
            if options.strategy != "all" and options.strategy != strategy:
                continue
            nodes_per, metadata = build_partition(
                dataset_name=dataset_name,
                strategy=strategy,
                num_clients=4,
                seed=42,
                project_root=root,
            )
            json_path, csv_path = write_partition_artifacts(
                metadata,
                project_root=root,
                train_ratio=0.7,
                val_ratio=0.1,
                test_ratio=0.2,
                t_in=12,
                t_out=3,
            )
            print(
                f"[{dataset_name}/{strategy}] sizes={[len(group) for group in nodes_per]} "
                f"json={json_path} csv={csv_path}",
                flush=True,
            )


if __name__ == "__main__":
    main()
