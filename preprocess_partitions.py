"""Generate deterministic client partitions for the Fed benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from lib.partitioning import (
    STRATEGIES,
    SUPPORTED_CLIENT_COUNTS,
    build_partition,
    load_partition_artifact,
    resolve_strategy,
    validate_partition_configuration,
    write_partition_artifacts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute deterministic FATE client partitions.")
    parser.add_argument("--dataset", choices=("all", *SUPPORTED_CLIENT_COUNTS), default="all")
    parser.add_argument("--strategy", choices=("all", "auto", *sorted(STRATEGIES)), default="all")
    parser.add_argument("--num-clients", type=int, help="Client count. Default: all supported counts.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing artifacts.")
    options = parser.parse_args()

    root = Path(__file__).resolve().parent
    datasets = SUPPORTED_CLIENT_COUNTS if options.dataset == "all" else (options.dataset,)
    requested_strategies = sorted(STRATEGIES) if options.strategy == "all" else (options.strategy,)
    jobs = []
    errors = []
    for dataset in datasets:
        counts = (
            sorted(SUPPORTED_CLIENT_COUNTS[dataset])
            if options.num_clients is None else (options.num_clients,)
        )
        for count in counts:
            for requested in requested_strategies:
                strategy = resolve_strategy(dataset, requested, count)
                try:
                    validate_partition_configuration(dataset, strategy, count)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue
                jobs.append((dataset, strategy, count))
    if not jobs:
        parser.error(errors[0] if errors else "No matching partition configuration.")

    for dataset, strategy, count in jobs:
        prefix = root / "partition" / strategy / f"{dataset}_flow_{count}clients_seed42"
        json_path = prefix.with_suffix(".json")
        csv_path = prefix.with_name(f"{prefix.name}_nodes.csv")
        if json_path.exists() and not options.overwrite:
            _, metadata = load_partition_artifact(dataset, strategy, count, project_root=root)
            if csv_path.exists():
                print(f"[{dataset}/{strategy}/{count}] existing partition verified", flush=True)
                continue
        else:
            _, metadata = build_partition(dataset, strategy, count, project_root=root)

        json_path, csv_path = write_partition_artifacts(
            metadata, project_root=root, overwrite=options.overwrite
        )
        print(
            f"[{dataset}/{strategy}/{count}] sizes={metadata['client_sizes']} "
            f"json={json_path} csv={csv_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
