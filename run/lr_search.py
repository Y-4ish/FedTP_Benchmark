"""Search constant forecast learning rates using federated validation MAE."""

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
from statistics import mean, stdev
from time import perf_counter
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RATES = "1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2"
GRID_DATASETS = {"TaxiBJ", "TaxiNYC", "BikeNYC"}


def rate_list(value):
    try:
        rates = sorted({float(item) for item in value.split(",")})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("provide comma-separated learning rates") from exc
    if len(rates) < 2 or any(not math.isfinite(x) or x <= 0 for x in rates):
        raise argparse.ArgumentTypeError("provide at least two positive finite learning rates")
    return rates


def seed_list(value):
    try:
        seeds = list(dict.fromkeys(int(item) for item in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("provide comma-separated integer seeds") from exc
    if not seeds or any(seed < 0 for seed in seeds):
        raise argparse.ArgumentTypeError("seeds must be nonnegative")
    return seeds


def settings(args):
    # Use the real launcher registry so newly added baselines can share this entry point.
    cmd = [
        "bash", str(ROOT / "run_benchmark.sh"), "--model", args.model,
        "--datasets", args.datasets, "--features", args.features, "--device", args.device,
        "--num-clients", str(args.num_clients), "--python", sys.executable, "--dry-run",
    ]
    out = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    for line in out.stdout.splitlines():
        if line.startswith("[benchmark] "):
            name, dataset, feature = line.partition(": ")[0].split()[1:]
            yield (name, dataset, feature), shlex.split(line.partition(": ")[2])


def set_option(command, key, value):
    index = command.index(key)
    command[index + 1] = str(value)


def config():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="all")
    parser.add_argument("--datasets", default="PeMS04")
    parser.add_argument("--features", default="flow")
    parser.add_argument("--num-clients", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidates", type=rate_list, default=DEFAULT_RATES)
    parser.add_argument("--rounds", type=int, default=1000,
                        help="Maximum communication rounds per validation trial")
    parser.add_argument("--seeds", type=seed_list,
                        help="Confirmation seeds. Defaults to the launcher seed and the next two integers.")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--coarse-only", action="store_true", help="Run only the initial grid")
    parser.add_argument("--final-test", action="store_true",
                        help="Train again for up to 1000 rounds with the selected LR and then score the test set")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.rounds, args.num_clients, args.top) < 1:
        parser.error("--rounds, --num-clients, and --top must be positive")
    if args.coarse_only and args.final_test:
        parser.error("--final-test requires the full search")
    if GRID_DATASETS.intersection(args.datasets.split(",")) and args.features != "flow":
        parser.error("grid datasets support --features flow")
    return args


def fine_rates(rates, center):
    index = rates.index(center)
    lo = math.log(rates[max(0, index - 1)])
    hi = math.log(rates[min(len(rates) - 1, index + 1)])
    return sorted({float(f"{math.exp(lo + (hi - lo) * i / 8):.8g}") for i in range(1, 8)}
                  - set(rates))


TRIAL_FIELDS = ("stage", "lr", "seed", "status", "best_val_client_mae", "best_round", "round_budget", "last_validation_round", "elapsed_s", "trial_dir")


def run_trial(base, root, stage, rate, seed, rounds, expected_clients, final=False):
    folder = root / stage / f"lr-{rate:.10g}_seed-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop("FEDTP_LR_TRIAL_DIR", None)
    env.pop("FEDTP_LR_EXPECTED_CLIENTS", None)
    env["BENCHMARK_RUN_ID"] = f"lr-{root.parent.name}-{root.name}-{stage}-{rate:.10g}-{seed}"
    if not final:
        env["FEDTP_LR_TRIAL_DIR"] = str(folder)
        env["FEDTP_LR_EXPECTED_CLIENTS"] = str(expected_clients)
    command = list(base)
    set_option(command, "--lr", rate)
    set_option(command, "--rounds", rounds)
    set_option(command, "--seed", seed)
    set_option(command, "--result_root", folder / "results")
    command.extend(("--benchmark_lr_value", str(rate), "--data_dir", str(folder / "fate")))
    if command[command.index("--model") + 1] == "FedSTN":
        command.extend(("--fedstn_checkpoint_dir", str(folder / "checkpoints")))
    optimizer_log = folder / "console.log"
    started = perf_counter()
    with optimizer_log.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    status, best, last_round = "failed", None, ""
    if completed.returncode == 0:
        if final:
            status = "complete"
        else:
            telemetry = folder / "validation.jsonl"
            if telemetry.is_file():
                scores = [json.loads(line) for line in telemetry.read_text().splitlines()]
                valid = [row for row in scores if row["clients"] == expected_clients
                         and math.isfinite(row["client_mae"]) and row["round"] > 0]
                if valid:
                    last_round = max(item["round"] for item in valid)
                    best = min(valid, key=lambda row: (row["client_mae"], row["round"]))
                    status = "complete"
            if best is None:
                status = "missing_validation"
    row = {
        "stage": stage, "lr": rate, "seed": seed, "status": status,
        "best_val_client_mae": best["client_mae"] if best else "",
        "best_round": best["round"] if best else "", "round_budget": rounds,
        "last_validation_round": last_round, "elapsed_s": round(perf_counter() - started, 3),
        "trial_dir": str(folder),
    }
    trial_csv = root / "trials.csv"
    with trial_csv.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRIAL_FIELDS)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    print(f"[{root.name}] {stage} lr={rate:.8g} seed={seed} {status} "
          f"val_client_mae={row['best_val_client_mae']}", flush=True)
    return row


def search(base, root, args):
    seed = int(base[base.index("--seed") + 1])
    seeds = args.seeds or [seed, seed + 1, seed + 2]

    def trial(stage, value, run_seed=seed):
        return run_trial(base, root, stage, value, run_seed, args.rounds, args.num_clients)

    coarse = [trial("coarse", value) for value in args.candidates]
    successful = [row for row in coarse if row["status"] == "complete"]
    if not successful:
        raise RuntimeError("No coarse trial returned complete validation scores")
    center = min(successful, key=lambda row: row["best_val_client_mae"])["lr"]
    if args.coarse_only:
        return {"best_coarse_lr": center, "stage": "coarse"}

    refined = [trial("fine", value) for value in fine_rates(args.candidates, center)]
    ranked = sorted((row for row in coarse + refined if row["status"] == "complete"),
                    key=lambda row: row["best_val_client_mae"])
    finalists = []
    for row in ranked[:args.top]:
        confirmed = [trial("confirm", row["lr"], run_seed) for run_seed in seeds]
        if not all(item["status"] == "complete" for item in confirmed):
            continue
        scores = [item["best_val_client_mae"] for item in confirmed]
        finalists.append({
            "lr": row["lr"], "mean_val_client_mae": mean(scores),
            "std_val_client_mae": stdev(scores) if len(scores) > 1 else None, "seeds": seeds,
        })
    if not finalists:
        raise RuntimeError("No finalist completed all confirmation seeds")
    best = min(finalists, key=lambda row: (row["mean_val_client_mae"], row["std_val_client_mae"] or 0))
    result = {"stage": "complete", "selected": best, "finalists": finalists}
    (root / "selected.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.final_test:
        final = run_trial(base, root, "final", best["lr"], seed, 1000, args.num_clients, final=True)
        if final["status"] != "complete":
            raise RuntimeError("Final test experiment failed; see its console log")
    return result


def main():
    args = config()
    entries = list(settings(args))
    if not entries:
        raise SystemExit("No benchmark configurations were selected")
    for dataset in sorted({key[1] for key, _ in entries} & {"PeMS04", "TaxiBJ"}):
        subprocess.run([sys.executable, "preprocess_partitions.py", "--dataset", dataset,
                        "--strategy", "auto", "--num-clients", str(args.num_clients)],
                       cwd=ROOT, check=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (args.output or ROOT / "logs" / "lr_search" / stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"[LR search] output={output}", flush=True)
    failures = 0
    for (method, dataset, feature), command in entries:
        group = output / f"{method}_{dataset}_{feature}"
        group.mkdir()
        try:
            result = search(command, group, args)
            (group / "selected.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        except RuntimeError as exc:
            failures += 1
            print(f"[{group.name}] {exc}", file=sys.stderr, flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
