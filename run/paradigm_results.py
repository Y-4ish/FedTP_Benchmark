from lib.benchmark_results import paradigm_sample_metrics
from lib.wape import client_mean_wape
import csv
import os
import re
import time
from statistics import mean


FIELDNAMES = [
    "run_id",
    "section",
    "method",
    "model_arg",
    "dataset",
    "feature",
    "client",
    "client_mae",
    "client_mse",
    "client_rmse",
    "client_wape",
    "mae",
    "mse",
    "rmse",
    "wape",
    "elements",
    "abs_error_sum",
    "sq_error_sum",
    "wape_numerator",
    "abs_target_sum",
    "sample_mae",
    "sample_mse",
    "sample_rmse",
    "sample_wape",
    "sample_elements",
    "seed",
]


_RUN_ID = os.environ.get("BENCHMARK_RUN_ID") or os.environ.get("FCGCN_RUN_ID") or time.strftime("%Y%m%d_%H%M%S")


def current_run_id():
    return _RUN_ID


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def display_dataset_name(dataset_name):
    if dataset_name in ("PeMS07", "PeMSD7"):
        return "PeMSD7"
    return dataset_name


def _write_rows(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_exists = os.path.exists(path)
    existing_rows = []
    if file_exists:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and reader.fieldnames != FIELDNAMES:
                existing_rows = list(reader)
                file_exists = False

    mode = "a" if file_exists else "w"
    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
            for row in existing_rows:
                writer.writerow({name: row.get(name, "") for name in FIELDNAMES})
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in FIELDNAMES})


def _baseline_dirname(method):
    name = str(method or "unknown").strip()
    name = re.sub(r'[<>:"/\\|?*\s]+', "_", name)
    return name or "unknown"


def output_paths(paradigm, method):
    custom_root = os.environ.get("BENCHMARK_OUTPUT_ROOT", "").strip()
    if custom_root:
        log_root = os.path.abspath(custom_root)
    else:
        root = project_root()
        log_root = os.path.join(root, f"{paradigm}_logs", _baseline_dirname(method))
    return (
        os.path.join(log_root, f"training_paradigm_{paradigm}_wape_raw.csv"),
        os.path.join(log_root, f"training_paradigm_{paradigm}_wape_summary.csv"),
    )


def write_raw_result(paradigm, row):
    row = dict(row)
    row.setdefault("run_id", current_run_id())
    row["dataset"] = display_dataset_name(row["dataset"])
    raw_path, _ = output_paths(paradigm, row.get("method"))
    _write_rows(raw_path, [row])


def write_summary_results(paradigm, raw_rows):
    grouped = {}
    for row in raw_rows:
        key = (
            row.get("run_id", current_run_id()),
            row["section"],
            row["method"],
            row["model_arg"],
            display_dataset_name(row["dataset"]),
            row["feature"],
            row["seed"],
        )
        grouped.setdefault(key, []).append(row)

    summary_rows = []
    for (run_id, section, method, model_arg, dataset, feature, seed), rows in grouped.items():
        sample_metrics = _sample_level_metrics(rows)
        summary_rows.append({
            "run_id": run_id,
            "section": section,
            "method": method,
            "model_arg": model_arg,
            "dataset": dataset,
            "feature": feature,
            "client": "mean" if paradigm == "local" else "global",
            "client_mae": round(mean(float(r["mae"]) for r in rows), 4),
            "client_mse": round(mean(float(r["mse"]) for r in rows), 4),
            "client_rmse": round(mean(float(r["rmse"]) for r in rows), 4),
            "client_wape": client_mean_wape(rows),
            "mae": round(mean(float(r["mae"]) for r in rows), 4),
            "mse": round(mean(float(r["mse"]) for r in rows), 4),
            "rmse": round(mean(float(r["rmse"]) for r in rows), 4),
            "wape": client_mean_wape(rows),
            "sample_mae": sample_metrics["sample_mae"],
            "sample_mse": sample_metrics["sample_mse"],
            "sample_rmse": sample_metrics["sample_rmse"],
            "sample_wape": sample_metrics["sample_wape"],
            "sample_elements": sample_metrics["sample_elements"],
            "seed": seed,
        })

    for method, rows in _group_by_method(summary_rows).items():
        _, summary_path = output_paths(paradigm, method)
        _write_rows(summary_path, rows)
    return summary_rows


def _sample_level_metrics(rows):
    return paradigm_sample_metrics(rows)


def row_sample_metrics(row):
    return paradigm_sample_metrics([row])


def _group_by_method(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row.get("method"), []).append(row)
    return grouped
