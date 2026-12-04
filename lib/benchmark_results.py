"""Completeness checks for federated benchmark CSV results."""

import csv
import math
import os
import tempfile
from pathlib import Path
from statistics import mean

from lib.wape import pooled_wape


NA = "N/A"
METRICS = ("MAE", "MSE", "RMSE", "WAPE")
SAMPLE_FIELDS = [f"Sample_{metric}" for metric in METRICS] + ["Sample_Elements"]
SUMMARY_FIELDS = (
    ["Model", "Dataset", "Feature", "Clients"]
    + [f"Client_{metric}" for metric in METRICS]
    + [f"Client_Mean_{metric}" for metric in METRICS]
    + SAMPLE_FIELDS
    + ["Run_ID", "Expected_Clients", "Client_Status", "Sample_MAE_Status",
       "Missing_Client_IDs", "Unexpected_Client_IDs"]
)


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _count(value):
    value = _number(value)
    return int(value) if value is not None and value.is_integer() else None


def _encoded_ids(ids):
    return ",".join(str(value) for value in sorted(ids))


def _sum_if_complete(values):
    return sum(values) if values and all(value is not None for value in values) else None


def sample_metrics_from_rows(rows):
    """Aggregate only metrics with the required statistics from every row."""
    result = dict.fromkeys(SAMPLE_FIELDS, NA)
    result["Sample_WAPE"] = pooled_wape(
        rows, numerator_key="Acc_WAPENumerator", target_key="Acc_AbsTargetSum",
    )
    counts = [_count(row.get("Acc_Elements")) for row in rows]
    if not counts or any(count is None or count <= 0 for count in counts):
        return result

    total = sum(counts)
    result["Sample_Elements"] = total
    absolute = _sum_if_complete([_number(row.get("Acc_AbsErrorSum")) for row in rows])
    squared = _sum_if_complete([_number(row.get("Acc_SqErrorSum")) for row in rows])
    if absolute is not None:
        result["Sample_MAE"] = round(absolute / total, 4)
    if squared is not None:
        result["Sample_MSE"] = round(squared / total, 4)
        result["Sample_RMSE"] = round(math.sqrt(squared / total), 4)

    return result


def paradigm_sample_metrics(rows):
    """Use the federated completeness rules for Local and Global CSVs."""
    stats = [{
        "Acc_Elements": row.get("elements"),
        "Acc_AbsErrorSum": row.get("abs_error_sum"),
        "Acc_SqErrorSum": row.get("sq_error_sum"),
        "Acc_WAPENumerator": row.get("wape_numerator"),
        "Acc_AbsTargetSum": row.get("abs_target_sum"),
    } for row in rows]
    return {key.lower(): value for key, value in sample_metrics_from_rows(stats).items()}


def write_benchmark_sample_summary(raw_path):
    raw_path = Path(raw_path)
    if not raw_path.is_file():
        return
    groups = {}
    with raw_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            name = row.get("Dataset_Client") or ""
            dataset, separator, suffix = name.rpartition("_client")
            if not separator or not suffix.isdecimal():
                continue
            key = (row.get("Run_ID") or "legacy", row.get("Model", ""), dataset, row.get("Feature", ""))
            groups.setdefault(key, []).append(row)

    summary = []
    for (run_id, model, dataset, feature), records in groups.items():
        # If a worker retries a write, its latest row replaces the earlier one.
        latest = {int(row["Dataset_Client"].rsplit("_client", 1)[1]): row for row in records}
        rows = list(latest.values())
        received = set(latest)
        rosters = {row["Expected_Client_IDs"].strip() for row in records
                   if row.get("Expected_Client_IDs") and row["Expected_Client_IDs"].strip()}
        expected = set()
        missing = unexpected = set()
        if len(rosters) > 1:
            status = "conflicting_client_rosters"
        elif not rosters:
            status = "expected_clients_unknown"
        else:
            expected = {int(value) for value in next(iter(rosters)).split(",") if value.isdecimal()}
            if not expected or _encoded_ids(expected) not in rosters:
                status = "invalid_client_roster"
            else:
                missing = expected - received
                unexpected = received - expected
                status = "incomplete_clients" if missing or unexpected else "complete"

        # Existing CSVs lack a roster. Retain their identifiable runs for reference,
        # while explicitly marking that the completeness cannot be verified.
        reportable = status == "complete" or (status == "expected_clients_unknown" and run_id != "legacy")
        metrics = {}
        for metric in METRICS:
            values = [_number(row.get(f"Acc_{metric}")) for row in rows]
            value = round(mean(values), 4) if reportable and all(v is not None for v in values) else NA
            metrics[f"Client_{metric}"] = metrics[f"Client_Mean_{metric}"] = value
        if status == "complete" and metrics["Client_MAE"] == NA:
            status = "missing_client_mae"

        sample = sample_metrics_from_rows(rows) if reportable else dict.fromkeys(SAMPLE_FIELDS, NA)
        if not reportable:
            sample_status = "client_results_incomplete"
        elif sample["Sample_MAE"] == NA:
            sample_status = "missing_statistics"
        else:
            sample_status = "available"

        summary.append({
            "Model": model, "Dataset": dataset, "Feature": feature, "Run_ID": run_id,
            "Clients": len(received), "Expected_Clients": len(expected) if expected else NA,
            "Client_Status": status, "Sample_MAE_Status": sample_status,
            "Missing_Client_IDs": _encoded_ids(missing),
            "Unexpected_Client_IDs": _encoded_ids(unexpected),
            **metrics, **sample,
        })

    output = raw_path.with_name(f"{raw_path.stem}_summary.csv")
    # Publish a complete file so a reader never sees a half-written summary.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(summary)
            stream.close()
            temporary.chmod(output.stat().st_mode & 0o777 if output.exists() else 0o644)
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
