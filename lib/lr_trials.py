"""Validation telemetry and holdout isolation for learning-rate trials."""

import json
import math
import os
from pathlib import Path
from statistics import mean


def trial_directory():
    return os.environ.get("FEDTP_LR_TRIAL_DIR")


def experiment_directory():
    return os.environ.get("FEDTP_LR_RUN_DIR") or trial_directory()


def validation_trial():
    return bool(trial_directory())


def record_validation(round_number, client_maes):
    directory = trial_directory()
    if not directory:
        return
    scores = [float(value) for value in client_maes]
    expected = int(os.environ["FEDTP_LR_EXPECTED_CLIENTS"])
    if len(scores) != expected or any(not math.isfinite(value) or value < 0 for value in scores):
        raise ValueError(f"Incomplete or non-finite validation scores at round {round_number}")
    with (Path(directory) / "validation.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps({
            "round": int(round_number),
            "client_mae": mean(scores),
            "clients": len(scores),
        }, allow_nan=False) + "\n")
