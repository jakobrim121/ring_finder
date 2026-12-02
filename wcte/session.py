"""Fit one event in an isolated process using the current Python installation."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .counting import ANALYTIC_COUNT_METHOD


def fit_event(
    pmt_ids, charges_pe, times_ns, *, incoming_particle, event_id=0,
    pmt_id_space="wcte", survey=None, prompt_window_ns=None, clock_decimals=None,
    count_method=ANALYTIC_COUNT_METHOD, partition_method=None,
    min_track_pmts=None, track_merge_angle_deg=None,
):
    """Return fit arrays and ring count using the counting options from fit_hits."""
    with TemporaryDirectory(prefix="wcte-event-") as directory:
        source, output = Path(directory) / "digits.npz", Path(directory) / "fit"
        np.savez(source, raw_pmt_ids=pmt_ids, charges=charges_pe, times=times_ns)
        command = [
            sys.executable, "-m", "wcte", "--input", str(source), "--output", str(output),
            "--incoming-particle", incoming_particle, "--event-id", str(event_id),
            "--pmt-id-space", pmt_id_space, "--count-method", count_method,
        ]
        if min_track_pmts is not None:
            command.extend(("--min-track-pmts", str(min_track_pmts)))
        if track_merge_angle_deg is not None:
            command.extend(("--track-merge-angle-deg", str(track_merge_angle_deg)))
        if partition_method is not None:
            command.extend(("--partition-method", partition_method))
        if survey is not None:
            command.extend(("--survey", str(Path(survey).resolve(strict=True))))
        if prompt_window_ns is not None:
            command.extend(("--prompt-window-ns", *map(str, prompt_window_ns)))
        if clock_decimals is not None:
            command.extend(("--clock-decimals", str(clock_decimals)))
        environment = os.environ.copy()
        environment.pop("WCTE_SURVEY", None)
        result = subprocess.run(command, env=environment, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
        with np.load(output / "prediction.npz", allow_pickle=False) as prediction:
            fit = dict(prediction)
    return dict(fit, ring_count=fit["fractions"].shape[1] - 1)
