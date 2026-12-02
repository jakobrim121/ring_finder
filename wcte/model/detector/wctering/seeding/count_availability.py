"""Identify multiplicities with a reconstructable optical partition."""

import numpy as np

from wcte.counting import track_counting


def available_classes(payload):
    """Only return multiplicities for which the unchanged fitter has labels."""
    # Legacy early returns keep observed support in zero_ring_support_gate,
    # while completed fits also copy it to the top level. Missing top-level
    # metadata must never be interpreted as an empty detector event.
    support = payload.get("zero_ring_support_gate") or {}
    n = int(payload.get("usable_hits", support.get("usable_hits", 0)))
    pmts = int(payload.get("usable_unique_pmts", support.get("usable_unique_pmts", 0)))
    observable = not support.get("zero_ring", False) and pmts >= track_counting.get().min_unique_pmts
    allowed = np.array([True, observable, False, False], dtype=bool)
    h12 = payload.get("full_event_hypotheses") or {}
    h3 = (payload.get("three_ring_hypothesis_test") or {}).get("full_event_hypotheses") or {}
    for k, h in [(2, h12), (3, h3)]:
        labels = np.asarray(h.get("partition_labels", []), int)
        allowed[k] = bool(n > 0 and labels.shape == (n,) and set(labels) == set(range(1, k + 1)))
    return allowed
