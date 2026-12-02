"""In-memory fitting of a single event's aligned detector digit arrays."""

from contextlib import nullcontext

from .counting import DEFAULT_TRACK_COUNTING, TrackCounting, use_track_counting
from .engine import initialize
from .pipeline import reconstruct


PARTICLES = ("pion", "proton", "muon")
COUNT_METHODS = (
    "analytic_track_evidence", "analytic_forward", "trained", "analytic_seed",
    "analytic_proposal", "physical_reviews", "analytic_reviews", "analytic_connected",
    "certified", "certified_single", "analytic",
)
PARTITION_METHODS = ("trained", "analytic")
PMT_ID_SPACES = ("wcte", "wcsim")

ANALYTIC_PARTITION_DEFAULTS = (
    "analytic_track_evidence", "analytic_forward", "analytic", "analytic_connected",
    "analytic_reviews", "physical_reviews", "certified", "certified_single",
)


def resolve_partition_method(count_method, partition_method):
    if count_method not in COUNT_METHODS:
        raise ValueError(f"Unknown count method {count_method!r}")
    if partition_method is None:
        return "analytic" if count_method in ANALYTIC_PARTITION_DEFAULTS else "trained"
    if partition_method not in PARTITION_METHODS:
        raise ValueError(f"Unknown partition method {partition_method!r}")
    if count_method == "analytic_track_evidence" and partition_method != "analytic":
        raise ValueError("analytic_track_evidence requires the analytic partition")
    return partition_method


def fit_hits(
    pmt_ids, charges_pe, times_ns, *, incoming_particle, event_id=0,
    pmt_id_space="wcte", prompt_window_ns=None, clock_decimals=None,
    count_method="trained", partition_method=None,
    min_track_pmts=DEFAULT_TRACK_COUNTING.min_track_pmts,
    track_merge_angle_deg=DEFAULT_TRACK_COUNTING.track_merge_angle_deg,
):
    """Return the prediction, optical hypotheses, and review diagnostics.

    Pass PMT IDs as 100*slot + zero-based position for WCTE, or zero-based
    tube IDs for WCSim. Use PE and ns. The default window is located around
    the prompt peak. A supplied [low, high) window is used as-is by the
    timing likelihood. No event selection is performed.

    min_track_pmts sets the support floor in optical, charged-track and
    timed ring decisions. The two-cone seed still needs ten assigned PMTs
    per cone. track_merge_angle_deg sets the largest turn counted as one
    ring along a fitted trajectory. Nearby optical cones use the same cut.
    Likelihood comparisons still decide whether an eligible ring is supported.

    Use count_method="analytic_track_evidence" for the analytic ring finder.
    It fits count and charge sharing together and requires the analytic partition.
    The default count_method="trained" selects the released fitter.
    """
    if incoming_particle not in PARTICLES:
        raise ValueError(f"Unsupported incoming particle {incoming_particle!r}")
    if pmt_id_space not in PMT_ID_SPACES:
        raise ValueError(f"Unsupported PMT ID space {pmt_id_space!r}")
    partition_method = resolve_partition_method(count_method, partition_method)
    counting = TrackCounting(min_track_pmts, track_merge_angle_deg)
    initialize()
    import numpy as np

    ids = np.asarray(pmt_ids)
    if ids.shape == (0,):
        ids = ids.astype(np.int64)
    raw = dict(raw_pmt_ids=ids, charges=charges_pe, times=times_ns,
               pmt_id_space=pmt_id_space, prompt_window_ns=prompt_window_ns,
               clock_decimals=clock_decimals, count_method=count_method,
               partition_method=partition_method, incoming_particle=incoming_particle)
    optics = nullcontext()
    if incoming_particle in ("pion", "proton"):
        from native_optics import enabled

        optics = enabled()
    with optics as acceleration, use_track_counting(counting):
        prediction, detail, comparison = reconstruct(raw, event_id, incoming_particle)
    if acceleration is not None:
        comparison["native_optics"] = acceleration
    if count_method != "trained":
        comparison["count_method"] = count_method
    if partition_method != "trained":
        comparison["partition_method"] = partition_method
    if counting != DEFAULT_TRACK_COUNTING:
        comparison["track_counting"] = dict(
            min_track_pmts=counting.min_track_pmts,
            track_merge_angle_deg=counting.track_merge_angle_deg,
        )

    # Column zero is background, and each pulse's measured charge is conserved.
    fractions = prediction["fractions"]
    if not np.isfinite(fractions).all() or np.min(fractions, initial=0.0) < -1e-12:
        raise ArithmeticError("Invalid fitted charge shares")
    np.testing.assert_allclose(fractions.sum(1), 1.0, atol=1e-10, rtol=0.0)
    return dict(prediction, hard_labels=fractions.argmax(1),
                shared_charge_pe=prediction["charges"][:, None] * fractions), detail, comparison
