"""Explore an additional optical source after fitting a single starting cone."""

from math import log


def count_scores(trials, nhit):
    """Penalize the profiled optical charge and prompt-time likelihood by its dimension."""
    costs = [float("-inf")] * 4
    for trial in trials:
        # The optical comparisons in the beam-history search weight the prompt
        # clock term by 0.35, accounting for shared time and charge evidence.
        charge = sum(trial["q"])
        joint = sum(trial["j"])
        cost = 2. * (charge + 0.35 * (joint - charge)) - log(max(nhit, 2)) * trial["d"]
        k = trial["k"]
        costs[k] = max(costs[k], cost)
    return costs


def reconstruct_forward(raw, event_id, particle, reconstruct):
    from source_competition import study

    context = {}
    inputs = dict(raw, count_method="conditioned", initial_hypothesis=1, optical_context=context)
    result = reconstruct(inputs, event_id, particle)
    count = result[0]["fractions"].shape[1] - 1
    report = dict(initial_count=count, initial_hypothesis=1)
    if count == 2 and 3 in context["bank"]:
        event = context["event"]
        trials = study(event, particle, context["bank"])
        scores = count_scores(trials, len(event.pmt_ids))
        report["optical_scores"] = [v if v != float("-inf") else None for v in scores]
        if scores[3] > max(scores[:3]):
            extra = reconstruct(dict(inputs, initial_hypothesis=3), event_id, particle)
            extra_count = extra[0]["fractions"].shape[1] - 1
            report["third_hypothesis_count"] = extra_count
            if extra_count >= 3:
                result = extra
    result[2]["forward_search"] = report
    return result
