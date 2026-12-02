"""Allocate calibrated PE to sources under the shared-charge overlap loss."""

import numpy as np
from scipy.special import bdtr

from partition_features import limit_charge_loss


def photon_numbers(charges):
    """Most likely detected PE count, using the calibrated compound-Poisson readout."""
    from readout import observation

    obs = observation(charges)
    counts = np.empty(len(charges), dtype=int)
    for i, (begin, end) in enumerate(zip(obs.offsets[:-1], obs.offsets[1:], strict=True)):
        n = np.arange(1, end - begin + 1)
        rate = max(charges[i] / obs.gain, 1.e-12)
        counts[i] = 1 + np.argmax(obs.coefficients[begin:end] + n * np.log(rate))
    return counts


def allocate(fractions, counts):
    """Maximize expected overlap with multinomial photon assignments at fixed N."""
    after = np.empty_like(fractions)
    for n in np.unique(counts):
        where = counts == n
        p = np.clip(fractions[where], 0., 1.)
        # The kth photon assigned to a source adds P(X >= k) expected overlap,
        # where its true count X has the binomial marginal of the multinomial.
        k = np.arange(n, dtype=int)
        gains = 1. - bdtr(k, int(n), p[:, :, None])
        marginal = gains.reshape(len(p), -1)
        cutoff = np.partition(marginal, -n, axis=1)[:, -n, None, None]
        assigned = (gains > cutoff).sum(axis=2)
        ties = (gains == cutoff).sum(axis=2)
        remainder = n - assigned.sum(axis=1)
        after[where] = (assigned + ties * (remainder / ties.sum(axis=1))[:, None]) / n
    return after


def review(prediction):
    """Conserve each pulse and limit movement away from each fitted ring."""
    before = prediction["fractions"]
    if before.shape[1] < 2 or not len(before):
        return prediction, dict(applied=False)
    q = prediction["charges"]
    counts = photon_numbers(q)
    target = allocate(before, counts)
    shares = limit_charge_loss(before, target, np.minimum(q, 2.), 0.05)
    return dict(prediction, fractions=shares), dict(
        applied=True, method="expected_shared_charge", maximum_ring_charge_loss=0.05,
    )
