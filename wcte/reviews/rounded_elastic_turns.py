"""Compare two resolved jumps with continuous curvature over the same beam interval."""

import numpy as np

from geometry import hardware_margin
from light_competition import Template
from charge_starts import weighted_quantile
from physical_pulse import wavefront
from simultaneous_turns import nuisance, point
from source import trajectory
from value_only_receiver import receiver_values
from wcte.counting import track_counting


PMT_FACE_RADIUS_MM = 51.
LOCAL_LIKELIHOOD_LIMIT = 2.71


def arcs(x, spread, strength=1.):
    """Round both junctions, keeping a continuous tangent and the public local turn limit."""
    pieces = np.asarray(x[3:-2]).reshape(3, 9)
    axes = pieces[:, :3].copy()
    lengths = pieces[:, 6] * pieces[:, 7]
    # One additional seed can approach the straight path along the same measured plane.
    axes[1] = (1. - strength) * (axes[0] + axes[2]) / 2. + strength * axes[1]
    axes[1] /= np.linalg.norm(axes[1])
    link = np.clip((axes[:-1] * axes[1:]).sum(1), -1., 1.)
    angles = np.arccos(link)
    # At every position the local change of tangent is at most the configured
    # angle per centimetre, including any window straddling two subintervals.
    smooth_length = np.maximum(.0005, .010 * spread * angles / track_counting.get().merge_angle_rad)
    shifts = .5 * smooth_length
    remaining = lengths - np.r_[shifts[0], shifts.sum(), shifts[1]]
    if np.any(remaining <= 0.):
        return []
    bends = (axes[1:] - link[:, None] * axes[:-1]) * (angles / np.maximum(1.e-12, np.sin(angles)))[:, None]
    legs = [(remaining[0], axes[0], np.zeros(3)), (smooth_length[0], axes[0], bends[0]),
            (remaining[1], axes[1], np.zeros(3)), (smooth_length[1], axes[1], bends[1]),
            (remaining[2], axes[2], np.zeros(3))]
    position = x[:3]
    ran = pieces[0, 6]
    output = []
    for length, direction, bend in legs:
        if ran < length:
            return []
        path = np.r_[position, direction, bend, ran, length / ran, pieces[0, 8]]
        if hardware_margin(path) <= 1.e-6:
            return []
        output.append(path)
        position = trajectory(path, np.ones(1))[0][0] * .001
        ran -= length
    return output


def fit(choice, sharp, spread, strength):
    parts, x = sharp['_transport']
    particle = parts[0]
    paths = arcs(x, spread, strength)
    if not paths:
        return None
    m = choice.model
    other = nuisance(sharp)
    if other is None:
        return None
    soft, soft_time, soft_tg, soft_ag, limits, _, detached, old_shapes = other
    if detached:
        return None
    rates, times = [], []
    elapsed = 0.
    for p in paths:
        lo = receiver_values(m.pos, m.normals, p, 8, particle)
        hi = receiver_values(m.pos, m.normals, p, 16, particle)
        exposure = np.exp(x[-2]) * 1000. * p[9] * p[10]
        if np.abs(lo - hi).sum() * exposure > .12:
            return None
        phase, _, flight = wavefront(m.pos, m.normals, p, particle, order=6)
        rates.extend(hi * exposure)
        times.extend(phase + elapsed)
        elapsed += flight
    # Draw a single counted group from all continuous above-margin intervals.
    n = len(rates)
    group = tuple(range(1, n + 1, 2))
    fields = np.column_stack([sharp['_rates'][:, 0], *rates, soft])
    luminosity = fields.sum(0)
    shapes = fields.T / np.maximum(1.e-300, luminosity[:, None])
    shapes[n + 1:] = old_shapes
    template = Template('continuous_elastic_excursion', shapes, np.column_stack([*times, soft_time]),
                        luminosity, (group,), np.r_[np.zeros(n, dtype=int), 1 + soft_tg],
                        sharp['dimension'], limits,
                        np.r_[0, np.ones(n, dtype=int), 2 + soft_ag])
    result = choice.fit(template, iterations=24)
    if result is not None and result['count'] == 1:
        result.update(_kept=(group,), particles=(particle,) * len(paths), continuous_paths=np.asarray(paths))
        return result
    return None


def ambiguous_turns(choice, sharp):
    from chain_sources import paths

    x = sharp['_transport'][1]
    legs = [path for path, _ in paths(x[:-2])]
    axes = np.stack([p[3:6] for p in legs])
    cosine = np.einsum('ij,ij->i', axes[:-1], axes[1:])
    turns = np.arccos(np.clip(cosine, -1., 1.))
    # The photocathode subtends a finite angle at the source. Use the typical
    # measured receiver of the middle segment to nominate near-cut double turns.
    middle = trajectory(legs[1], np.array([.5]))[0][0]
    receiver_distance = np.linalg.norm(choice.event.pmt_positions_mm - middle, axis=1)
    weights = choice.q * sharp['fractions']['prompt'][:, 2]
    distance = weighted_quantile(receiver_distance, weights, [.50])[0]
    scale = np.arctan2(PMT_FACE_RADIUS_MM, distance)
    rules = track_counting.get()
    resolution = rules.merge_angle_rad + scale
    if np.max(turns) <= resolution:
        return True
    # A short excursion that returns to the incoming direction can be
    # unresolved as a whole even if only one of its junctions is near the
    # angular limit. The continuous path must still explain the same light.
    return np.min(turns) <= resolution and axes[0] @ axes[2] >= rules.merge_cosine


def short_return(sharp):
    """Identify a short excursion between two aligned sections of one track."""
    transport = sharp.get('_transport')
    template = sharp.get('_template')
    if (transport is None or template is None or len(transport[0]) != 3 or len(set(transport[0])) != 1
            or len(transport[1]) != 32 or tuple(sharp.get('_kept', template.core_groups)) != ((1,), (3,), (5,))):
        return False
    sections = np.asarray(transport[1][3:-2]).reshape(3, 9)
    axis = sections[:, :3]
    distance = sections[:, 6] * sections[:, 7]
    return bool(axis[0] @ axis[2] >= track_counting.get().merge_cosine
                and distance[1] <= .35*min(distance[0], distance[2]))


def supported_return(choice, sharp):
    """Pool a short return if its middle has little independently assigned light."""
    from photon_partition import photon_numbers

    template = sharp['_template']
    if len(template.amplitudes) >= 63 or not short_return(sharp):
        return sharp
    before, middle, after = sharp['fractions']['prompt'][:,1:].T
    independent = np.maximum(0., middle-np.maximum(before,after))
    charge = choice.model.q
    photons = photon_numbers(charge)
    probability = -np.expm1(photons*np.log1p(-np.clip(independent, 0., 1.-1.e-14)))
    measured = sharp['neighborhoods'][1]['gate_pmt_support']
    # Preserve a middle section when it supplies a majority of its measured
    # support independently or when it contributes enough independent charge.
    if probability.sum() >= min(choice.minimum, .5*measured) or np.minimum(charge, 2.) @ independent >= choice.minimum:
        return sharp
    return pool_return(choice, sharp)


def pool_return(choice, sharp):
    from shared_residual_ring import combine

    groups = list(sharp.get('_kept', sharp['_template'].core_groups))
    joined = combine(choice, sharp, groups, 0, 2, '')
    return combine(choice, joined, groups, 0, 1, 'one_beam_')


def confirm_short_return(choice, rows):
    """Reconsider an unresolved middle interval with a nearby one-ring fit."""
    from photon_partition import photon_numbers
    from visible_probability import visibility

    sharp = max(rows, key=lambda row: point(row, choice.event))
    if sharp['label'] != 'matched_elastic_excursion' or not short_return(sharp):
        return rows
    position = sharp['_transport'][1]
    # Restrict the comparison to two turns separated by at most two of the
    # one-centimetre windows used by the counting rule.
    if position[18] * position[19] > .020 or len(sharp['_template'].amplitudes) >= 63:
        return rows
    before = sharp['fractions']['prompt'][:, 1:]
    charge = np.minimum(choice.q, 2.)
    if np.min(charge @ before[:, [0, 2]]) < 2. * choice.minimum:
        return rows
    earlier, middle, later = before.T
    independent = np.clip(middle - np.maximum(earlier, later), 0., 1. - 1.e-14)
    photons = photon_numbers(choice.model.q)
    presence = -np.expm1(photons * np.log1p(-independent))
    probability, measured = visibility(choice.event.pmt_ids, presence)
    if probability >= .05:
        return rows

    original = point(sharp, choice.event)
    window = np.log(max(2, len(choice.q)))
    total = before.sum(1)
    strength = charge @ before
    competitors = sorted((row for row in rows if row['count'] == 1
                          and point(row, choice.event) >= original - window),
                         key=lambda row: -point(row, choice.event))
    for row in competitors:
        if 'electron_turn_posterior' in row:
            continue
        candidate = row['fractions']['prompt'][:, 1]
        pooled = 2. * (charge @ np.minimum(candidate, total)) / (charge @ (candidate + total))
        retention = (charge @ np.minimum(candidate[:, None], before)) / strength
        timing = ((row['joint_by_module'] - row['charge_by_module'])
                  - (sharp['joint_by_module'] - sharp['charge_by_module'])).sum()
        if pooled < .95 or np.min(retention[[0, 2]]) < .95 or retention[1] < .5 or timing <= 0.:
            continue
        combined = pool_return(choice, sharp)
        combined['short_return_evidence'] = dict(independent_pmts=measured, threshold_probability=probability,
                                                 one_ring_score_gap=float(point(row, choice.event) - original),
                                                 pooled_light_dice=float(pooled))
        return [combined if trial is sharp else trial for trial in rows]
    return rows


def compare(choice, records):
    lead = max(records, key=lambda r: point(r, choice.event))
    if lead['label'] != 'matched_elastic_excursion' or track_counting.get().merge_angle_rad <= 0.:
        return records
    proposals = []
    if ambiguous_turns(choice, lead):
        proposals = [fit(choice, lead, spread, strength) for spread, strength in ((1.001, 1.), (1.32, 1.), (1.001, .92))]
    continuous = max((trial for trial in proposals if trial is not None),
                     key=lambda r: point(r, choice.event), default=None)
    if continuous is None or point(lead, choice.event) - point(continuous, choice.event) > LOCAL_LIKELIHOOD_LIMIT:
        pooled = supported_return(choice, lead)
        return [pooled if candidate is lead else candidate for candidate in records]
    # Use the one-sided, one-coordinate likelihood-ratio scale for the common
    # transition width. Other independently measured multi-ring models remain in play.
    return [trial for trial in records if trial['label'] != lead['label']] + [continuous]
