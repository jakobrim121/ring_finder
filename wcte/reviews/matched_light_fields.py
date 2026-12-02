"""Use the same retained light when comparing an independent pulse with background."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from light_competition import Template
from simultaneous_turns import point


@dataclass(frozen=True)
class Block:
    columns: np.ndarray
    core: tuple
    clock: int
    limit: object
    dimensions: int


def counted(row):
    return tuple(tuple(g) for g in row.get('_kept', row['_template'].core_groups))


def members(row, core):
    t = row['_template']
    idx = list(core)
    gain = np.unique(t.intensity_groups[idx])
    timer = np.unique(t.time_groups[np.asarray(idx) - 1])
    if len(gain) != 1 or len(timer) != 1:
        return None
    cols = np.flatnonzero(t.intensity_groups == gain[0])
    if 0 in cols or not np.array_equal(cols, 1 + np.flatnonzero(t.time_groups == timer[0])):
        return None
    return cols, int(gain[0]), int(timer[0])


def block(row, core):
    description = members(row, core)
    if description is None:
        return None
    t = row['_template']
    cols, gain, timer = description
    if any(set(other) & set(cols) and other != core for other in counted(row)):
        return None
    # Only finite, yield-constrained emitters can be transferred independently.
    limit = t.limits.get(gain)
    if limit is None:
        return None
    dimension = 6
    for c in cols:
        p = row.get('_ridge_paths', {}).get(int(c))
        if p is not None:
            dimension = max(dimension, p[2])
    return Block(cols, core, timer, limit, dimension)


def background_blocks(row):
    t = row['_template']
    observed = {c for group in t.core_groups for c in group}
    observed.update(c for source, _ in row.get('_electron_paths', ()) for c in source)
    for a in sorted(t.limits):
        cols = np.flatnonzero(t.intensity_groups == a)
        if len(cols) == 0 or 0 in cols or set(cols) & observed:
            continue
        clock = np.unique(t.time_groups[cols - 1])
        if len(clock) != 1 or not np.array_equal(cols, 1 + np.flatnonzero(t.time_groups == clock[0])):
            continue
        yield Block(cols, (), int(clock[0]), t.limits[a], 6)


def overlap(a, b):
    return 2. * np.minimum(a, b).sum() / max(1.e-10, a.sum() + b.sum())


def same_source(first, a, second, b):
    """Identify an unchanged emitting field before relabeling any of its light."""
    if len(a.columns)!=len(b.columns) or not np.array_equal(a.limit,b.limit):
        return False
    rt,st=first['_template'],second['_template']
    if not np.array_equal(rt.shapes[a.columns],st.shapes[b.columns]):
        return False
    # An independent clock can absorb a common phase offset. The relative
    # population and arrival field must still describe the same light source.
    delta=rt.center[:,a.columns-1]-st.center[:,b.columns-1]
    return np.ptp(delta)<1.e-8


def distinct(row, old, q):
    a = row['fractions']['prompt'][:, 1:].T * q
    b = old['fractions']['prompt'][:, 1:].T * q
    similar = np.array([overlap(i, j) for i in a for j in b]).reshape(len(a), len(b))
    fitted, old_fit = linear_sum_assignment(-similar)
    return [i for i in range(len(a)) if i not in fitted], [j for j in range(len(b)) if j not in old_fit]


def refit(choice, leader, other, source, omitted):
    from observable_electron_turns import electron_fields

    t, s = leader['_template'], other['_template']
    keep = np.setdiff1d(np.arange(len(t.amplitudes)), omitted.columns if omitted else [])
    column = {int(old): j for j, old in enumerate(keep)}
    columns, timers = source.columns, source.clock
    start = len(keep)
    part = {int(old): start + j for j, old in enumerate(columns)}
    remaining = [tuple(column[c] for c in g) for g in counted(leader) if all(c in column for c in g)]
    if source.core:
        remaining.append(tuple(part[c] for c in source.core))
    if not remaining or start + len(columns) >= 63:
        return None
    label = 'matched_counted_light' if source.core else 'matched_background_light'
    gains, ag = np.unique(t.intensity_groups[keep], return_inverse=True)
    time_ids, tg = np.unique(t.time_groups[keep[1:] - 1], return_inverse=True)
    limits = {j: t.limits[g] for j, g in enumerate(gains) if g in t.limits}
    new_gain = len(gains)
    limits[new_gain] = source.limit
    dim = t.dimensions + source.dimensions - (omitted.dimensions if omitted else 0)
    intensity = np.column_stack([leader['_rates'][:, keep], other['_rates'][:, columns]])
    current = t.center[:, keep[1:] - 1] + np.asarray(leader['clocks'])[time_ids][tg]
    next_center = s.center[:, columns - 1] + other['clocks'][timers]
    template = Template(label, np.vstack([t.shapes[keep], s.shapes[columns]]),
                        np.column_stack([current, next_center]), intensity.sum(0), tuple(remaining),
                        np.r_[tg, np.full(len(columns), len(time_ids))], dim, limits,
                        np.r_[ag, np.full(len(columns), new_gain)])
    fitted = choice.fit(template, iterations=20)
    if fitted is None or any(r['gate_pmt_support'] < choice.minimum for r in fitted['neighborhoods']):
        return None
    fitted['_kept'] = tuple(remaining)
    fitted['scattering_cost'] = leader.get('scattering_cost', 0.)
    paths = []
    for row, mapping in ((leader, column), (other, part)):
        for _, g, p in electron_fields(row):
            if all(c in mapping for c in g):
                paths.append((tuple(mapping[c] for c in g), p))
    fitted['_electron_paths'] = paths
    return fitted


def compare(choice, records):
    ranked = sorted((r for r in records if '_template' in r and r['count'] == len(counted(r))),
                    key=lambda r: -point(r, choice.event))
    if not ranked:
        return []
    lead = ranked[0]
    k = lead['count']
    if k > 3:
        return []
    options = []
    proposed = set()
    q = choice.q
    ix = choice.model.ix
    for other in ranked[1:]:
        n = other['count']
        if n in proposed or abs(n - k) != 1:
            continue
        if point(other, choice.event) < point(lead, choice.event) - 12. * np.log(max(2., len(q))):
            break
        new, old = distinct(other, lead, q)
        if new:
            source = block(other, counted(other)[new[0]])
            if source is None:
                continue
            strength = other['_rates'][ix][:, source.columns].sum(1)
            candidates = list(background_blocks(lead))
            def similar(b):
                return overlap(lead['_rates'][ix][:, b.columns].sum(1), strength)
            omit = max(candidates, key=similar, default=None)
            omit = omit if omit is not None and similar(omit) >= .35 else None
        else:
            omit = block(lead, counted(lead)[old[0]])
            if omit is None:
                continue
            strength = lead['_rates'][ix][:, omit.columns].sum(1)
            candidates = list(background_blocks(other))
            def similar(b):
                return overlap(other['_rates'][ix][:, b.columns].sum(1), strength)
            source = max(candidates, key=similar, default=None)
            if source is None or similar(source) < .35:
                continue
        if omit is not None and same_source(lead,omit,other,source):
            continue
        proposed.add(n)
        fitted = refit(choice, lead, other, source, omit)
        if fitted is not None:
            options.append(fitted)
    return options
