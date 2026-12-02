"""Find additional electromagnetic emitters directly in the measured charge and time residuals."""
import numpy as np

from conversion_cascade_fit import fit, spectrum
from conversion_light import fit_spot
from detached_conversion import residual_vertices
from material import material
from pair_conversion_evidence import evaluate
from photon_partition import photon_numbers
from simultaneous_turns import point


def residual(choice, trial):
    m = choice.model
    t = trial['_template']
    rates = trial['_rates']
    total = rates.sum(1)
    _, negative_charge_gradient = m.obs.score(total, m.ix)
    # E[N | Q] - E[N] for the compound-Poisson observation. Use a positive
    # residual or a diffuse PE to nominate starts. The fit includes unhit tubes.
    positive = np.maximum(0., -negative_charge_gradient[m.ix] * total[m.ix])
    diffuse = rates[m.ix, 0] / np.maximum(total[m.ix], 1.e-20)
    pe = photon_numbers(m.q)
    amount = np.maximum(positive, diffuse * pe)
    share = np.clip(amount / np.maximum(1., pe), 0., 1.)
    return share, pe


def add(choice, old, vertices):
    share, pe = residual(choice, old)
    if share @ pe < choice.minimum:
        return []
    guesses = list(residual_vertices(choice.event, share, count=3))
    guesses.extend(vertices)
    m = material('electron')
    minimum = m['energy_at'](m['margin_mm'])
    energies, co, density, *_ = spectrum()
    spot = fit_spot(choice, old, share, guesses, minimum=minimum, maximum=energies[-1],
                    spectrum=(energies, co, np.ascontiguousarray(density.sum(0))))
    if spot is None:
        return []
    # A point source cheaply screens the untried residual direction. The finite
    # alternatives can improve this score, especially for a long shower.
    prev = (1.-choice.time_weight)*old['charge'] + choice.time_weight*old['joint']
    if spot['score'] <= prev:
        return []
    result = fit(choice, old, spot)
    candidates = [] if result is None else [result]
    if spot['energy'] > minimum + 2.*m['mass']:
        candidates.extend(evaluate(choice, old, spot))
    return [t for t in candidates if t['count'] > old['count']]


def compare(choice, records, optics):
    families = {}
    for t in records:
        if '_template' not in t or not t['count']:
            continue
        k = t['count']
        score = point(t, choice.event)
        if k not in families or score > families[k][0]:
            families[k] = score, t
    if not families:
        return []
    vertices = []
    for g, _ in optics.values():
        for pos in np.asarray(g['vertices']) * .001:
            if not any(np.linalg.norm(pos-v) < .12 for v in vertices):
                vertices.append(pos)
    best_score, best = max(families.values(), key=lambda v:v[0])
    out = []
    # Start from the most successful measured history. Further charged
    # sources retain its other emitters. The likelihood supplies the stop rule.
    while best['_rates'].shape[1] + 4 < 63:
        candidates = add(choice, best, vertices)
        if not candidates:
            break
        out.extend(candidates)
        score, new = max(((point(t,choice.event),t) for t in candidates), key=lambda v:v[0])
        if score <= best_score:
            break
        best_score, best = score, new
    return out
