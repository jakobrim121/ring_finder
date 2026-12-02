"""Test an outgoing pion where two measured beam intervals leave distinct light."""

import numpy as np

from chain_sources import paths
from simultaneous_turns import point


def routes(choice, rows, incoming, minimum_score):
    from entrance_track import Aperture

    port = Aperture()
    ordered = sorted(rows, key=lambda r: -point(r, choice.event))
    measured = []
    for r in ordered:
        if point(r, choice.event) < minimum_score:
            break
        record = r.get('_transport')
        if record is None or tuple(record[0]) != (incoming,'pion') or r['count']<2:
            continue
        _, state = record
        head, tail = (p for p, _ in paths(np.asarray(state)[:-2]))
        if abs(head[2]-port.z)>.015 or head[5]<.92 or np.linalg.norm(head[:2])>port.radius+.018:
            continue
        if min(head[9]*head[10], tail[9]*tail[10]) < .10:
            continue
        if any(head[3:6] @ p[3:6] > .99 and tail[3:6] @ q[3:6] > .99
               and abs(tail[9]*tail[10] - q[9]*q[10]) < .05 for p,q,_ in measured):
            continue
        measured.append((head, tail, np.asarray(state)[-2:]))
        if len(measured) == 2:
            break
    return measured


def nominate(choice, old, route, incoming, contour):
    from branch_emission import directions
    from charge_starts import allowed_chord,recoil_start
    from finite_chains import factory
    from material import material
    from timed_small_circles import sample_axes
    from value_only_receiver import receiver_values

    head,tail,scale = route
    model = choice.model
    material_tail = material('pion')
    minimum = float(material_tail['energy_at'](material_tail['margin_mm']))
    response = np.exp(scale[0])
    sky = old['_rates'][:,0]
    masses = incoming,'pion','pion'
    solver = factory(choice.event,model.bg,masses,4)
    weight = contour * choice.q
    strongest = max(1.,weight.sum())
    ml = choice.event.pmt_ids//100
    rng = np.random.default_rng(8213)
    ranks = []

    def light(arc,kind):
        length = 1000.*arc[9]*arc[10]
        return response*length*receiver_values(model.pos,model.normals,arc,4,kind).sum(0)

    initial = sky + light(head,incoming)
    for span_fraction in (.76,.85,.95,1.04,1.13):
        parent = tail.copy()
        parent[10] *= span_fraction
        if parent[10]>.985:
            continue
        parent[6:9] = 0.
        span = parent[9]*parent[10]
        seed = parent[:3]+span*parent[3:6]
        kinetic = float(material_tail['energy_at'](1000.*(parent[9]-span)))
        delta = model.pos[model.ix]*.001-seed
        radii = np.maximum(1.e-5,np.linalg.norm(delta,axis=1))
        rays = delta/radii[:,None]
        measured,_ = sample_axes(rays,weight,ml,rng)
        axes = np.vstack([measured,directions()])
        axes = axes[(axes @ parent[3:6] > -.77) & (axes @ parent[3:6] < .93)]
        # Ring charge from the marginal optical fit nominates the possible
        # direction at this measured vertex. The later fit ignores its labels.
        center = np.arccos(np.clip(rays@axes.T,-1.,1.))
        ranked_axis = np.zeros(len(axes))
        angle_points = np.linspace(.26,.69,8)
        for angle in angle_points:
            score = weight@np.exp(-.5*((center-angle)/.07)**2)
            ranked_axis = np.maximum(ranked_axis,score)
        selected = []
        for idx in np.argsort(-ranked_axis):
            u=axes[idx]
            if any(u@a>.985 for a in selected):
                continue
            selected.append(u)
            if len(selected)==6:
                break
        for u in selected:
            chord = allowed_chord(seed,u)
            if chord is None or chord[0]>.001:
                continue
            fixed = initial + light(parent,'pion')
            for energy in np.clip(kinetic + np.array([-15., 5., 25., 45.]), minimum + 8., .98 * material_tail['energy'][-1]):
                reach = .001 * float(material_tail['range_at'](energy))
                for length in (.060,.10,.145,.20,.265):
                    length = min(length,.96*reach, .98*chord[1])
                    if length<.02:
                        continue
                    candidate = np.r_[seed,u,np.zeros(3),reach,length/reach,tail[11]]
                    added = light(candidate,'pion')
                    total = fixed+added
                    ownership = added[model.ix]/np.maximum(1.e-20,total[model.ix])
                    overlap = choice.q@np.minimum(contour,ownership)
                    if overlap < .33*strongest:
                        continue
                    merit = model.obs.score(total,model.ix)[0] + 1.5*overlap
                    start = np.r_[head,parent[3:],candidate[3:],scale[0],np.log(max(1., sky.sum()))]
                    ranks.append((merit,start))
    selected = []
    for value, start in sorted(ranks, key=lambda row: -row[0]):
        length = start[27] * start[28]
        if any(start[21:24] @ row[21:24] > .975 and abs(length - row[27]*row[28]) < .035
               for _, row in selected):
            continue
        physical = recoil_start(solver, start)
        if physical is not None and solver.hardware_margin(physical) > 1.e-6:
            selected.append((value, physical))
        if len(selected) == 6:
            break
    return selected
