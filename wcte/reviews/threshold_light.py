"""Likelihood of light emitted entirely below the observable-track energy margin."""
from dataclasses import replace
import numpy as np


def bounded_shapes(receiver, geometry, optical, ring):
    from charge_starts import allowed_chord
    from directional_shower import geometry_modes
    from material import material
    from physical_pulse import wavefront
    from residual_joint_optics import path_from_geometry
    from value_only_receiver import receiver_values

    try:
        proposal = path_from_geometry(geometry, ring-1)
    except ValueError:
        return []
    # Complete paths starting at the margin provide the largest possible
    # light from an isolated sub-margin particle for each fitted location.
    alternatives = []
    without = optical.amplitudes @ optical.shapes - optical.amplitudes[ring]*optical.shapes[ring]
    for particle in ("electron", "pion", "proton"):
        water = material(particle)
        distance = water["margin_mm"] / 1000.
        best = None
        for point, axis in geometry_modes(proposal, distance):
            axis = np.asarray(axis, dtype=float)
            axis = axis / max(1.e-12, np.linalg.norm(axis))
            chord = allowed_chord(point, axis)
            if chord is None or chord[0] > 1.e-5 or chord[1] < .008:
                continue
            length = min(distance, .995*chord[1])
            path = np.r_[point, axis, np.zeros(3), distance, length/distance, np.log(np.deg2rad(1.6))]
            value = 1000.*length*receiver_values(receiver.pos, receiver.normals, path, 6, particle).sum(0)
            total = value.sum()
            if total <= 1.e-12:
                continue
            cap = float(np.exp(receiver.bounds[-2][1])*total)
            shape = value/total
            initial = min(optical.amplitudes[ring],cap)
            ll = receiver.obs.score(without+initial*shape, receiver.ix)[0]
            if best is None or ll > best[0]:
                best = (ll, path, shape, cap, initial)
        if best is not None:
            _, path, shape, cap, initial = best
            clocks, _, _ = wavefront(receiver.pos, receiver.normals, path, particle, order=4)
            alternatives.append((particle,shape,clocks[1],cap,initial))
    return alternatives


def soft_replacements(template, column, alternatives):
    groups=tuple(g for g in template.core_groups if column not in g)
    if len(groups) == len(template.core_groups):
        return
    for particle, shape, clock, cap, amplitude in alternatives:
        rates=template.shapes.copy()
        times=template.center.copy()
        start=template.amplitudes.copy()
        rates[column], times[:,column-1], start[column] = shape, clock, amplitude
        group = column if template.intensity_groups is None else int(template.intensity_groups[column])
        limits = dict(template.limits)
        limits[group]=cap
        # The shape of this stopped track has five fitted origin/direction
        # coordinates and a bounded yield. The unconstrained cone also fits
        # its opening and width. Clock coordinates are counted separately.
        yield replace(template, label=f"{template.label}_below_{particle}_{column}",
                      shapes=rates, center=times, amplitudes=start, limits=limits,
                      dimensions=template.dimensions-2), groups


def fit_replacement(choice, template, keep):
    """Profile the soft component as a light source, then report the countable light."""
    trial=choice.fit(template, iterations=20)
    if trial is None:
        return None
    retained=[i for i,group in enumerate(template.core_groups) if group in keep]
    trial["count"]=len(retained)
    trial["_kept"]=keep
    trial["neighborhoods"]=[trial["neighborhoods"][i] for i in retained]
    for name, fractions in trial["fractions"].items():
        parts=fractions[:,np.asarray(retained,dtype=int)+1]
        trial["fractions"][name]=np.column_stack([1.-parts.sum(1),parts])
    return trial
