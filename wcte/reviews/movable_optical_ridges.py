"""Refit the finite lengths, centers and axes of coexisting ridges with the measured PE law."""
import numpy as np
from residual_joint_optics import path_from_geometry, solve


def refine(choice, bank):
    for n, original in sorted(bank.items()):
        if n<2 or n>3:
            continue
        try:
            paths=np.asarray([path_from_geometry(original,i) for i in range(n)])
        except (ArithmeticError,ValueError):
            continue
        weights=np.asarray(original['weights'],float)
        photons=choice.model.total*weights/weights.sum()
        candidate=solve(choice.event,choice.model,paths,np.maximum(photons,1.e-8),40)
        if candidate is None:
            continue
        p=candidate['paths']
        yield n,dict(vertices=1000.*p[:,:3],axes=p[:,3:6].copy(),lengths_mm=1000.*p[:,6],
                     openings_deg=np.degrees(p[:,7]),widths_deg=np.degrees(np.exp(p[:,8])),
                     weights=candidate['photons']/candidate['photons'].sum())
