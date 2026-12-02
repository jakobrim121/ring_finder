"""Position and direction of an unmeasured beam track from the WCTE beam survey."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, RectBivariateSpline


@lru_cache(maxsize=2)
def profile(particle):
    from material import material

    with np.load(Path(__file__).with_name('wcte_beam_survey.npz'), allow_pickle=False) as data:
        grid = data['grid_m']
        position = RectBivariateSpline(grid, grid, data[particle + '_log_density'], kx=3, ky=3)
        momentum, width = data[particle + '_divergence'].T
        angular = PchipInterpolator(momentum, .001 * width)
        return position, angular, angular.derivative(), float(data['distance_m']), float(data[particle+'_upstream_loss']), material(particle)


def penalty(particle, path):
    position, angular, d_angular, distance, shift, water = profile(particle)
    dz = max(.15,float(path[5]))
    slope = path[3:5] / dz
    x, y = path[:2] - distance * slope
    xp, yp = np.clip([x,y], -.125, .125)
    lpos = float(position.ev(xp,yp))
    gp = np.array([position.ev(xp,yp,dx=1),position.ev(xp,yp,dy=1)])
    gp *= np.asarray([x==xp, y==yp])
    remaining = 1000.*path[9]
    E = float(water['energy_at'](remaining))
    mass = water['mass']
    momentum = np.sqrt(max(1.,E*(E+2.*mass)))
    p = np.clip(momentum + shift, angular.x[0], angular.x[-1])
    beam_width = float(angular(p))
    variance = beam_width**2 + .004**2
    a2 = slope @ slope
    back = path[5] - dz
    # Keep backward trial coordinates finite while preventing a backward
    # proposal from carrying any weight as an incoming beam path.
    cost = -lpos + .5*a2/variance + .5*(back/.05)**2
    gradient = np.zeros(len(path))
    gradient[:2] = -gp
    d_slope = slope/variance + distance*gp
    gradient[3:5] = d_slope/dz
    gradient[5] = -(d_slope@slope)/dz if path[5] > .15 else back/.05**2
    if angular.x[0] < p < angular.x[-1]:
        dp = 1000.*(E+mass)/momentum * float(water['energy_at'](remaining, 1))
        gradient[9] = -a2/variance**2 * beam_width * float(d_angular(p)) * dp
    return cost, gradient
