"""Fit the emitting geometry to the observed charge and prompt wavefront."""

import math

from numba import njit
import numpy as np
from scipy.special import softmax

from analog_optical import Analog, contain_finite
from charge_starts import weighted_quantile
from wctering.seeding.coherent_timing import C, N_GROUP, N_PHASE


@njit(cache=True)
def receiver_rays(delta, z, axis, cotangent, end):
    """Find the emission point and normalized ray to each receiver."""
    size = len(z)
    transverse, rays = np.empty_like(delta), np.empty_like(delta)
    radius, distance, along, clipped = np.empty(size), np.empty(size), np.empty(size), np.empty(size, np.bool_)
    for i in range(size):
        x, y, w = (
            delta[i, 0] - z[i] * axis[0],
            delta[i, 1] - z[i] * axis[1],
            delta[i, 2] - z[i] * axis[2],
        )
        transverse[i, 0], transverse[i, 1], transverse[i, 2] = x, y, w
        r = max(math.sqrt(x*x + y*y + w*w), 1e-7)
        emission = z[i] - r * cotangent
        s = min(max(emission, -end), end)
        x, y, w = (
            delta[i, 0] - s * axis[0],
            delta[i, 1] - s * axis[1],
            delta[i, 2] - s * axis[2],
        )
        d = max(math.sqrt(x*x + y*y + w*w), 1e-7)
        rays[i, 0], rays[i, 1], rays[i, 2] = x/d, y/d, w/d
        radius[i], distance[i], along[i], clipped[i] = r, d, s, emission != s
    return transverse, rays, radius, distance, along, clipped


@njit(cache=True)
def arrival_derivatives(axis, z, transverse, rays, radius, s, clipped, dz, ray_axis, ray_tangent,
                        cosine, sine, cotangent):
    derivative = np.empty((len(z), 9))
    for i in range(len(z)):
        for j in range(3):
            emit_position = 0.
            emit_direction = 0.
            if not clipped[i]:
                dr = -1000 * transverse[i, j] / radius[i]
                emit_position = -1000 * axis[j] - cotangent * dr
                dr = -z[i] * dz[i, j] / radius[i]
                emit_direction = dz[i, j] - cotangent * dr
            distance_position = -ray_axis[i] * emit_position - 1000 * rays[i, j]
            distance_direction = -ray_axis[i] * emit_direction - s[i] * ray_tangent[i, j]
            derivative[i, j] = (N_GROUP * distance_position + N_PHASE * cosine * emit_position) / C
            derivative[i, j + 3] = (N_GROUP * distance_direction + N_PHASE * cosine * emit_direction) / C
        emit_length = 500 * np.sign(z[i] - radius[i] * cotangent) if clipped[i] else 0.
        emit_angle = 0.
        if not clipped[i]:
            emit_angle = radius[i] / (sine * sine) if sine > .05 else radius[i] * sine / .05
        derivative[i, 6] = (N_GROUP * (-ray_axis[i] * emit_length) + N_PHASE * cosine * emit_length) / C
        derivative[i, 7] = (
            N_GROUP * (-ray_axis[i] * emit_angle) + N_PHASE * cosine * emit_angle - N_PHASE * sine * s[i]
        ) / C
        derivative[i, 8] = (N_GROUP * (-ray_axis[i] * 0.) + N_PHASE * cosine * 0.) / C
    return derivative


def wavefront(positions, p):
    """Straight-track arrival and derivative in the existing optical chart."""
    norm = np.linalg.norm(p[3:6])
    axis = p[3:6] / norm
    tangent = (np.eye(3) - np.outer(axis, axis)) / norm
    delta = positions - 1000 * p[:3]
    z = delta @ axis
    cosine, sine = np.cos(p[7]), np.sin(p[7])
    cotangent = cosine / max(sine, 0.05)
    # The emitting segment limits the first possible arrival at a receiver.
    transverse, ray, radius, distance, s, clipped = receiver_rays(delta, z, axis, cotangent, 500.0 * p[6])
    derivative = arrival_derivatives(
        axis, z, transverse, ray, radius, s, clipped, delta @ tangent, ray @ axis, ray @ tangent,
        cosine, sine, cotangent,
    )
    return (N_PHASE * cosine * s + N_GROUP * distance) / C, derivative


class Joint(Analog):
    """Initialize finite paths and a relative clock for the gated joint fit."""

    def __init__(self, event, geometry, bg):
        super().__init__(event, geometry, bg, "finite", 8)
        for j, length in enumerate(geometry.get("lengths_mm", ())):
            if length is not None and length > 0.0:
                p = self.x[9 * j : 9 * j + 9]
                p[:3], p[6] = np.asarray(geometry["vertices"][j]) / 1000, length / 1000
                contain_finite(p)
        self.positions = event.pmt_positions_mm
        self.time = event.times_ns - np.median(event.times_ns)
        self.clock = self.start_clock(self.x)

    def start_clock(self, x):
        shape = np.asarray([self.component(p)[0][self.ix] for p in x[: 9 * self.k].reshape(-1, 9)])
        times = np.column_stack([wavefront(self.positions, p)[0] for p in x[: 9 * self.k].reshape(-1, 9)])
        weight = shape.T * softmax(np.r_[0.0, x[9 * self.k : -1]])[1:] * np.minimum(self.obs.q, 2.0)[:, None]
        return weighted_quantile((self.time[:, None] - times).ravel(), weight.ravel(), [0.5])[0]
