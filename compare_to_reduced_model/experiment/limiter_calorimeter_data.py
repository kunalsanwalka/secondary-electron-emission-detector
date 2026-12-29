"""
The limiter calorimeters.

Measurement: four temperature sensors on each limiter (C1, D1, E1, E2; north and south) give the deposited energy per
shot; mean of the 27 shots of 2026-07-09 (cached in data/limiter_cal/). Each sensor is a full ring of the limiter with a
known (r, z) and plasma-facing area. The rings are traced along the field to the midplane with the 260710 equilibrium: they
tile the SOL without gaps, and their distances at the limiter plane agree with the ones in the tree (1.15 to 17.93 mm).
The energy is divided by the MIDPLANE area of each ring; the areas in the tree are at the ring itself, where the field is
7.7 (C1) to 5.0 (E2) times the midplane field, so the tree densities cannot be compared directly.
"""

import os
import re
import sys

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths

calorimeterFile = paths.dataDir + 'limiter_cal/260709_limiter_cal.npz'
equilibriumFile = '/home/sanwalka/mirror_fit/1kev_day/flat_case/eqdsk_260710000.0.007828'
RLimiter, a0Tree = 0.0558, 0.1588                         # [m] limiter edge, midplane radius of its flux surface (tree)
sensors = {'C1': (0.057, 0.775, 8.063e-4), 'D1': (0.062, 0.767, 8.327e-4), 'E1': (0.075, 0.75, 46.47e-4),
           'E2': (0.085, 0.75, 53.07e-4)}                   # r, z [m] and plasma-facing area [m^2] (areas as used in the tree)


def equilibrium_flux():
    """-> flux(r, z) [Wb/rad] of the 260710 equilibrium, zero on the axis, for scalars or arrays of points."""

    lines = open(equilibriumFile).read().split('\n')
    nr, nz = (int(x) for x in lines[0].split()[-2:])
    v = [float(x) for line in lines[1:] for x in re.findall(r'[-+ ]\d\.\d+[eE][-+]\d+', line)]
    rdim, zdim, _, rLeft, zMid = v[:5]
    psi = np.array(v[20 + 4 * nr:20 + 4 * nr + nr * nz]).reshape(nz, nr).T
    spline = RectBivariateSpline(np.linspace(rLeft, rLeft + rdim, nr), np.linspace(zMid - zdim / 2, zMid + zdim / 2, nz), psi)
    return lambda r, z: np.abs(spline.ev(r, z) - spline.ev(0, z))


def radius_at(flux, q, z):
    """Radius [m] at z of the flux surface q."""

    return brentq(lambda r: float(flux(r, z)) - q, 1e-4, 0.35)


def ring_edges():
    """Inner and outer radius [m] of each sensor: a full ring centred on its r, face normal to z, width = area / (2 pi r)."""

    return np.array([[r - A / (4 * np.pi * r), r + A / (4 * np.pi * r)] for r, _, A in sensors.values()])


def sensor_rings(zEdge=0.775):
    """Inner and outer midplane radius [m] of the flux tubes that end on each sensor, scaled so that the limiter edge is at a0."""

    flux = equilibrium_flux()
    midplane = lambda r, z: radius_at(flux, float(flux(r, z)), 0)
    scale = a0Tree / midplane(RLimiter, zEdge)
    return scale * np.array([[midplane(r, z) for r in edges] for edges, (_, z, _) in zip(ring_edges(), sensors.values())])


def measured_heat(zEdge=0.775):
    """-> dict: 'rings' midplane edges [m], 'd' their centres outside a0 [m], 'north'/'south' (mean, std) [J/m^2 at the
    midplane], 'E' mean energy per sensor [J] (2 x 4), 'total' [J] (N, S)."""

    rings = sensor_rings(zEdge)
    with np.load(calorimeterFile) as f:
        energy = f['density'] * np.array([A for _, _, A in sensors.values()])
        q = energy / (np.pi * (rings[:, 1]**2 - rings[:, 0]**2))
        return {'rings': rings, 'd': rings.mean(1) - a0Tree, 'north': (q[:, 0].mean(0), q[:, 0].std(0)),
                'south': (q[:, 1].mean(0), q[:, 1].std(0)), 'E': energy.mean(0), 'total': f['total'].mean(0),
                'totalRef': f['totalRef'].mean(0)}
