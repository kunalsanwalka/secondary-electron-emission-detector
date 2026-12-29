"""
The triple Langmuir probe.

Data: data/triple_probe/radius_<r>_averaged_data.h5, r = 0-18 cm the MIDPLANE radius of the flux surface. Shots 260622055-095,
two or three per radius (probeShots; found by reproducing V_float of each file from the raw signals, to 1e-15). The probe is at
z = 0.64135 m, between the midplane and the limiter; the radius mapping of the files (Triple Probe Cheat Sheet.docx) agrees with
the 260710 equilibrium there to 0.3 %. The files are made by triple_probe_library.py:
    current     = Ch2 / 20 Ohm                     ion saturation current [A]
    temperature = Ch3 x 21 / ln 2                  T_e [eV]
    V_float     = Ch4 x 51                         [V]
    density     = 7.2e20 current / sqrt(T_e)       = 2 I / (e A sqrt(T_e / m_D)) with A = 2.5 mm^2
    time        = tree time - 5 ms                 the clock of the other diagnostics (the scope is triggered 5 ms early): the
                                                   probe current starts and ends with the ECH and the beam
Done here:
    - Only the outermost 6 positions (radiiUsed, 13-18 cm) are used: the probe perturbs the plasma when it is further in. Flux loop 1
      at 6.45 ms is flat for 13-18 cm (0.096-0.104 mWb) and falls to 0.08 mWb on the axis, while the line density rises by 10 %.
    - The level before the plasma is subtracted (2.5 mA on the current: 10 % of the signal at 18 cm).
    - The density is only used relative to its mean at 13-14 cm. It is not scaled to the interferometer: that needs the core, which
      is not measured, and the scale would be 0.23-0.50 for a core of 1.3-0.5 x the density at 13 cm. The level of the files is still
      too high (2-4 x for such cores).
    - The errors are the shot-to-shot scatter, pooled over the radii inside and outside a0 (2-3 shots each are too few to take it per
      radius), over sqrt(shots).
    - The formula has cold ions, so a T_i that changes with radius changes the shape.
    - Plasma potential V_p = V_float + 3.18 T_e (deuterium, cold ions), as in the library.
"""

import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths

probeDir = paths.dataDir + 'triple_probe/'
perShotFile = os.path.join(probeDir, '260622_per_shot.npz')     # cache of per_shot_data()
a0Probe = 15.5                                                  # [cm] between the last core and the first SOL position
radiiUsed = (13, 14, 15, 16, 17, 18)                            # [cm] the probe perturbs the plasma further in
sheathFactor = np.log(np.sqrt(2 * 1.67262e-27 / (2 * np.pi * 9.10938e-31)))     # (V_p - V_float) / T_e
probeShots = {0: (94, 95), 1: (92, 93), 2: (89, 90, 91), 3: (87, 88), 4: (85, 86), 5: (83, 84), 6: (81, 82), 7: (79, 80), 8: (77, 78),
              9: (75, 76), 10: (73, 74), 11: (71, 72), 12: (68, 69), 13: (65, 66, 67), 14: (63, 64), 15: (61, 62), 16: (59, 60),
              17: (57, 58), 18: (55, 56)}                       # midplane radius [cm]: shots of 260622


def density(current, Te):
    """[m^-3], the formula of triple_probe_library.Density_calculation()"""

    return 7.2e20 * current / np.sqrt(Te)


def reduce_signals(t, current, Te, Vfloat, tMs, halfWidthMs):
    """Means over the window of ne (as in the files, not scaled), Te, Vfloat, with the level before the plasma removed. t in ms."""

    inWindow, before = np.abs(t - tMs) < halfWidthMs, t < -5.5
    I, T, V = (np.mean(y[inWindow]) - np.mean(y[before]) for y in (current, Te, Vfloat))
    return density(I, T), T, V


def per_shot_data(tMs, halfWidthMs, recompute=False):
    """
    ne, Te and Vfloat of every single shot, from the raw signals, and its interferometer line density [m^-2]; cached for one window.
    The tree is opened read-only.
    """

    key = np.array([tMs, halfWidthMs])
    if os.path.exists(perShotFile) and not recompute:
        with np.load(perShotFile) as d:
            if np.allclose(d['window'], key):
                return {k: d[k] for k in ('r', 'shot', 'ne', 'Te', 'Vfloat', 'nl')}
    import MDSplus as mds
    out = {k: [] for k in ('r', 'shot', 'ne', 'Te', 'Vfloat', 'nl')}
    for r, shots in probeShots.items():
        for s in shots:
            tree = mds.Tree('wham', 260622000 + s, 'READONLY')
            ch = [np.asarray(tree.getNode(f'raw.TRIPRO_SCOPE.CH_0{c}.SIGNAL').data(), float) for c in (2, 3, 4)]
            t = np.asarray(tree.getNode('raw.TRIPRO_SCOPE.CH_02.SIGNAL').dim_of().data(), float) * 1e3 - 5
            values = reduce_signals(t, ch[0] / 20, ch[1] * 21 / np.log(2), ch[2] * 51, tMs, halfWidthMs)
            node = tree.getNode('\\INTERFEROMTR::TOP:DEC_LINEDENS')
            y, tI = np.asarray(node.data(), float), np.asarray(node.dim_of().data(), float) * 1e3
            n = min(len(y), len(tI))
            y, tI = y[:n], tI[:n]
            nl = y[np.abs(tI - tMs) < halfWidthMs].mean() - y[(tI > -2) & (tI < 0)].mean()
            for k, v in zip(out, (r, 260622000 + s, *values, nl)):
                out[k].append(v)
    out = {k: np.array(v) for k, v in out.items()}
    np.savez(perShotFile, window=key, **out)
    return out


def pooled_scatter(shots, key, inGroup, relative):
    """Standard deviation of one shot about the mean of its radius, pooled over the radii of inGroup(r)"""

    dev, dof = 0, 0
    for r in np.unique(shots['r']):
        if inGroup(r):
            y = shots[key][shots['r'] == r]
            dev += np.sum((y / y.mean() - 1)**2 if relative else (y - y.mean())**2)
            dof += len(y) - 1
    return np.sqrt(dev / dof)


def load_triple_probe(t=6.45e-3, halfWidth=0.25e-3):
    """
    Triple probe profiles, averaged over t +- halfWidth [s].

    Returns
    -------
    probe : dict
        'ne', 'Te', 'Vfloat', 'Vp': (midplane radius [m], value, sigma) in m^-3 (level of the files, too high: use the shape), eV, V, V;
        'nl': interferometer line density of the shots of each radius [m^-2]; 't' [s]. Only radiiUsed.
    """

    tMs, w = 1e3 * t, 1e3 * halfWidth
    radii = np.array(radiiUsed)
    values = []
    for r in radii:
        with h5py.File(os.path.join(probeDir, f'radius_{r}_averaged_data.h5'), 'r') as f:
            values.append(reduce_signals(f['time'][:], f['current'][:], f['temperature'][:], f['V_float'][:], tMs, w))
    ne, Te, Vfloat = np.array(values).T

    shots = per_shot_data(tMs, w)
    used = np.isin(shots['r'], radii)
    shots = {k: v[used] for k, v in shots.items()}
    nShots = np.array([np.sum(shots['r'] == r) for r in radii])
    core = radii < a0Probe
    sigma = {}
    for key, relative, y in (('ne', True, ne), ('Te', True, Te), ('Vfloat', False, Vfloat)):
        s = np.where(core, *(pooled_scatter(shots, key, g, relative) for g in (lambda r: r < a0Probe, lambda r: r > a0Probe)))
        sigma[key] = s * (y if relative else 1) / np.sqrt(nShots)

    rM = 1e-2 * radii
    nl = np.array([shots['nl'][shots['r'] == r].mean() for r in radii])
    return {'ne': (rM, ne, sigma['ne']), 'Te': (rM, Te, sigma['Te']), 'Vfloat': (rM, Vfloat, sigma['Vfloat']),
            'Vp': (rM, Vfloat + sheathFactor * Te, np.hypot(sigma['Vfloat'], sheathFactor * sigma['Te'])), 'nl': nl, 't': t}
