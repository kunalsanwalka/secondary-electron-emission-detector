"""
Angular response of the H-alpha interference filter of the AXUV array DA2 (Baader H-alpha 6.5 nm Narrowband,
CMOS-optimized), from Fig. 3 of Baader's whitepaper 'Narrowband filters on astronomical telescopes' (2022).

An interference filter passes a shorter wavelength at a larger angle of incidence theta (the whitepaper's Eq. 1),
    lambda_c(theta) = lambda_0 sqrt(1 - (sin(theta) / n_eff)^2),
with n_eff the effective index of the layer stack (light arriving through air or vacuum, n_0 = 1). Baader does not quote
n_eff, but the whitepaper shows the passband at normal incidence ('f/inf') and, dotted, the cumulative contribution of 12
rings of the cone of a telescope, for f/2.5 (Fig. 3, up to 11.31 deg) and f/4 (Fig. 2a, up to 7.13 deg). Curve k is the sum
over the rings 1 to k, each weighted by its share of the area of the aperture, (k^2 - (k-1)^2) / 144 = (2k - 1) / 144.
One n_eff fits the 12 curves of each figure (cone_curve(), fit_neff()): 1.92 and 1.91, with each ring at the angle of its
outer edge, as in the legends. The rings one at a time (ring_passband(), neff_from_rings()) give the same. The curves are
calculated by Baader, so this is the n_eff they used for the filter type, not a measurement of our filter.

The camera: a diode sees the filter through the slit, in a narrow bundle around its chord angle. Its passband is therefore
the normal-incidence curve shifted by the chord angle, not that of the cone of a telescope around the filter normal.

lookup_tables/baader_halpha_6.5nm_fig3.npz: the f/inf curve, lam0 [nm], T0 (the feet, below ~2.5%, are tapered linearly to
zero at 648 and 663.2 nm; the blocking further out is not published). lookup_tables/baader_halpha_6.5nm_rings.npz: the
cumulative curves, traced by lookup_tables/baader_digitization/trace_baader_curves.py.
"""

import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths

_data = np.load(paths.lookupTableDir + 'baader_halpha_6.5nm_fig3.npz')
lam0, T0 = _data['lam0'], _data['T0']
_rings = np.load(paths.lookupTableDir + 'baader_halpha_6.5nm_rings.npz')
fNumbers = {'fig3': 2.5, 'fig2a': 4.0}
cumulative = {fig: {k: _rings[f'{fig}_ring{k}'] for k in range(1, 13)} for fig in fNumbers}   # (nm, transmission)
_above = lam0[T0 > 0.5 * T0.max()]
bandEdges = (_above[0], _above[-1])          # 50% points at normal incidence [nm]
filterCWL = np.mean(bandEdges)               # centre at normal incidence [nm]
filterFWHM = bandEdges[1] - bandEdges[0]     # [nm]
dAlpha = 656.10             # D-alpha in air [nm]
nEffNominal = 1.92          # fit_neff()
nEffList = [1.8, 1.92, 2.0] # nominal and a bracket for our filter

# DA2 camera
L = 25.0                # slit to array [mm] (Shih et al. 2026)
slitLength = 3.0        # [mm] (same)
diodeHeight = 4.1       # [mm] (AXUV20ELG datasheet)
minTransmission = 0.5   # chords with a lower D-alpha transmission (relative to the camera axis) are not used


def shift_factor(aoiRad, nEff=nEffNominal):
    """lambda_c(theta) / lambda_0 at angle of incidence aoiRad."""

    return np.sqrt(1 - (np.sin(aoiRad) / nEff)**2)


def filter_transmission(lam, aoiRad, nEff=nEffNominal):
    """Transmission at wavelength lam [nm] and angle of incidence aoiRad: the normal-incidence curve, shifted."""

    return np.interp(np.asarray(lam) / shift_factor(aoiRad, nEff), lam0, T0, left=0.0, right=0.0)


def chord_line_transmission(thetaDeg, nEff=nEffNominal, lam=dAlpha, nSample=31):
    """
    Transmission of a line at lam for the rays reaching the diode of the chord at thetaDeg from the camera axis, averaged
    over their spread psi along the slit (slit length x diode height, seen from L / cos(theta)). The filter is parallel to
    the array, so the angle of incidence is arccos(cos(theta) cos(psi)).
    """

    ys = np.linspace(-slitLength / 2, slitLength / 2, nSample)
    yd = np.linspace(-diodeHeight / 2, diodeHeight / 2, nSample)
    dy = (yd[:, None] - ys[None, :]).ravel()
    th = np.radians(np.atleast_1d(thetaDeg))[:, None]
    psi = np.arctan(dy[None, :] * np.cos(th) / L)
    return filter_transmission(lam, np.arccos(np.cos(th) * np.cos(psi)), nEff).mean(axis=1)


def relative_chord_transmission(thetaDeg, nEff=nEffNominal):
    """chord_line_transmission() of D-alpha over that on the camera axis."""

    return chord_line_transmission(thetaDeg, nEff) / chord_line_transmission(0.0, nEff)[0]


def ring_weight(k):
    """Share of ring k of 12 rings of equal width in the area of the aperture."""

    return (2 * k - 1) / 144


def ring_angles(k, fNumber=2.5):
    """(mean, outer edge) angle of incidence of ring k of 12 of the cone of an f/fNumber telescope. [rad]"""

    return np.arctan((k - 0.5) / 12 / (2 * fNumber)), np.arctan(k / 12 / (2 * fNumber))


def cone_curve(lam, k, fNumber, nEff=nEffNominal, edge=True):
    """Cumulative transmission of the rings 1 to k of the cone, at the outer edge (or mean) angles of the rings."""

    return sum(ring_weight(j) * filter_transmission(lam, ring_angles(j, fNumber)[int(edge)], nEff) for j in range(1, k + 1))


def fit_neff(fig, edge=True):
    """(n_eff, rms) of the least-squares fit of cone_curve() to the 12 curves of a figure, each with the same weight."""

    def rms(n):
        return np.sqrt(np.mean([np.mean((cone_curve(c[:, 0], k, fNumbers[fig], n, edge) - c[:, 1])**2)
                                for k, c in cumulative[fig].items()]))
    ns = np.arange(1.7, 2.1, 0.005)
    r = [rms(n) for n in ns]
    return ns[int(np.argmin(r))], min(r)


def ring_passband(k, fig='fig3'):
    """
    Passband at the single angle of ring k: wavelength [nm], transmission. The difference of the neighbouring cumulative
    curves over the weight of the ring, on the blue flank and the top (the curves merge on the red flank).
    """

    lam = np.arange(646, 657.5, 0.02)

    def curve(j):
        if j == 0:
            return np.zeros(len(lam))
        c = cumulative[fig][j]
        return PchipInterpolator(c[:, 0], c[:, 1], extrapolate=False)(lam)

    T = (curve(k) - curve(k - 1)) / ring_weight(k)
    ok = np.isfinite(T)
    return lam[ok], T[ok]


def neff_from_rings(fig='fig3', rings=range(5, 13), verbose=True):
    """
    n_eff from the least-squares shift of each ring's passband against the normal-incidence one, taking the ring's angle
    as its mean or as its outer edge. The shift of the rings below 5 is too small (< 0.45 nm in Fig. 3) for one ring alone.

    Returns
    -------
    list of dict : 'k', 'thetaMean', 'thetaEdge' [deg], 'shift' [nm], 'rms', 'nMean', 'nEdge'.
    """

    shifts = np.arange(0.005, 5, 0.005)
    out = []
    for k in rings:
        lam, T = ring_passband(k, fig)
        rms = [np.sqrt(np.mean((np.interp(lam / (1 - d / filterCWL), lam0, T0, left=0, right=0) - T)**2)) for d in shifts]
        d = shifts[int(np.argmin(rms))]
        mean, outer = ring_angles(k, fNumbers[fig])
        n = [np.sin(t) / np.sqrt(1 - (1 - d / filterCWL)**2) for t in (mean, outer)]
        out.append({'k': k, 'thetaMean': np.degrees(mean), 'thetaEdge': np.degrees(outer), 'shift': d, 'rms': min(rms),
                    'nMean': n[0], 'nEdge': n[1]})
        if verbose:
            print('{0} ring {k:2d}: {thetaMean:5.2f} (mean) {thetaEdge:5.2f} (edge) deg, shift {shift:5.3f} nm, rms '
                  '{rms:.3f}, n_eff {nMean:.2f} (mean) {nEdge:.2f} (edge)'.format(fig, **out[-1]))
    return out


if __name__ == "__main__":

    print(f'normal incidence: 50% points {bandEdges[0]:.2f}, {bandEdges[1]:.2f} nm, centre {filterCWL:.2f}, '
          f'FWHM {filterFWHM:.2f} nm')
    for fig in fNumbers:
        for edge in (True, False):
            print(fig, 'outer edge' if edge else 'ring mean ', 'n_eff %.3f, rms %.4f' % fit_neff(fig, edge))
        neff_from_rings(fig)
    th = np.array([8, 9, 10, 11, 12, 13, 14, 15])
    print('D-alpha transmission relative to the camera axis at', th, 'deg')
    for n in nEffList:
        print(f'n_eff {n}: {np.round(relative_chord_transmission(th, n), 2)}')
    for t in (8, 12, 15, 16, 20, 27):
        print(t, 'deg: shift', [round(float(filterCWL * (1 - shift_factor(np.radians(t), n))), 1) for n in nEffList])
    for n in nEffList:
        print(f'n_eff {n}: red edge (50%) at D-alpha at {np.degrees(np.arcsin(n * np.sqrt(1 - (dAlpha / bandEdges[1])**2))):.1f} deg')
    chords = np.array([1.3, 6.7, 9.35, 9.75, 11.98, 12.44, 14.55, 15.03])
    print('chords', chords, relative_chord_transmission(chords).round(3))
