"""
The end loss analyzers (ELA): 2026-07-09, the shot day of the SEE ensemble (34 shots, 27 of them the SEE ones), six analyzers that map to
1.8-8.1 cm at the midplane, at 6.0 +- 0.25 ms (the time point closest to the SEE's 6.45 ms). Loaded by
integrated_data_analysis/ela.py. Two analyses of the same data are used:
    'csv' (Aaron H.)  : n and T_e, drawn in the figures.
    'npz' (Tucker P.) : the measured quantities behind them, the cut-off voltage V* and the ion flux at the mirror throat.
What is measured is V* and the flux. T_e = V*/5 and the midplane density n = Gamma / (1.53 sqrt(T_e / 2 pi m_i)) (GDT) are
derived, and most of their error bars (20-30 % on T_e) is the uncertainty of the factors 5 and 1.53, common to all analyzers.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths     # paths: puts the directories of the next imports on sys.path
import config
from ela import load_ela_data


def load_ela(t=6.45e-3, shotDatePrefix=260709):
    """
    ELA profiles at the time point closest to t.

    Returns
    -------
    ela : dict
        'ne', 'Te', 'Vstar', 'flux': (midplane radius [m], value, sigma) in m^-3, eV, V and m^-2 s^-1 (at the throat, per end);
        't' [s]. The sigma of V* and of the flux is the measurement error alone.
    """

    csv = load_ela_data(shotDatePrefix, 'csv')
    k = int(np.argmin(np.abs(csv['times'] - t)))
    ela = {key: (csv['radius'][k], csv[name][k], csv[name + 'Sigma'][k]) for key, name in (('ne', 'dens'), ('Te', 'Te'))}
    ela['t'] = csv['times'][k]
    with np.load(os.path.join(config.elaDataDir, f'{shotDatePrefix}_ELA_Density.npz')) as d:
        p = f"surrogate_t_{d['requested_time_points_ms'][np.argmin(np.abs(d['requested_time_points_ms'] - 1e3 * t))]:g}ms_"
        r = d[p + 'radius_cm'] * 1e-2
        flux = d[p + 'mapped_ion_flux_m2_s']
        ela['Vstar'] = (r, d[p + 'V_star_V'], d[p + 'V_star_error_V'])
        ela['flux'] = (r, flux, flux * d[p + 'current_scale_error_mA_cm2'] / d[p + 'current_scale_mA_cm2'])
    return ela
