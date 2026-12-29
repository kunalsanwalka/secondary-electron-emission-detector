"""
Thomson data: the shot-series average of integrated_data_analysis (config.thomsonDataPath, loaded by
integrated_data_analysis/thomson.py): 37 shots 260710019-260710058, laser at 7.83 ms, points at R = |x| along the
midplane chord. It is from the day after the SEE ensemble (2026-07-09, 27 shots, 6.45 ms) at the same nominal
conditions; the Thomson average of 2026-07-09 is not used (the experimental team flagged it as bad). The per-point
bars are the shot-to-shot standard error; the absolute n_e calibration (Rayleigh) has a further correlated 6.7 % scale
error that is not in them.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths     # paths: puts the directories of the next imports on sys.path
from thomson import load_thomson_density, load_thomson_temperature


def load_thomson():
    """
    Thomson n_e and T_e of config.thomsonDataPath (module docstring).

    Returns
    -------
    ts : dict
        'ne': (R [m], n_e [m^-3], sigma [m^-3]), 'Te': (R [m], T_e [eV], sigma [eV]), 't' [s].
    """

    rN, ne, neSig, t = load_thomson_density()
    rT, te, teSig, _ = load_thomson_temperature()
    return {'ne': (rN, ne, neSig), 'Te': (rT, te, teSig), 't': t}
