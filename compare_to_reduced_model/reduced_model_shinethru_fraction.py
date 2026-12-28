"""
This script compares the NBI shine-through fraction measured by the SEE detectors with the fraction predicted
from the profiles of a reduced mirror model simulation.

The other comparison scripts work in line-integrated density: the measured shine-through fraction is turned into
int n dl with a lookup table, and compared with int n dl of the simulation. That table assumes one stopping cross
section for every chord. Here the comparison is made on the shine-through fraction itself, and the simulation's
fraction is calculated from its own profiles, so the stopping can depend on where the chord goes.

Beam energy components
----------------------
The ion source extracts D+, D2+ and D3+ in the current (= power) fractions 70/25/5 % (measured). In the neutralizer
the molecular ions break up, so the neutral beam has atoms at the full, 1/2 and 1/3 energy, E_j = e V_b / j. Each
component is attenuated with its own cross sections, and the detector sees the sum:

    f = sum_j w_j exp(-A_j),   A_j = int alpha(E_j) dl

w_j is the share of component j in the reference-shot signal (beam_component_weights()):

    w_j  ~  j c_j F0(E_j) * gamma(E_j)

with c_j the current fractions, j c_j F0(E_j) the neutral atoms per extracted charge (F0 = equilibrium neutral
fraction of the neutralizer, neutralizer_efficiency.py, a copy of the one in postproc_scripts/261211_shinethru), and
gamma(E_j) the secondary electron yield per atom. By default gamma is that measured for H+ and D+ on molybdenum, the
emitter of the SEE detectors (Ferron et al., J. Phys. D 14, 1707 (1981), Fig. 2, digitized; see_yield_molybdenum()).
It depends on the velocity only, and at 3.6-11 keV/amu it goes roughly as sqrt(E). The alternatives are 'velocity'
(gamma ~ sqrt(E)), 'particles' (gamma constant) and 'power' (gamma ~ E). For D at 21.8 kV, w = 0.62/0.31/0.07
(molybdenum), 0.61/0.31/0.08 (velocity), 0.52/0.37/0.11 (particles), 0.70/0.25/0.05 (power).

Stopping
--------
    alpha(E) = [n_D S_H(E, n_e, T_e) + (n_e - n_D) <sigma v>_e(T_e)] / v_b + sum_q n_C^q+ sigma_cx,C^q+(E)    [m^-1]

    S_H            Effective beam stopping coefficient of H in an H plasma, per electron (OpenADAS ADF21
                   bms10#h_h1.dat, Delabie et al. 2010). It includes charge exchange, ion and electron impact
                   ionization, and the multi-step ionization through the excited states of the beam atoms (which
                   makes it depend on n_e). Taken per amu, so it applies to D at E/2.
    <sigma v>_e    Electron impact ionization of H(1s), Maxwellian rate (Voronov 1997), for the electrons that come
                   with the carbon (in a pure H plasma, S_H already holds the electron part).
    sigma_cx,C^q+  Charge exchange with C^q+ (Suno & Kato 2006).

The ADF21 tables cover 5-125 keV/amu, 1e18-1e21 m^-3 and T_e >= 100 eV, made for tokamak beams. Outside them
(beam_stopping_coefficient()):
    - T_e < 100 eV (all of this plasma): S_H is taken at 100 eV, and the change of the ground-state electron impact
      ionization rate from 100 eV to T_e (Voronov) is added. This assumes that the rest of S_H does not depend on T_e
      below 100 eV (the ion processes do not, since v_b >> the ion thermal speed).
    - E < 5 keV/amu (the 1/3 component, 4.1 keV/amu): S_H is taken at 5 keV/amu, and the change of the charge
      exchange and ion impact ionization rates (Janev & Smith, sigma v_b) from 5 keV/amu to E is added.
    - n_e < 1e18 m^-3: S_H is held at 1e18 m^-3, which is already the low-density limit.

stopping='analytic' keeps the previous ground-state cross sections instead of S_H, for comparison:
    alpha = n_D (sigma_cx,D + sigma_ii,D) + n_e <sigma v>_e(T_e) / v_b + sum_q n_C^q+ sigma_cx,C^q+
with sigma_cx,D from Janev & Smith 1993 and sigma_ii,D from IAEA APID vol. 4, Sec. 2.2.1.

The impurity is carbon in coronal equilibrium on each flux surface (OpenADAS ADF11 scd96_c and acd96_c), at the
local n_e and T_e. For a given Z_eff, the carbon and deuterium densities follow from quasi-neutrality with the
simulated density taken as the electron density:

    n_e = n_D + <Z> n_C,   Z_eff n_e = n_D + <Z^2> n_C   =>   n_C = n_e (Z_eff - 1) / (<Z^2> - <Z>)

The fast beam neutral is taken to hit plasma particles at rest. Ionization of the beam by the carbon ions is not
included. stopping='table' reproduces the int n dl comparison: one cross section, the full energy component only.

Measured shine-through fraction
-------------------------------
The fraction is calculated as in compare_to_simulation/experimental_data.py, from the raw SEE signals saved in
/home/sanwalka/shinethru/data/<shotnum>.pkl: the reference shot signal is scaled by the ratio of the NBI currents,
f = signal / scaled reference, clipped to 1, and set to 1 when the beam voltage is below 5 kV. The beam voltage and
currents are read from MDSplus.

Two corrections are made to the signals by default (load_measured_fraction()):
    - Offset: the pre-shot offset of each shot's signal is removed. experimental_data.py does not do this; on the
      in-vessel detectors the offset is ~5% of the flat-top signal.
    - Background: a signal that is not the transmitted beam (e.g. charge-exchange neutrals from the fast ions) is
      estimated from what is left in the plasma shot right after the beam turns off, beyond the current-scaled
      reference (estimate_background()), and removed from the plasma shot's signal during the whole beam. By
      default only on the in-vessel detectors (on the beam dump it is <1%). It is a lower bound, since the
      background has started to decay when it is measured.

The data is made up-down symmetric with the same function as the line-integrated density
(cql3d_vs_data.symmetrize_experimental_data()). It is the attenuation A = -ln f that is symmetrized, since that is
the quantity that is linear in the density. Its uncertainty is the ECH-only light term of experimental_data.py:
9% of A on the in-vessel detectors and 0.1% on the beam dump detectors, plus the uncertainty of the background where
it is removed. The cross section uncertainty (5%) is a property of the prediction, not the measurement, so it is not
included.
"""

import os
import pickle
from functools import lru_cache

import h5py
import numpy as np
import matplotlib.pyplot as plt
import MDSplus as mds
import scipy.constants as const
from scipy.interpolate import RegularGridInterpolator

import reduced_model_vs_data as rmd
from reduced_model_vs_data import cvd
from neutralizer_efficiency import SPECIES_MIX, component_neutral_fractions

plt.rcParams.update({'font.size': 20})

# OpenADAS ADF11 files for carbon (downloaded from https://open.adas.ac.uk/adf11)
adf11Dir = '/home/sanwalka/shinethru/lookup_tables/adf11'
scdFile = os.path.join(adf11Dir, 'scd96_c.dat')
acdFile = os.path.join(adf11Dir, 'acd96_c.dat')

# OpenADAS ADF21 effective beam stopping coefficient, H beam in an H plasma (downloaded from
# https://open.adas.ac.uk/adf21; data/ is not in git, as OpenADAS files may not be redistributed)
adf21File = '/home/sanwalka/shinethru/data/adf21/bms10#h_h1.dat'

# Secondary electron yield per beam atom vs the component energy, for the weights of the energy components
# (beam_component_weights()): 'molybdenum' (measured on Mo, see_yield_molybdenum()), 'velocity' (gamma ~ sqrt(E)),
# 'particles' (gamma constant) or 'power' (gamma ~ E)
defaultSeeYield = 'molybdenum'

# Electron emission yield of clean Mo under H+ and D+ impact, Ferron et al., J. Phys. D 14, 1707 (1981), Fig. 2,
# "this work" points (digitized 2026-12-16 from the figure, +-3%). The yield depends only on the projectile velocity
# (no isotope effect at equal velocity, Sec. 3.1), so the energies are per amu. [keV/amu]
ferronEnergyPerAmu = np.array([0.76, 1.26, 1.62, 2.68, 3.86, 5.04, 10.09, 19.99,      # D+
                               10.13, 15.1, 20.2, 30.5, 45.5])                        # H+
ferronYield = np.array([0.222, 0.277, 0.353, 0.488, 0.587, 0.729, 1.062, 1.398,
                        0.993, 1.280, 1.323, 1.538, 1.757])

# Shine-through lookup tables used to infer the line-integrated density, by NBI gas
lookupTableFiles = {'Hydrogen': '/home/sanwalka/shinethru/lookup_tables/shine_thru_table.npz',
                    'Deuterium': '/home/sanwalka/shinethru/lookup_tables/shine_thru_table_d.npz'}

# Beam particle mass by NBI gas [amu]
beamMasses = {'Hydrogen': 1.0, 'Deuterium': 2.0}

# Below this beam voltage there is no beam, and the shine-through fraction is set to 1 [V]
minBeamVoltage = 5e3

# Detectors with |impact parameter| above this are in the vessel, the others are on the beam dump [mm]
inVesselImpactParam = 110

# Uncertainty on the attenuation from ECH-only light, as a fraction of it (experimental_data.py)
echErrorInVessel = 0.09
echErrorBeamDump = 0.001

# Pre-shot window for the signal offsets [s]
offsetWindow = (-4e-3, -0.5e-3)

# Window after the beam turns off over which the background is averaged, from the turn-off, and its bin width [s]
backgroundWindow = (0.0, 0.15e-3)
backgroundBinWidth = 25e-6

#%% Atomic data

def cx_hydrogen(energy):
    """
    Charge exchange cross section of H(1s) on H+, H + H+ -> H+ + H.
    Janev & Smith, Atomic and Plasma-Material Interaction Data for Fusion vol. 4 (1993), as in aurora's
    js_sigma_cx_n1_q1(). It is the same for D on D+ at the same energy per amu.

    Parameters
    ----------
    energy : float or np.array
        Collision energy. [keV/amu]

    Returns
    -------
    sigma : float or np.array
        Cross section. [m^2]
    """

    A1, A2, A3, A4, A5, A6 = 3.2345, 2.3588e2, 3.8371e-2, 3.8068e-6, 1.1832e-10, 2.3713

    return 1e-20 * A1 * np.log(A2 / energy + A6) / (1 + A3 * energy + A4 * energy**3.5 + A5 * energy**5.4)

def ionization_by_protons(energy):
    """
    Cross section for ionization of H(1s) by H+, H + H+ -> H+ + H+ + e.
    IAEA Atomic and Plasma-Material Interaction Data for Fusion vol. 4, Sec. 2.2.1 (neutral_to_ion_cross_section()
    in shinethru_zeff_script.py).

    Parameters
    ----------
    energy : float or np.array
        Collision energy. [keV/amu]

    Returns
    -------
    sigma : float or np.array
        Cross section. [m^2]
    """

    a1, a2, a3, a4, a5, a6, a7, a8 = 12.899, 61.897, 9.2731e3, 4.9749e-4, 3.989e-2, -1.59, 3.1834, -3.7154

    return 1e-20 * a1 * ((np.exp(-a2 / energy) * np.log(1 + a3 * energy) / energy)
                         + (a4 * np.exp(-a5 * energy) / (energy**a6 + a7 * energy**a8)))

def electron_ionization_rate(Te):
    """
    Maxwellian rate coefficient for electron impact ionization of H(1s).
    Voronov, Atomic Data and Nuclear Data Tables 65, 1 (1997).

    Parameters
    ----------
    Te : float or np.array
        Electron temperature. [eV]

    Returns
    -------
    rate : float or np.array
        <sigma v>. [m^3/s]
    """

    dE, P, A, X, K = 13.6, 0.0, 0.291e-7, 0.232, 0.39

    U = dE / np.maximum(Te, 1e-3)

    return 1e-6 * A * (1 + P * np.sqrt(U)) * U**K * np.exp(-U) / (X + U)

def _suno_kato_1(E, a1, a2, a3, a4, a5, a6, a7, a8, a9):
    return a1 * np.exp(-(a2 / E)**a3) / (1 + (E / a4)**a5 + (E / a6)**a7 + (E / a8)**a9)

def _suno_kato_2(E, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14):
    return (_suno_kato_1(E, a1, a2, a3, a4, a5, a6, a7, a8, a9)
            + a10 * np.exp(-(a11 / E)**a12) / (1 + (E / a13)**a14))

def _suno_kato_3(E, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16):
    return (_suno_kato_1(E, a1, a2, a3, a4, a5, a6, a7, a8, a9)
            + a10 * np.exp(-(a11 / E)**a12) / (1 + (E / a13)**a14 + (E / a15)**a16))

def cx_carbon(charge, energy):
    """
    Charge exchange cross section of H(1s) on C^q+, C^q+ + H -> C^(q-1)+ + H+.
    Suno & Kato, Atomic Data and Nuclear Data Tables 92, 407 (2006) (c1_cx() to c6_cx() in
    shinethru_zeff_script.py).

    Parameters
    ----------
    charge : int
        Charge state q of the carbon ion, 0 to 6. Neutral carbon (q = 0) is given 0.
    energy : float or np.array
        Collision energy. [eV/amu]

    Returns
    -------
    sigma : float or np.array
        Cross section. [m^2]
    """

    E = energy

    if charge == 0:
        return np.zeros_like(np.asarray(E, dtype=float))
    if charge == 1:
        sigma = _suno_kato_1(E, 3.016e3, 2.941e6, 2.283e-1, 9.976e3, 2.911, 2.497e3, 1.604, 4.969e4, 4.98)
    elif charge == 2:
        sigma = _suno_kato_1(E, 3.719e1, 1.086e4, 3.514e-1, 3.785e4, 9.584e-1, 3.462e4, 3.442, 4.597e4, 8.611e-1)
    elif charge == 3:
        sigma = _suno_kato_2(E, 6.239e1, 1.873e4, 2.589e-1, 5.783e4, 4.767, 3.026e4, 1.492, 9.744e4, 4.254,
                             3.847e2, 1.946e2, -1.814e-1, 4.743e-3, 3.457e-1)
    elif charge == 4:
        sigma = _suno_kato_3(E, 9.6e1, 3.088e5, 1.218e-1, 7.784e4, 2.059, 6.458e4, 5.498, 9.596e4, 1.69,
                             1.27e2, 2.08e2, -2.589e-1, 2.83e2, -3.554e-1, 7.157e1, -1.956)
    elif charge == 5:
        sigma = _suno_kato_2(E, 1.397e2, 1.897e4, 2.697e-1, 5.814e4, 3.761, 3.211e4, 1.477, 9.75e4, 5.583,
                             9.227e2, 5.496e2, -4.044e-1, 7.59e-7, 1.755e-1)
    elif charge == 6:
        sigma = _suno_kato_2(E, 2.301e2, 5.983e3, 3.117e-1, 1.3e4, 6.613e-1, 7.299e4, 4.895, 2.1e4, 1.557,
                             3.355e-2, 1.8e5, -9.768e-2, 4.5e3, 3.584)
    else:
        raise ValueError(f'Carbon has no charge state {charge}')

    # The fits are in 1e-16 cm^2 = 1e-20 m^2
    return 1e-20 * sigma

def beam_velocity(beamEnergy, beamMass):
    """
    Speed of the beam neutrals. [m/s]

    Parameters
    ----------
    beamEnergy : float
        Beam energy. [eV]
    beamMass : float
        Beam particle mass. [amu]
    """

    return np.sqrt(2 * beamEnergy * const.e / (beamMass * const.atomic_mass))

def read_adf21(filename):
    """
    Read an ADAS ADF21 (effective beam stopping coefficient) file.

    The coefficient is S(E, n_e, T_e) = S2d(E, n_e) S1d(T_e) / S_ref: a table over beam energy and electron density at
    the reference temperature, times the temperature dependence at the reference energy and density.

    Returns
    -------
    data : dict
        'E'    : beam energies. [eV/amu]
        'ne'   : electron densities. [cm^-3]
        'S2d'  : S at the reference temperature, [ne x E]. [cm^3/s]
        'Te'   : temperatures. [eV]
        'S1d'  : S at the reference energy and density, [Te]. [cm^3/s]
        'Sref' : S at the reference energy, density and temperature. [cm^3/s]
        'Tref', 'Eref', 'nref' : the reference temperature [eV], energy [eV/amu] and density [cm^-3].
    """

    def value(line, key):
        return float(line.split(key + '=')[1].split()[0])

    def read_numbers(lines, start, count):
        numbers = []
        i = start
        while len(numbers) < count:
            numbers.extend(float(x) for x in lines[i].split())
            i += 1
        return np.array(numbers), i

    with open(filename) as f:
        lines = f.readlines()

    # Line 0: '    1 /SCREF=1.033E-07 /SPEC=H ...' (SVREF in some files)
    sref = value(lines[0], 'SCREF') if 'SCREF=' in lines[0] else value(lines[0], 'SVREF')

    # Line 2: 'nE nne /TREF=...'
    nE, nne = (int(x) for x in lines[2].split()[:2])
    tref = value(lines[2], 'TREF')

    E, i = read_numbers(lines, 4, nE)
    ne, i = read_numbers(lines, i, nne)
    S2d, i = read_numbers(lines, i + 1, nE * nne)

    # 'nTe /EREF=... /NREF=...'
    nTe = int(lines[i + 1].split()[0])
    eref = value(lines[i + 1], 'EREF')
    nref = value(lines[i + 1], 'NREF')
    Te, i = read_numbers(lines, i + 3, nTe)
    S1d, i = read_numbers(lines, i + 1, nTe)

    return {'E': E, 'ne': ne, 'S2d': S2d.reshape(nne, nE), 'Te': Te, 'S1d': S1d, 'Sref': sref,
            'Tref': tref, 'Eref': eref, 'nref': nref}

@lru_cache(maxsize=None)
def _adf21_interpolators(filename=adf21File):
    """
    Interpolators of log S over (log n_e, log E) and over log T_e, and the grid limits, for beam_stopping_coefficient().
    """

    data = read_adf21(filename)

    logS2d = RegularGridInterpolator((np.log(data['ne']), np.log(data['E'])), np.log(data['S2d']))
    logS1d = lambda logT: np.interp(logT, np.log(data['Te']), np.log(data['S1d']))

    return logS2d, logS1d, data

def _ion_stopping_rate(energyPerAmu):
    """
    Ground-state charge exchange plus ion impact ionization rate, (sigma_cx + sigma_ii) v_b, of an H atom on H+ at
    the given energy [eV/amu]. [m^3/s]
    """

    return ((cx_hydrogen(energyPerAmu / 1e3) + ionization_by_protons(energyPerAmu / 1e3))
            * beam_velocity(energyPerAmu, 1.0))

def beam_stopping_coefficient(energyPerAmu, ne, Te, filename=adf21File):
    """
    Effective beam stopping coefficient of an H beam in an H plasma, from ADAS ADF21, per electron:
    dN/dl = -n_e S N / v_b. Extended below the table's temperature and energy ranges as in the module docstring.

    Parameters
    ----------
    energyPerAmu : float
        Beam energy. [eV/amu]
    ne : np.array
        Electron density. [m^-3]
    Te : np.array
        Electron temperature. [eV]
    filename : str
        ADF21 file. Default is adf21File.

    Returns
    -------
    S : np.array
        Stopping coefficient. [m^3/s]
    """

    logS2d, logS1d, data = _adf21_interpolators(filename)

    ne = np.atleast_1d(np.asarray(ne, dtype=float))
    Te = np.atleast_1d(np.asarray(Te, dtype=float))

    # Clip to the table
    E = np.clip(energyPerAmu, data['E'][0], data['E'][-1])
    neCm3 = np.clip(ne * 1e-6, data['ne'][0], data['ne'][-1])
    TeTable = np.clip(Te, data['Te'][0], data['Te'][-1])

    points = np.column_stack([np.log(neCm3), np.full(neCm3.shape, np.log(E))])
    S = np.exp(logS2d(points) + logS1d(np.log(TeTable)) - np.log(data['Sref'])) * 1e-6   # [m^3/s]

    # Below the table temperature: the ground-state electron impact ionization drops from its value at the table edge
    S = S + electron_ionization_rate(Te) - electron_ionization_rate(TeTable)

    # Below the table energy: the ground-state charge exchange and ion impact ionization change from the table edge
    if energyPerAmu < data['E'][0]:
        S = S + _ion_stopping_rate(energyPerAmu) - _ion_stopping_rate(data['E'][0])

    return S

def see_yield_molybdenum(energyPerAmu):
    """
    Kinetic electron emission yield of molybdenum (the SEE detector emitters) per incident H or D atom: a cubic fit in
    log-log to the data of Ferron et al. 1981 (ferronEnergyPerAmu, ferronYield; rms residual 3%), held at its end
    values outside 0.76-45.5 keV/amu.

    The data are for ions on a sputter-cleaned surface. At these energies the yield is kinetic emission, so it is
    nearly the same for the beam's neutral atoms; a contaminated surface changes the absolute yield, but only the
    energy dependence is used here.

    Parameters
    ----------
    energyPerAmu : float or np.array
        Projectile energy. [eV/amu]

    Returns
    -------
    gamma : float or np.array
        Electrons per incident atom.
    """

    fit = np.polyfit(np.log10(ferronEnergyPerAmu), np.log10(ferronYield), 3)
    E = np.clip(np.asarray(energyPerAmu, dtype=float) / 1e3, ferronEnergyPerAmu.min(), ferronEnergyPerAmu.max())

    return 10**np.polyval(fit, np.log10(E))

def beam_component_weights(beamVoltage, gasType, speciesMix=SPECIES_MIX, seeYield=defaultSeeYield):
    """
    Energies of the beam energy components and their shares of the reference-shot SEE signal.

    Component j (= 1, 2, 3) comes from the D_j+ ions, current fraction c_j of the extracted beam, which break up into
    j atoms of energy e V_b / j. The neutral atoms per extracted charge are j c_j F0(e V_b / j), and the signal per atom
    is the secondary electron yield gamma:
        'molybdenum': gamma(E/j) measured on Mo (see_yield_molybdenum(); default).
        'velocity'  : gamma ~ v ~ (E/j)^1/2 (kinetic emission ~ electronic stopping power ~ v).
        'particles' : gamma constant.
        'power'     : gamma ~ E/j, i.e. signal ~ neutral power.

    Parameters
    ----------
    beamVoltage : float
        Beam voltage. [V]
    gasType : str
        NBI gas, 'Hydrogen' or 'Deuterium'.
    speciesMix : tuple
        Current fractions of the X+, X2+, X3+ ions. Default is SPECIES_MIX = (0.70, 0.25, 0.05).
    seeYield : str
        'molybdenum', 'velocity', 'particles' or 'power'. Default is defaultSeeYield.

    Returns
    -------
    energies : np.array
        Beam energy of each component. [eV]
    weights : np.array
        Share of each component in the reference signal (sums to 1).
    """

    j = np.arange(1, len(speciesMix) + 1)
    F0 = component_neutral_fractions(beamVoltage, gasType, len(speciesMix))

    energyPerAmu = beamVoltage / j / beamMasses.get(gasType, 1.0)
    yieldPerAtom = {'molybdenum': see_yield_molybdenum(energyPerAmu), 'velocity': j**-0.5,
                    'particles': np.ones(len(j)), 'power': 1.0 / j}
    if seeYield not in yieldPerAtom:
        raise ValueError(f"seeYield must be one of {list(yieldPerAtom)}, not {seeYield!r}")

    weights = j * np.asarray(speciesMix) * F0 * yieldPerAtom[seeYield]

    return beamVoltage / j, weights / weights.sum()

def lookup_table_cross_section(beamVoltage, gasType):
    """
    The stopping cross section assumed by the shine-through lookup table that turns the measured fraction into
    int n dl. The table is f = exp(-sigma int n dl) at each beam voltage, so sigma is read off it directly.

    Parameters
    ----------
    beamVoltage : float
        Beam voltage. [V]
    gasType : str
        NBI gas, 'Hydrogen' or 'Deuterium'.

    Returns
    -------
    sigma : float
        Stopping cross section of the table. [m^2]
    """

    table = np.load(lookupTableFiles[gasType])
    shineThruTable = table['shineThruTable']
    lineDensScanArr = table['lineDensScanArr']
    nbiVoltageScanArr = table['nbiVoltageScanArr']

    # Same voltage column as experimental_data.py uses
    column = shineThruTable[:, np.argmin(np.abs(nbiVoltageScanArr - beamVoltage))]

    # Only use the well conditioned part of the table
    good = (column > 1e-3) & (column < 0.999)

    return float(np.median(-np.log(column[good]) / lineDensScanArr[good]))

#%% Coronal equilibrium of carbon

def read_adf11(filename):
    """
    Read an OpenADAS ADF11 file (as read_adf11() in shinethru_zeff_script.py).

    Returns
    -------
    atomData : dict
        'logNe'   : log10 of the electron densities. [cm^-3]
        'logTe'   : log10 of the electron temperatures. [eV]
        'logRate' : log10 of the rate coefficients [block x density x temperature]. [cm^3/s]
                    Block z (0-indexed) is ionization of C^z+ (scd) or recombination of C^(z+1)+ (acd).
    """

    with open(filename) as f:
        lines = f.readlines()

    header = lines[0].split()
    nBlocks, nNe, nTe = int(header[0]), int(header[1]), int(header[2])

    # Every number after the dashed line under the header, skipping the dashed block headers and the comments
    numbers = []
    for line in lines[2:]:
        if line.lstrip().startswith('-') and '/' in line:
            continue
        if line.startswith('C'):
            break
        numbers.extend(float(x) for x in line.split())

    numbers = np.array(numbers)
    logNe = numbers[:nNe]
    logTe = numbers[nNe:nNe + nTe]

    # In each block the density varies fastest
    rates = numbers[nNe + nTe:nNe + nTe + nBlocks * nNe * nTe]
    logRate = rates.reshape(nBlocks, nTe, nNe).transpose(0, 2, 1)

    return {'logNe': logNe, 'logTe': logTe, 'logRate': logRate}

@lru_cache(maxsize=None)
def _coronal_interpolators():
    """
    Interpolators of log10 of the ionization and recombination rates of carbon in (log10 n_e, log10 T_e).
    """

    scd = read_adf11(scdFile)
    acd = read_adf11(acdFile)

    ionization = [RegularGridInterpolator((scd['logNe'], scd['logTe']), scd['logRate'][z])
                  for z in range(scd['logRate'].shape[0])]
    recombination = [RegularGridInterpolator((acd['logNe'], acd['logTe']), acd['logRate'][z])
                     for z in range(acd['logRate'].shape[0])]

    return ionization, recombination, scd['logNe'], scd['logTe']

def coronal_fractions(Te, ne):
    """
    Fractional abundances of the charge states of carbon in coronal equilibrium.

    In coronal equilibrium each pair of neighbouring charge states balances ionization against recombination,
    n_(z+1) / n_z = S_z / alpha_(z+1), with the rates of OpenADAS at the local n_e and T_e (held at the edge of the
    tables outside them).

    Parameters
    ----------
    Te : np.array
        Electron temperature. [eV]
    ne : np.array
        Electron density. [m^-3]

    Returns
    -------
    fz : np.array
        Fraction of carbon in each charge state [point x charge state 0 to 6]. Sums to 1.
    """

    ionization, recombination, logNeGrid, logTeGrid = _coronal_interpolators()

    Te = np.atleast_1d(np.asarray(Te, dtype=float))
    ne = np.atleast_1d(np.asarray(ne, dtype=float))

    logTe = np.clip(np.log10(np.maximum(Te, 1e-3)), logTeGrid[0], logTeGrid[-1])
    # m^-3 to cm^-3
    logNe = np.clip(np.log10(np.maximum(ne, 1.0) / 1e6), logNeGrid[0], logNeGrid[-1])
    points = np.column_stack((logNe, logTe))

    # log10 of the abundance relative to neutral carbon
    logFz = np.zeros(shape=(len(Te), len(ionization) + 1))
    for z in range(len(ionization)):
        logFz[:, z + 1] = logFz[:, z] + ionization[z](points) - recombination[z](points)

    # Normalize without overflowing
    logFz -= np.max(logFz, axis=1, keepdims=True)
    fz = 10**logFz

    return fz / np.sum(fz, axis=1, keepdims=True)

def carbon_composition(ne, Te, zeff):
    """
    Deuterium and carbon densities that give the requested Z_eff at the electron density ne, with carbon in coronal
    equilibrium.

    Where the carbon is too weakly ionized to reach the requested Z_eff (<Z^2> - <Z> -> 0 as T_e -> 0), the carbon
    density is capped at n_e / <Z> (no deuterium left), so the Z_eff reached there is lower than requested.

    Parameters
    ----------
    ne, Te, zeff : np.array
        Electron density [m^-3], electron temperature [eV] and Z_eff at each point.

    Returns
    -------
    comp : dict
        'nD'       : deuterium density. [m^-3]
        'nC'       : total carbon density. [m^-3]
        'fz'       : coronal fractions of carbon [point x charge state].
        'meanZ'    : mean charge of carbon <Z>.
        'zeff'     : Z_eff reached.
    """

    ne = np.asarray(ne, dtype=float)
    zeff = np.broadcast_to(np.asarray(zeff, dtype=float), ne.shape)

    fz = coronal_fractions(Te, ne)
    charges = np.arange(fz.shape[1])
    meanZ = fz @ charges
    meanZ2 = fz @ charges**2

    with np.errstate(divide='ignore', invalid='ignore'):
        nC = np.where(zeff > 1, ne * (zeff - 1) / (meanZ2 - meanZ), 0.0)
        nCMax = np.where(meanZ > 0, ne / meanZ, 0.0)
    nC = np.nan_to_num(np.minimum(nC, nCMax), nan=0.0, posinf=0.0)

    nD = ne - meanZ * nC

    with np.errstate(divide='ignore', invalid='ignore'):
        zeffReached = np.where(ne > 0, (nD + meanZ2 * nC) / ne, 1.0)

    return {'nD': nD, 'nC': nC, 'fz': fz, 'meanZ': meanZ, 'zeff': zeffReached}

def attenuation_coefficient(ne, Te, zeff, beamEnergy, beamMass, stopping='plasma', tableCrossSection=None):
    """
    Attenuation coefficient alpha of the beam neutrals, dN/dl = -alpha N.

    Parameters
    ----------
    ne, Te, zeff : np.array
        Electron density [m^-3], electron temperature [eV] and Z_eff at each point.
    beamEnergy : float
        Beam energy. [eV]
    beamMass : float
        Beam particle mass. [amu]
    stopping : str
        'plasma'   : ADAS ADF21 beam stopping for the deuterium, plus carbon charge exchange (module docstring).
        'analytic' : ground-state cross sections instead of ADF21 (the previous model, for comparison).
        'table'    : alpha = sigma_table n_e, the cross section assumed by the lookup table (Z_eff ignored). This
                     reproduces the line-integrated density comparison.
        Default is 'plasma'.
    tableCrossSection : float
        Cross section of the lookup table, needed for stopping='table'. [m^2]

    Returns
    -------
    alpha : np.array
        Attenuation coefficient. [m^-1]
    comp : dict
        Plasma composition from carbon_composition() (Z_eff = 1 for stopping='table').
    """

    ne = np.asarray(ne, dtype=float)

    if stopping == 'table':
        return tableCrossSection * ne, carbon_composition(ne, Te, np.ones_like(ne))

    comp = carbon_composition(ne, Te, zeff)

    energyPerAmu = beamEnergy / beamMass  # [eV/amu]
    vBeam = beam_velocity(beamEnergy, beamMass)

    if stopping == 'plasma':
        # S_H holds the electrons that come with the deuterium; the carbon's electrons only ionize
        alpha = (comp['nD'] * beam_stopping_coefficient(energyPerAmu, ne, Te)
                 + (ne - comp['nD']) * electron_ionization_rate(Te)) / vBeam
    elif stopping == 'analytic':
        alpha = comp['nD'] * (cx_hydrogen(energyPerAmu / 1e3) + ionization_by_protons(energyPerAmu / 1e3))
        alpha = alpha + ne * electron_ionization_rate(Te) / vBeam
    else:
        raise ValueError(f"stopping must be 'plasma', 'analytic' or 'table', not {stopping!r}")

    for q in range(1, comp['fz'].shape[1]):
        alpha = alpha + comp['nC'] * comp['fz'][:, q] * cx_carbon(q, energyPerAmu)

    return alpha, comp

#%% Measured shine-through fraction

def load_nbi_data(shotnum, refShotnum=None):
    """
    NBI voltage and currents of the plasma and reference shots from MDSplus.

    Parameters
    ----------
    shotnum : int
        Plasma shot.
    refShotnum : int
        Reference (no plasma) shot.
        Default is None, which uses diag.shinethru.ref_shotnum of the plasma shot.

    Returns
    -------
    nbi : dict
        'refShotnum', 'gasType', 'time' [s], 'voltage' [V], 'current' [A], 'refTime' [s], 'refCurrent' [A]
    """

    tree = mds.Tree('wham', shotnum)

    if refShotnum is None:
        refShotnum = int(tree.getNode('diag.shinethru.ref_shotnum').data())

    try:
        gasType = str(tree.getNode('nbi.gas_type').data())
    except Exception:
        print('Could not read nbi.gas_type, assuming Hydrogen (as experimental_data.py does)')
        gasType = 'Hydrogen'

    voltageNode = tree.getNode('nbi.v_beam')
    currentNode = tree.getNode('nbi.i_beam')

    nbi = {'refShotnum': refShotnum,
           'gasType': gasType,
           'time': voltageNode.dim_of().data(),
           'voltage': voltageNode.getData().data(),
           'currentTime': currentNode.dim_of().data(),
           'current': currentNode.getData().data()}
    tree.close()

    refTree = mds.Tree('wham', refShotnum)
    refCurrentNode = refTree.getNode('nbi.i_beam')
    nbi['refTime'] = refCurrentNode.dim_of().data()
    nbi['refCurrent'] = refCurrentNode.getData().data()
    refTree.close()

    return nbi

def signal_offset(detDict, key='raw_signal', window=offsetWindow):
    """
    Pre-shot offset of a detector signal: the mean of the full-rate signal over window, before the beam. [A]

    The 10 kHz signals of experimental_data.py are not corrected for it (their pre-shot values are clipped at 1e-6),
    so it is taken from the full-rate signal.

    Parameters
    ----------
    detDict : dict
        Detector dictionary from the shot's pickle.
    key : str
        'raw_signal' (plasma shot) or 'ref_raw_signal' (reference shot).
    window : tuple of float
        Pre-shot window. [s]
    """

    timeArr = detDict['time_arr']
    inWindow = (timeArr >= window[0]) & (timeArr < window[1])

    return float(np.mean(detDict[key][inWindow]))

def bin_average(timeArr, signal, edges):
    """
    Average of signal in each bin between edges.
    """

    idx = np.digitize(timeArr, edges) - 1
    good = (idx >= 0) & (idx < len(edges) - 1)
    total = np.bincount(idx[good], weights=signal[good], minlength=len(edges) - 1)
    count = np.bincount(idx[good], minlength=len(edges) - 1)

    with np.errstate(invalid='ignore'):
        return total / count

def beam_turn_off_time(nbi):
    """
    End of the beam: the last time the beam voltage of the plasma shot is above minBeamVoltage. [s]
    """

    return float(nbi['time'][nbi['voltage'] > minBeamVoltage][-1])

def estimate_background(detDict, nbi, window=backgroundWindow, binWidth=backgroundBinWidth):
    """
    Estimate the part of a detector's plasma-shot signal that is not the transmitted beam (e.g. charge-exchange
    neutrals from the fast ions), from the signal left right after the beam turns off.

    After turn-off the beam's own tail is removed with the reference shot scaled by the ratio of the beam currents,
    and what is left is the background:

        B = < (S_plasma - offset) - (S_ref - offset_ref) I_plasma / I_ref >,  averaged over window after turn-off.

    B is taken to be the background during the beam as well. The background decays once the beam is off (~0.4 ms
    for 260709060), so this is a lower bound on it. The plasma attenuates the low-energy beam tail more than the
    flat-top beam, so the reference over-subtracts the tail, which also makes it a lower bound.

    Parameters
    ----------
    detDict : dict
        Detector dictionary from the shot's pickle (needs the full-rate 'raw_signal' and 'ref_raw_signal').
    nbi : dict
        NBI data from load_nbi_data().
    window : tuple of float
        Averaging window, from the beam turn-off. [s]
    binWidth : float
        Bin width of the averaging; the uncertainty is the standard error of the bins. [s]

    Returns
    -------
    background : float
        Background signal. [A]
    backgroundSigma : float
        Its uncertainty (standard error over the bins). [A]
    """

    tOff = beam_turn_off_time(nbi)
    edges = np.arange(tOff + window[0], tOff + window[1] + binWidth / 2, binWidth)

    timeArr = detDict['time_arr']
    plasmaSignal = detDict['raw_signal'] - signal_offset(detDict, 'raw_signal')
    refSignal = detDict['ref_raw_signal'] - signal_offset(detDict, 'ref_raw_signal')

    current = bin_average(nbi['currentTime'], nbi['current'], edges)
    refCurrent = bin_average(nbi['refTime'], nbi['refCurrent'], edges)

    excess = bin_average(timeArr, plasmaSignal, edges) - bin_average(timeArr, refSignal, edges) * current / refCurrent
    excess = excess[np.isfinite(excess)]

    return float(np.mean(excess)), float(np.std(excess, ddof=1) / np.sqrt(len(excess)))

def shinethru_fraction(detDict, nbi, subtractOffset=True, background=0.0):
    """
    Measured shine-through fraction of one detector.

    It is calculated as in compute_single_detector_see_density() of experimental_data.py (reference scaled by the
    ratio of the beam currents, clipped to 1, set to 1 without beam), with two optional corrections to the signals:
    the pre-shot offsets of both shots are removed, and a background is removed from the plasma shot's signal.

    Parameters
    ----------
    detDict : dict
        Detector dictionary from the shot's pickle.
    nbi : dict
        NBI data from load_nbi_data().
    subtractOffset : bool
        Remove the pre-shot offsets (signal_offset()) of both shots. Default is True.
        False reproduces experimental_data.py.
    background : float
        Background removed from the plasma shot's signal, see estimate_background(). [A] Default is 0.

    Returns
    -------
    fraction : np.array
        Shine-through fraction on the detector's slow timebase (time_arr_slow). None if it has no signal.
    signal : np.array
        The corrected plasma-shot signal it is calculated from. [A]
    """

    if detDict['raw_node'] == 'nc':
        return None, None

    signal = np.array(detDict['raw_signal_slow'], dtype=float)
    refSignal = np.array(detDict['ref_raw_signal_slow'], dtype=float)
    timeArr = detDict['time_arr_slow']

    if subtractOffset:
        signal -= signal_offset(detDict, 'raw_signal')
        refSignal -= signal_offset(detDict, 'ref_raw_signal')

    signal -= background

    voltage = np.interp(timeArr, nbi['time'], nbi['voltage'])
    current = np.interp(timeArr, nbi['currentTime'], nbi['current'])
    refCurrent = np.interp(timeArr, nbi['refTime'], nbi['refCurrent'])

    # Scale the reference signal by the ratio of the NBI currents
    with np.errstate(divide='ignore', invalid='ignore'):
        refSignal *= current / refCurrent

    signal[signal <= 0] = 1e-6
    refSignal[~(refSignal > 0)] = 1e-6

    fraction = np.abs(signal / refSignal)
    fraction[fraction >= 1] = 1
    fraction[voltage < minBeamVoltage] = 1

    return fraction, signal

def load_measured_fraction(shotnum, detectorsToDrop=None, refShotnum=None, symmetrize=True, subtractOffset=True,
                           subtractBackground=True, backgroundDetectors='in_vessel', backgroundWindow=backgroundWindow,
                           nbi=None):
    """
    Measured shine-through fraction of every detector, with the bad detectors discarded and the data made up-down
    symmetric.

    The returned detector dictionaries hold the attenuation A = -ln f under 'line_integrated_density' (and its
    uncertainty under 'line_integrated_density_sigma'), so that the functions written for the line-integrated
    density (cvd.symmetrize_experimental_data(), rmd.experimental_arrays()) work on it unchanged. The unsymmetrized
    fraction is kept under 'shinethru_fraction', and the background under 'background' and 'background_sigma' [A]
    (with 'background_subtracted' saying whether it was removed).

    The uncertainty on A is the ECH-only light term of experimental_data.py (9% of A in the vessel, 0.1% on the
    beam dump) and, where a background is removed, its uncertainty, in quadrature.

    Parameters
    ----------
    shotnum : int
        Shot number.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data.
        Default is None, which discards rmd.defaultDetectorsToDrop.
    refShotnum : int
        Reference shot. Default is None, which uses the one stored in MDSplus for this shot.
    symmetrize : bool
        Make the attenuation up-down symmetric. Default is True.
    subtractOffset : bool
        Remove the pre-shot signal offsets. Default is True.
    subtractBackground : bool
        Remove the background estimated after the beam turns off (estimate_background()). Default is True.
    backgroundDetectors : str
        Which detectors the background is removed from: 'in_vessel' or 'all'. Default is 'in_vessel'.
        It is estimated (and stored) for every detector either way.
    backgroundWindow : tuple of float
        Averaging window of the background, from the beam turn-off. [s]
    nbi : dict
        NBI data from load_nbi_data(), so it is not read again. Default is None, which reads it.

    Returns
    -------
    detDictList : list
        Detector dictionaries (copies of the ones in the pickle).
    nbi : dict
        NBI data from load_nbi_data(), with the beam turn-off time under 'tOff'. [s]
    """

    if detectorsToDrop is None:
        detectorsToDrop = rmd.defaultDetectorsToDrop

    if backgroundDetectors not in ('in_vessel', 'all'):
        raise ValueError(f"backgroundDetectors must be 'in_vessel' or 'all', not {backgroundDetectors}")

    pickleFile = f'/home/sanwalka/shinethru/data/{shotnum}.pkl'
    if not os.path.isfile(pickleFile):
        # Runs experimental_data.py, which saves the raw signals
        rmd.load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop)

    with open(pickleFile, 'rb') as f:
        detDictList = [dict(detDict) for detDict in pickle.load(f)]

    if nbi is None:
        nbi = load_nbi_data(shotnum, refShotnum)
    nbi['tOff'] = beam_turn_off_time(nbi)

    for i, detDict in enumerate(detDictList):

        inVessel = np.abs(detDict['beam_pos'][1]) > inVesselImpactParam

        background, backgroundSigma = 0.0, 0.0
        if detDict['raw_node'] != 'nc':
            background, backgroundSigma = estimate_background(detDict, nbi, window=backgroundWindow)
        detDict['background'] = background
        detDict['background_sigma'] = backgroundSigma

        applyBackground = subtractBackground and (inVessel or backgroundDetectors == 'all')
        detDict['background_subtracted'] = applyBackground

        fraction, signal = shinethru_fraction(detDict, nbi, subtractOffset=subtractOffset,
                                              background=background if applyBackground else 0.0)
        detDict['shinethru_fraction'] = fraction

        if fraction is None or i in detectorsToDrop:
            detDict['line_integrated_density'] = None
            detDict['line_integrated_density_sigma'] = None
            continue

        attenuation = -np.log(fraction)
        sigma = (echErrorInVessel if inVessel else echErrorBeamDump) * attenuation
        if applyBackground:
            # Only where there is beam (elsewhere the signal is clipped and f = 1)
            backgroundTerm = np.where(fraction < 1, backgroundSigma / signal, 0.0)
            sigma = np.sqrt(sigma**2 + backgroundTerm**2)

        detDict['line_integrated_density'] = attenuation
        detDict['line_integrated_density_sigma'] = sigma

    for i in detectorsToDrop:
        print(f"Discarding detector index {i} ({detDictList[i]['impact_param_vertical']/10:.2f} cm)")

    if symmetrize:
        detDictList = cvd.symmetrize_experimental_data(detDictList)

    return detDictList, nbi

#%% Predicted shine-through fraction

def load_plasma_profiles(simulationName, simulation_directory=None):
    """
    Simulation data of rmd.load_simulation(), plus the electron temperature and the Z_eff of the run.

    Adds to the dict
    ----------------
    'Te'      : electron temperature [time x R], constant along each flux surface. [eV]
    'Zeff'    : Z_eff of the run, an array over R if the output has a 'Zeff' dataset, otherwise a scalar.
    'Z_IMP'   : charge of the run's impurity species.
    """

    sim = rmd.load_simulation(simulationName, simulation_directory)

    with h5py.File(rmd.simulation_output_path(simulationName, simulation_directory), 'r') as f:
        sim['Te'] = f['Te'][:] * 1e3
        sim['Zeff'] = f['Zeff'][:] if 'Zeff' in f else float(f.attrs.get('Zeff', 1.0))
        sim['Z_IMP'] = float(f.attrs.get('Z_IMP', np.nan))

    return sim

def zeff_function(zeff, sim, timeIdx):
    """
    Turn a Z_eff specification into a function of the midplane radius of the flux surface.

    Parameters
    ----------
    zeff : None, float, np.array or callable
        None     : the Z_eff of the simulation.
        float    : the same Z_eff on every flux surface.
        np.array : Z_eff on the radial bins of the simulation (sim['R']), or [time x R].
        callable : zeff(R), with R the midplane radius [m].

    Returns
    -------
    func : callable
        func(R) gives Z_eff at the midplane radii R [m].
    """

    if zeff is None:
        zeff = sim['Zeff']

    if callable(zeff):
        return lambda R: np.asarray(zeff(np.asarray(R, dtype=float)), dtype=float)

    zeff = np.asarray(zeff, dtype=float)

    if zeff.ndim == 0:
        return lambda R: np.full(np.shape(R), float(zeff))

    if zeff.ndim == 2:
        zeff = zeff[timeIdx]

    return lambda R: np.interp(R, sim['R'], zeff)

def edge_zeff_profile(zeffCore, zeffEdge, rInner, rOuter):
    """
    Z_eff that is zeffCore inside rInner and rises linearly to zeffEdge at rOuter (held beyond), in midplane radius.
    To try impurities that are concentrated at the edge.

    Parameters
    ----------
    zeffCore, zeffEdge : float
        Z_eff in the core and at the edge.
    rInner, rOuter : float
        Midplane radii where the rise starts and ends. [m]
    """

    return lambda R: np.interp(R, [rInner, rOuter], [zeffCore, zeffEdge])

def predicted_fraction(sim, timeIdx, detDictList, beamEnergy, beamMass, zeff=None, stopping='plasma',
                       tableCrossSection=None, components=None):
    """
    Shine-through fraction predicted from the simulation profiles, for every detector.

    With several beam energy components, f = sum_j w_j exp(-A_j), each A_j with the cross sections at its energy.

    The density along each line of sight is that of the synthetic diagnostic (rmd.density_interpolator()), and T_e
    and Z_eff are those of the flux surface through each point (midplane radius r sqrt(b(z))).

    Parameters
    ----------
    sim : dict
        Simulation data from load_plasma_profiles().
    timeIdx : int
        Simulation time index.
    detDictList : list
        Detector dictionaries.
    beamEnergy : float
        Full beam energy. [eV]
    beamMass : float
        Beam particle mass. [amu]
    zeff : see zeff_function()
    stopping : str
        'plasma', 'analytic' or 'table' (see attenuation_coefficient()).
    tableCrossSection : float
        Cross section of the lookup table. [m^2]
    components : tuple of np.array
        (energies [eV], weights) of the beam energy components, from beam_component_weights(). Default is None, which
        is the full energy component alone.

    Returns
    -------
    fraction : np.array
        Predicted shine-through fraction of each detector.
    lineDensity : np.array
        int n_e dl of each detector. [m^-2]
    """

    if components is None:
        components = (np.array([beamEnergy]), np.array([1.0]))
    energies, weights = components

    densFunc = rmd.density_interpolator(sim)
    zeffFunc = zeff_function(zeff, sim, timeIdx)

    fraction = np.zeros(len(detDictList))
    lineDensity = np.zeros(len(detDictList))

    for i, detDict in enumerate(detDictList):

        # Line of sight points (r, z) [mm] to [m]
        r, z = detDict['los_rz'] / 1e3
        spacing = np.hypot(r[1] - r[0], z[1] - z[0])

        ne = densFunc(r, z)[:, timeIdx]

        # Flux surface through each point
        rMid = r * np.sqrt(rmd.mirror_ratio(z, sim))
        Te = np.interp(rMid, sim['R'], sim['Te'][timeIdx])

        zeffLos = zeffFunc(rMid)

        for energy, weight in zip(energies, weights):
            alpha, _ = attenuation_coefficient(ne, Te, zeffLos, energy, beamMass,
                                               stopping=stopping, tableCrossSection=tableCrossSection)
            fraction[i] += weight * np.exp(-np.trapezoid(alpha, dx=spacing))
        lineDensity[i] = np.trapezoid(ne, dx=spacing)

    return fraction, lineDensity

def default_cases(sim):
    """
    The cases compared when none are given: the lookup table cross section; ADAS plasma stopping without impurities,
    first with the full energy component alone and then with all three; and with the Z_eff of the simulation (as
    carbon), all three components.
    """

    zeffLabel = 'profile' if np.ndim(sim['Zeff']) else f"{sim['Zeff']:g}"

    return [{'label': r'Lookup table $\sigma$ (as for $\int n \cdot dl$)', 'stopping': 'table', 'zeff': 1.0},
            {'label': r'ADAS, Z$_{eff}$ = 1, full energy only', 'stopping': 'plasma', 'zeff': 1.0,
             'beamComponents': False},
            {'label': r'ADAS, Z$_{eff}$ = 1, E, E/2, E/3', 'stopping': 'plasma', 'zeff': 1.0},
            {'label': r'ADAS, Z$_{eff}$ = ' + zeffLabel + ' (C), E, E/2, E/3', 'stopping': 'plasma', 'zeff': None}]

def measured_at_time(shotnum, timeToPlotExp, detectorsToDrop=None, refShotnum=None, subtractOffset=True,
                     subtractBackground=True, backgroundDetectors='in_vessel', nbi=None):
    """
    Measured (symmetrized) shine-through fraction of one shot at one time, with and without the corrections.

    Parameters
    ----------
    shotnum : int
        Shot number.
    timeToPlotExp : float
        Experimental time; the closest one is used. [s]
    detectorsToDrop, refShotnum, subtractOffset, subtractBackground, backgroundDetectors, nbi :
        See load_measured_fraction().

    Returns
    -------
    measuredData : dict, the detectors with data sorted by impact parameter
        'detectors'           : detector indices (in detDictList).
        'impactParams'        : impact parameters. [m]
        'measured'            : shine-through fraction (with the corrections asked for).
        'sigmaThick'          : its 1 sigma uncertainty.
        'sigmaThin'           : 3 sigma.
        'measuredUncorrected' : without the corrections (as experimental_data.py).
        'backgroundRatio'     : background / offset-corrected signal at tExp (0 where none was removed).
        'tExp' [s], 'beamVoltage' [V], 'gasType', 'corrected', 'title', 'label', 'saveStem'
    """

    if detectorsToDrop is None:
        detectorsToDrop = rmd.defaultDetectorsToDrop

    detDictList, nbi = load_measured_fraction(shotnum, detectorsToDrop=detectorsToDrop, refShotnum=refShotnum,
                                              subtractOffset=subtractOffset, subtractBackground=subtractBackground,
                                              backgroundDetectors=backgroundDetectors, nbi=nbi)

    # Attenuation [detector x expTime], only the detectors with data
    expTimeArr, expAttenuation, expAttenuationSigma, dataPresent = rmd.experimental_arrays(detDictList)
    expIdx = np.argmin(np.abs(expTimeArr - timeToPlotExp))
    tExp = expTimeArr[expIdx]

    measured = np.exp(-expAttenuation[:, expIdx])
    measuredSigma = measured * expAttenuationSigma[:, expIdx]

    # The same without the corrections, as experimental_data.py calculates it
    corrected = subtractOffset or subtractBackground
    uncorrectedList, _ = load_measured_fraction(shotnum, detectorsToDrop=detectorsToDrop, subtractOffset=False,
                                                subtractBackground=False, nbi=nbi)
    _, uncorrectedAttenuation, _, _ = rmd.experimental_arrays(uncorrectedList)
    measuredUncorrected = np.exp(-uncorrectedAttenuation[:, expIdx])

    detectors = np.nonzero(dataPresent)[0]

    # Background removed, as a fraction of the (offset-corrected) plasma signal at tExp
    backgroundRatio = np.zeros(len(detectors))
    for k, i in enumerate(detectors):
        detDict = detDictList[i]
        if detDict['background_subtracted']:
            signal = (np.interp(tExp, detDict['time_arr_slow'], detDict['raw_signal_slow'])
                      - signal_offset(detDict, 'raw_signal'))
            backgroundRatio[k] = detDict['background'] / signal

    impactParams = np.array([detDictList[i]['impact_param_vertical'] for i in detectors]) / 1e3
    order = np.argsort(impactParams)

    correctionText = ', '.join(name for name, on in (('offset', subtractOffset),
                                                     ('background', subtractBackground)) if on)

    return {'detectors': detectors[order],
            'impactParams': impactParams[order],
            'measured': measured[order],
            'sigmaThick': measuredSigma[order],
            'sigmaThin': 3 * measuredSigma[order],
            'measuredUncorrected': measuredUncorrected[order],
            'backgroundRatio': backgroundRatio[order],
            'tExp': tExp,
            'beamVoltage': float(np.interp(tExp, nbi['time'], nbi['voltage'])),
            'gasType': nbi['gasType'],
            'corrected': corrected,
            'title': f'Shot #{shotnum}',
            'label': f'SEE Array {tExp*1e3:.2f}ms' + (f' ({correctionText} removed)' if corrected else ''),
            'saveStem': f'{shotnum}'}

def background_is_bad(shotnum, detectors, nbi=None, badBackgroundSigma=2.0):
    """
    Flag detectors whose estimated background is negative by more than badBackgroundSigma times its uncertainty.
    A background below zero is unphysical, so the detector's signal is not trustworthy in that shot.

    Returns
    -------
    bad : dict
        detector index -> (bad, background [A], its uncertainty [A])
    """

    if nbi is None:
        nbi = load_nbi_data(shotnum)

    with open(f'/home/sanwalka/shinethru/data/{shotnum}.pkl', 'rb') as f:
        detDictList = pickle.load(f)

    bad = {}
    for i in detectors:
        background, sigma = estimate_background(detDictList[i], nbi)
        bad[i] = (background < -badBackgroundSigma * sigma, background, sigma)

    return bad

def raw_fractions_at_time(shotnum, timeToPlotExp, nbi=None):
    """
    Uncorrected, unsymmetrized shine-through fraction of every detector of a shot at one time (as
    experimental_data.py calculates it). Used to find dead or failing channels.

    Returns
    -------
    fractions : dict
        detector index -> fraction (detectors without a signal are left out)
    """

    if nbi is None:
        nbi = load_nbi_data(shotnum)

    with open(f'/home/sanwalka/shinethru/data/{shotnum}.pkl', 'rb') as f:
        detDictList = pickle.load(f)

    fractions = {}
    for i, detDict in enumerate(detDictList):
        fraction, _ = shinethru_fraction(detDict, nbi, subtractOffset=False)
        if fraction is not None:
            fractions[i] = float(np.interp(timeToPlotExp, detDict['time_arr_slow'], fraction))

    return fractions

def average_measured_at_time(shotList, timeToPlotExp, detectorsToDrop=None, checkDetectors=(18,),
                             badBackgroundSigma=2.0, outlierTolerance=0.25, subtractOffset=True,
                             subtractBackground=True, backgroundDetectors='in_vessel'):
    """
    Measured shine-through fraction averaged over several shots, at one time.

    Each shot is corrected and symmetrized on its own (measured_at_time()), and the fraction of each detector is then
    averaged over the shots that have it.

    Before that, every detector is tested in every shot. It is bad in a shot if
        - its uncorrected, unsymmetrized fraction at timeToPlotExp is more than outlierTolerance (relative) away from
          its median over all the shots (a dead or failing channel), or
        - it is in checkDetectors and its background is unphysical (background_is_bad()).
    A detector that is bad in more than half of the shots is discarded from all of them; otherwise it is discarded
    only from the shots where it is bad. The tests are made before the symmetrization, so that a bad detector does
    not corrupt its partner on the other side.

    Parameters
    ----------
    shotList : list of int
        Shots to average. Each uses the reference shot stored for it in MDSplus.
    timeToPlotExp : float
        Experimental time. [s]
    detectorsToDrop : list of int
        Detectors discarded from every shot. Default is None, which is rmd.defaultDetectorsToDrop.
    checkDetectors : tuple of int
        Detectors whose background is checked in every shot. Default is (18,).
    badBackgroundSigma : float
        See background_is_bad(). Default is 2.
    outlierTolerance : float
        Largest relative distance of a detector's fraction from its median over the shots. Default is 0.25 (the shots
        of 2026-07-09 vary by about 7%).
    subtractOffset, subtractBackground, backgroundDetectors :
        See load_measured_fraction().

    Returns
    -------
    measuredData : dict
        As measured_at_time(), with the mean over the shots, 'sigmaThick' the standard error of the mean and
        'sigmaThin' the shot-to-shot standard deviation, plus
        'nShots'    : number of shots behind each detector,
        'perShot'   : dict shot -> measured_at_time() result,
        'badShots'  : dict detector -> list of the shots where it was bad,
        'badReason' : dict (shot, detector) -> 'outlier' or 'background',
        'dropAll'   : list of the detectors discarded from every shot.
    """

    if detectorsToDrop is None:
        detectorsToDrop = rmd.defaultDetectorsToDrop

    nbiDict = {shotnum: load_nbi_data(shotnum) for shotnum in shotList}

    #### Which shots each detector is bad in

    rawFractions = {shotnum: raw_fractions_at_time(shotnum, timeToPlotExp, nbi=nbiDict[shotnum]) for shotnum in shotList}
    allDetectors = sorted(set().union(*(set(f) for f in rawFractions.values())) - set(detectorsToDrop))

    badShots = {i: [] for i in allDetectors}
    badReason = {}

    for i in allDetectors:
        median = np.median([f[i] for f in rawFractions.values() if i in f])
        for shotnum in shotList:
            if i in rawFractions[shotnum] and abs(rawFractions[shotnum][i] / median - 1) > outlierTolerance:
                badShots[i].append(shotnum)
                badReason[(shotnum, i)] = 'outlier'

    for shotnum in shotList:
        bad = background_is_bad(shotnum, [i for i in checkDetectors if i in allDetectors], nbi=nbiDict[shotnum],
                                badBackgroundSigma=badBackgroundSigma)
        for i, (isBad, background, sigma) in bad.items():
            if isBad and shotnum not in badShots[i]:
                badShots[i].append(shotnum)
                badReason[(shotnum, i)] = 'background'

    dropAll = [i for i in allDetectors if len(badShots[i]) > len(shotList) / 2]
    for i in allDetectors:
        if badShots[i]:
            action = 'discarded from every shot' if i in dropAll else 'discarded from those shots only'
            print(f'Detector {i}: bad in {len(badShots[i])} of {len(shotList)} shots, {action}')

    #### Each shot

    perShot = {}
    for shotnum in shotList:
        drop = list(detectorsToDrop) + dropAll + [i for i in allDetectors
                                                  if i not in dropAll and shotnum in badShots[i]]
        perShot[shotnum] = measured_at_time(shotnum, timeToPlotExp, detectorsToDrop=drop,
                                            subtractOffset=subtractOffset, subtractBackground=subtractBackground,
                                            backgroundDetectors=backgroundDetectors, nbi=nbiDict[shotnum])

    #### Average each detector over the shots that have it

    detectors = sorted(set(np.concatenate([d['detectors'] for d in perShot.values()])))
    geometry = rmd.load_detector_dictionary()
    impactParams = np.array([geometry[i]['impact_param_vertical'] for i in detectors]) / 1e3
    order = np.argsort(impactParams)
    detectors = np.array(detectors)[order]
    impactParams = impactParams[order]

    def collect(key):
        values = [[] for _ in detectors]
        for d in perShot.values():
            for k, i in enumerate(detectors):
                where = np.nonzero(d['detectors'] == i)[0]
                if len(where):
                    values[k].append(d[key][where[0]])
        return values

    measuredValues = collect('measured')
    nShots = np.array([len(v) for v in measuredValues])
    mean = np.array([np.mean(v) for v in measuredValues])
    std = np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in measuredValues])

    corrected = subtractOffset or subtractBackground
    correctionText = ', '.join(name for name, on in (('offset', subtractOffset),
                                                     ('background', subtractBackground)) if on)
    tExp = np.mean([d['tExp'] for d in perShot.values()])

    return {'detectors': detectors,
            'impactParams': impactParams,
            'measured': mean,
            'sigmaThick': std / np.sqrt(nShots),
            'sigmaThin': std,
            'measuredUncorrected': np.array([np.mean(v) for v in collect('measuredUncorrected')]),
            'backgroundRatio': np.array([np.mean(v) for v in collect('backgroundRatio')]),
            'tExp': tExp,
            'beamVoltage': float(np.mean([d['beamVoltage'] for d in perShot.values()])),
            'gasType': perShot[shotList[0]]['gasType'],
            'corrected': corrected,
            'title': f'Mean of {len(shotList)} shots',
            'label': (f'SEE Array {tExp*1e3:.2f}ms, mean of {len(shotList)} shots'
                      + (f' ({correctionText} removed)' if corrected else '')
                      + '\nthick: standard error, thin: shot-to-shot std'),
            'saveStem': f'{min(shotList)}-{max(shotList)}_mean{len(shotList)}',
            'nShots': nShots,
            'perShot': perShot,
            'badShots': {i: shots for i, shots in badShots.items() if shots},
            'badReason': badReason,
            'dropAll': dropAll}

#%% Plot

def plot_shinethru_fraction(simulationName, shotnum, timeToPlotSim, timeToPlotExp, simulation_directory=None,
                            cases=None, detectorsToDrop=None, refShotnum=None, subtractOffset=True,
                            subtractBackground=True, backgroundDetectors='in_vessel', showUncorrected=True,
                            measuredData=None, seeYield=defaultSeeYield, showPlot=True, saveplot=False):
    """
    Plot the measured and predicted shine-through fraction of each SEE detector, and the simulated radial profiles
    of the density, electron temperature and Z_eff they come from.

    Parameters
    ----------
    simulationName : str
        Name of the simulation.
    shotnum : int
        Shot number.
    timeToPlotSim : float
        Simulation time. [s]
    timeToPlotExp : float
        Experimental time. [s]
    simulation_directory : str
        Scan directory the simulation is in. Default is None, which is rmd.simulationScanDir.
    cases : list of dict
        Predictions to compare. Each dict has
            'label'          : legend label.
            'stopping'       : 'plasma', 'analytic' or 'table' (see attenuation_coefficient()).
            'zeff'           : Z_eff, see zeff_function().
            'beamComponents' : follow the full, 1/2 and 1/3 energy components (True, the default) or the full energy
                               alone (False). Always False for stopping='table', as in the lookup table.
        Default is None, which is default_cases().
    detectorsToDrop : list of int
        Indices of the detectors with bad data. Default is None, which is rmd.defaultDetectorsToDrop.
    refShotnum : int
        Reference shot. Default is None, which uses the one stored in MDSplus.
    subtractOffset, subtractBackground, backgroundDetectors :
        Corrections to the measured signals, see load_measured_fraction(). Default is both corrections, with the
        background removed from the in-vessel detectors.
    showUncorrected : bool
        Also plot the measured fraction without the corrections (as experimental_data.py calculates it), in grey.
        Default is True.
    measuredData : dict
        Measured fraction to compare with, from measured_at_time() or average_measured_at_time(). Default is None,
        which calculates it for shotnum (and then shotnum, refShotnum and the corrections are used; otherwise they are
        ignored).
    seeYield : str
        SEE yield per atom for the weights of the energy components, see beam_component_weights(). Default is
        defaultSeeYield ('molybdenum').
    showPlot : bool
        Show the plot. Default is True.
    saveplot : bool
        Save the plot in rmd.plotDir as
        <shotnum>_<scan>_<simulationName>_shinethru_fraction_sim<t>ms_exp<t>ms<drop suffix>.png
        Default is False.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    results : dict
        'impactParams' [m], 'measured', 'measuredSigma', 'measuredUncorrected', 'backgroundRatio' (background / signal
        at tExp, offset removed; 0 where no background was removed), 'predicted' (one array per case, same order as
        cases),
        'lineDensity' [m^-2], 'beamVoltage' [V], 'componentEnergies' [eV], 'componentWeights', 'seeYield',
        'tSim' [s], 'tExp' [s], 'cases'.
        The detectors are those with data, sorted by impact parameter.
    """

    if detectorsToDrop is None:
        detectorsToDrop = rmd.defaultDetectorsToDrop

    #### Experiment

    if measuredData is None:
        measuredData = measured_at_time(shotnum, timeToPlotExp, detectorsToDrop=detectorsToDrop, refShotnum=refShotnum,
                                        subtractOffset=subtractOffset, subtractBackground=subtractBackground,
                                        backgroundDetectors=backgroundDetectors)

    md = measuredData
    impactParams = md['impactParams']
    measured = md['measured']
    measuredUncorrected = md['measuredUncorrected']
    backgroundRatio = md['backgroundRatio']
    tExp = md['tExp']
    beamVoltage = md['beamVoltage']
    corrected = md['corrected']

    beamMass = beamMasses.get(md['gasType'], 1.0)
    gasType = md['gasType'] if md['gasType'] in lookupTableFiles else 'Hydrogen'
    tableCrossSection = lookup_table_cross_section(beamVoltage, gasType)
    components = beam_component_weights(beamVoltage, gasType, seeYield=seeYield)

    if beamVoltage < minBeamVoltage:
        print(f'Warning: the beam voltage at {tExp*1e3:.2f} ms is {beamVoltage/1e3:.1f} kV, so there is no beam')

    #### Simulation

    sim = load_plasma_profiles(simulationName, simulation_directory)
    simIdx = np.argmin(np.abs(sim['t'] - timeToPlotSim))
    tSim = sim['t'][simIdx]

    if np.abs(tSim - timeToPlotSim) > 0.1e-3:
        print(f'Requested simulation time {timeToPlotSim*1e3:.2f} ms, using the closest one, {tSim*1e3:.2f} ms')

    if cases is None:
        cases = default_cases(sim)

    # Line-of-sight geometry of the measured detectors (the same in every shot)
    geometry = rmd.load_detector_dictionary()
    detWithData = [geometry[i] for i in md['detectors']]

    predicted = []
    lineDensity = None
    for case in cases:
        stopping = case.get('stopping', 'plasma')
        useComponents = case.get('beamComponents', True) and stopping != 'table'
        frac, lineDensity = predicted_fraction(sim, simIdx, detWithData, beamVoltage, beamMass,
                                               zeff=case.get('zeff'), stopping=stopping,
                                               tableCrossSection=tableCrossSection,
                                               components=components if useComponents else None)
        predicted.append(frac)


    #### Midplane profiles of each case

    radialGrid = np.linspace(0, 1.05 * sim['a_edge'], 400)
    neMid = rmd.density_interpolator(sim)(radialGrid, np.zeros_like(radialGrid))[:, simIdx]
    TeMid = np.interp(radialGrid, sim['R'], sim['Te'][simIdx])

    profiles = []
    for case in cases:
        zeffMid = zeff_function(case.get('zeff'), sim, simIdx)(radialGrid)
        if case.get('stopping', 'plasma') == 'table':
            zeffMid = np.ones_like(radialGrid)
        comp = carbon_composition(neMid, TeMid, zeffMid)
        profiles.append(comp)

        # Where the requested Z_eff cannot be reached with coronal carbon
        short = (neMid > 0) & (comp['zeff'] < 0.99 * zeffMid)
        if np.any(short):
            print(f"{case['label']}: Z_eff is capped below the requested value for "
                  f"{radialGrid[short].min():.3f} < R < {radialGrid[short].max():.3f} m (carbon too weakly ionized)")

    showZeff = any(np.any(np.abs(comp['zeff'][neMid > 0] - 1) > 1e-6) for comp in profiles)

    #### Plot

    fig, axs = plt.subplots(2, 2, figsize=(22, 14), tight_layout=True)
    axFrac, axTe = axs[0]
    axDens, axZeff = axs[1]

    xLim = 1.1 * max(np.max(np.abs(impactParams)), sim['a_edge'])

    if corrected and showUncorrected:
        axFrac.plot(impactParams, measuredUncorrected, color='grey', linewidth=2, linestyle='dotted', marker='o',
                    ms=10, markerfacecolor='none', label='SEE Array, uncorrected')

    # Measured, with the thick and thin error bars of measuredData (1 and 3 sigma for one shot)
    axFrac.plot(impactParams, measured, color='k', linewidth=3, linestyle='dashed')
    axFrac.errorbar(impactParams, measured, yerr=md['sigmaThick'], color='k', fmt='o', ms=10, elinewidth=7)
    axFrac.errorbar(impactParams, measured, yerr=md['sigmaThin'], color='k', fmt='o', ms=10, elinewidth=3,
                    label=md['label'])

    for i, case in enumerate(cases):
        axFrac.plot(impactParams, predicted[i], color=f'C{i}', linewidth=3, marker='s', ms=8, label=case['label'])

    axFrac.set_ylabel('Shine-thru fraction')
    axFrac.set_ylim(0, 1.05)
    axFrac.set_xlim(-xLim, xLim)
    axFrac.set_xticks([])
    axFrac.set_title(f"{md['title']}, {md['gasType']} beam {beamVoltage/1e3:.1f}kV", loc='right')
    axFrac.legend(loc='upper center', fontsize=12)

    # Density, both sides of the axis to line up with the impact parameters
    axDens.plot(radialGrid, neMid, color='k', linewidth=3, label=r'n$_e$ (simulation)')
    axDens.plot(-radialGrid, neMid, color='k', linewidth=3)
    for i, (case, comp) in enumerate(zip(cases, profiles)):
        if np.any(comp['nC'] > 0):
            axDens.plot(radialGrid, comp['nD'], color=f'C{i}', linewidth=3, linestyle='dashed',
                        label=r'n$_D$, ' + case['label'])
            axDens.plot(-radialGrid, comp['nD'], color=f'C{i}', linewidth=3, linestyle='dashed')

    axDens.set_ylabel(r'Density [m$^{-3}$]')
    axDens.set_xlabel('Radius / impact parameter [m]')
    axDens.set_xlim(-xLim, xLim)
    axDens.set_ylim(0, None)
    axDens.set_title(f'{simulationName}, {tSim*1e3:.2f}ms', loc='right')

    # Limiter flux surface at the midplane
    for ax in (axFrac, axDens):
        ax.axvline(sim['a0'], color='grey', linestyle='dashed', linewidth=2)
        ax.axvline(-sim['a0'], color='grey', linestyle='dashed', linewidth=2)
    axDens.plot([], [], color='grey', linestyle='dashed', linewidth=2, label=f"Limiter surface, $a_0$ = {sim['a0']:.3f}m")
    axDens.legend(loc='upper left', fontsize=14)

    # Electron temperature
    inPlasma = neMid > 0
    axTe.plot(radialGrid[inPlasma], TeMid[inPlasma], color='k', linewidth=3)
    axTe.axvline(sim['a0'], color='grey', linestyle='dashed', linewidth=2)
    axTe.set_ylabel(r'T$_e$ [eV]')
    axTe.set_xlim(0, 1.05 * sim['a_edge'])
    axTe.set_ylim(0, None)
    axTe.set_xticks([])

    # Z_eff, and the mean charge of the coronal carbon
    if showZeff:
        for i, (case, comp) in enumerate(zip(cases, profiles)):
            # The lookup table has no Z_eff
            if case.get('stopping', 'plasma') == 'table':
                continue
            axZeff.plot(radialGrid[inPlasma], comp['zeff'][inPlasma], color=f'C{i}', linewidth=3, label=case['label'])
        axZeff.plot(radialGrid[inPlasma], profiles[0]['meanZ'][inPlasma], color='grey', linewidth=3, linestyle='dotted',
                    label=r'Mean charge of coronal C, $\langle Z \rangle$')
        axZeff.axvline(sim['a0'], color='grey', linestyle='dashed', linewidth=2)
        axZeff.set_ylabel(r'Z$_{eff}$, $\langle Z \rangle$')
        axZeff.set_xlabel('Midplane radius [m]')
        axZeff.set_xlim(0, 1.05 * sim['a_edge'])
        axZeff.set_ylim(0, None)
        axZeff.legend(loc='lower left', fontsize=14)
    else:
        axZeff.set_visible(False)
        axTe.set_xticks(axZeff.get_xticks())
        axTe.set_xlabel('Midplane radius [m]')

    results = {'impactParams': impactParams, 'measured': measured, 'measuredSigma': md['sigmaThick'],
               'measuredSigmaThin': md['sigmaThin'], 'detectors': md['detectors'],
               'measuredUncorrected': measuredUncorrected, 'backgroundRatio': backgroundRatio,
               'predicted': predicted, 'lineDensity': lineDensity, 'beamVoltage': beamVoltage,
               'componentEnergies': components[0], 'componentWeights': components[1], 'seeYield': seeYield,
               'tableCrossSection': tableCrossSection, 'tSim': tSim, 'tExp': tExp, 'cases': cases}

    print_comparison(results)

    if saveplot:
        os.makedirs(rmd.plotDir, exist_ok=True)
        savePath = (rmd.plotDir + f"/{md['saveStem']}_{rmd.scan_name(simulation_directory)}_{simulationName}_shinethru_fraction"
                    f'_sim{tSim*1e3:.2f}ms_exp{tExp*1e3:.2f}ms{cvd.drop_suffix(detectorsToDrop)}.png')
        fig.savefig(savePath, dpi=300)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, results

def print_comparison(results):
    """
    Print the measured and predicted shine-through fraction of each detector.
    """

    print(f"\nBeam {results['beamVoltage']/1e3:.2f}kV, lookup table sigma = {results['tableCrossSection']:.3e} m^2")
    print(f"Energy components (SEE yield ~ {results['seeYield']}): "
          + ', '.join(f'{E/1e3:.2f}keV w={w:.3f}' for E, w in zip(results['componentEnergies'],
                                                                   results['componentWeights'])))
    header = (f"{'b [m]':>8} {'uncorr.':>8} {'B/S':>6} {'measured':>13} "
              + ' '.join(f'{"case " + str(i):>8}' for i in range(len(results['cases']))))
    print(header)
    for j in range(len(results['impactParams'])):
        row = (f"{results['impactParams'][j]:8.3f} {results['measuredUncorrected'][j]:8.3f} "
               f"{results['backgroundRatio'][j]:6.3f} {results['measured'][j]:6.3f}+-{results['measuredSigma'][j]:5.3f} ")
        row += ' '.join(f'{frac[j]:8.3f}' for frac in results['predicted'])
        print(row)
    for i, case in enumerate(results['cases']):
        print(f"case {i}: {case['label']}")

def print_average(measuredData):
    """
    Print the multi-shot mean of each detector from average_measured_at_time(): the number of shots, the mean
    corrected and uncorrected fractions, the shot-to-shot spread and the mean background ratio.
    """

    md = measuredData
    print(f"\n{'det':>4} {'b [m]':>7} {'shots':>6} {'uncorr.':>8} {'mean':>7} {'std':>6} {'sem':>6} {'B/S':>6}")
    for k, i in enumerate(md['detectors']):
        print(f"{i:>4} {md['impactParams'][k]:7.3f} {md['nShots'][k]:>6} {md['measuredUncorrected'][k]:8.3f} "
              f"{md['measured'][k]:7.3f} {md['sigmaThin'][k]:6.3f} {md['sigmaThick'][k]:6.3f} "
              f"{md['backgroundRatio'][k]:6.3f}")
    for i, shots in md['badShots'].items():
        reasons = sorted(set(md['badReason'][(shot, i)] for shot in shots))
        print(f"Detector {i} bad in {len(shots)} shots ({', '.join(reasons)}): {shots}")

if __name__ == "__main__":

    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # The simulation compared against throughout (= impurity_check/reference; base of drr_ie_profile_scan). The best
    # match of coarse_dens_scan in shine-through fraction (reduced_model_vs_data.py, step 4) is
    # coarse_dens_scan/mainVessel_2e18_gasBox_1e15 at 0.8 ms
    simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/radial_transport_scan_drr_none/'
    simName = 'Drr_ie_coeff_100'

    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    # The default cases (lookup table; ADAS with Z_eff = 1, full energy alone and all three energy components; ADAS
    # with the simulation's Z_eff), plus carbon concentrated at the edge: Z_eff rising from 1.5 at r = 0.10 m to 3.9
    # at the limiter surface, close to the most coronal C4+ can give (Z_eff = 4)
    sim = load_plasma_profiles(simName, simulation_directory)
    cases = default_cases(sim) + [{'label': r'ADAS, Z$_{eff}$ 1.5 $\rightarrow$ 3.9 at the edge (C), E, E/2, E/3',
                                   'stopping': 'plasma',
                                   'zeff': edge_zeff_profile(1.5, 3.9, 0.10, sim['a0'])}]

    plot_shinethru_fraction(simName, shotnum, timeToPlotSim, timeToPlotExp,
                            simulation_directory=simulation_directory, cases=cases,
                            detectorsToDrop=detectorsToDrop, saveplot=True)

    # The same against the mean of the shots of 2026-07-09 with plasma (same beam and timing; references 059, 069, 079)
    shotList = (list(range(260709060, 260709069)) + list(range(260709070, 260709079))
                + list(range(260709080, 260709089)))
    # Every in-vessel detector is checked for an unphysical (negative) background, shot by shot
    measuredMean = average_measured_at_time(shotList, timeToPlotExp, detectorsToDrop=detectorsToDrop,
                                            checkDetectors=(16, 17, 18, 19, 20))
    print_average(measuredMean)

    plot_shinethru_fraction(simName, None, timeToPlotSim, timeToPlotExp,
                            simulation_directory=simulation_directory, cases=cases,
                            detectorsToDrop=detectorsToDrop, measuredData=measuredMean, saveplot=True)
