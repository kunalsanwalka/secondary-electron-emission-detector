"""
Attenuation of the neutral beam in the plasma: cross sections, impurities, and the energy components of the beam. The line integral along
the chords is in shinethru_model.py.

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
"""

import os
from functools import lru_cache

import numpy as np
import scipy.constants as const
from scipy.interpolate import RegularGridInterpolator

from helpers import paths, neutralizer_efficiency

# OpenADAS ADF11 files for carbon (downloaded from https://open.adas.ac.uk/adf11)
adf11Dir = paths.lookupTableDir + 'adf11'
scdFile = os.path.join(adf11Dir, 'scd96_c.dat')
acdFile = os.path.join(adf11Dir, 'acd96_c.dat')

# OpenADAS ADF21 effective beam stopping coefficient, H beam in an H plasma (downloaded from
# https://open.adas.ac.uk/adf21; data/ is not in git, as OpenADAS files may not be redistributed)
adf21File = paths.dataDir + 'adf21/bms10#h_h1.dat'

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
lookupTableFiles = {'Hydrogen': paths.lookupTableDir + 'shine_thru_table.npz',
                    'Deuterium': paths.lookupTableDir + 'shine_thru_table_d.npz'}

# Beam particle mass by NBI gas [amu]
beamMasses = {'Hydrogen': 1.0, 'Deuterium': 2.0}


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


def beam_component_weights(beamVoltage, gasType, speciesMix=neutralizer_efficiency.SPECIES_MIX, seeYield=defaultSeeYield):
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
    F0 = neutralizer_efficiency.component_neutral_fractions(beamVoltage, gasType, len(speciesMix))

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
