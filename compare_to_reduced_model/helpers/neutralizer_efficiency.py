"""
Neutralization efficiency of the WHAM NBI: the fraction of the extracted ion-beam power that leaves the neutralizer
as fast neutrals.

Based on ~/nbi_neutralizers (rate equations from neutralizer.py, positive-ion-source efficiency from
neutralizer_efficiency.py), copied here so this directory is self-contained. The cross sections are in
cross_sections.py, a verbatim copy of ~/nbi_neutralizers/cross_sections.py.

Method
------
The positive ion source extracts X+, X2+ and X3+ (X = H or D) in the current fractions SPECIES_MIX = 70/25/5 %. All of
them are accelerated through the beam voltage V_b, so the extracted power splits the same way. In the neutralizer the
molecular ions break up: an Xj+ ion gives j atoms of energy e V_b / j each.

Each atom then changes charge state (+, 0, -) by collisions with the neutralizer gas (the source gas, H2 or D2), by
the rate equations of neutralizer.rhs(). Beyond a certain line density the charge states reach steady state and the
neutral fraction stops changing (for D at 23.9 kV, 70/25/5 mix, eta is within 1e-3 of steady state beyond ~8e19 m^-2).
The neutral fraction used is this steady-state value F0(E): the limit of the rate equations for infinite line density,
i.e. the null vector of the rate matrix. So no neutralizer gas density has to be chosen.

The neutralization efficiency is the power-weighted sum over the three energy components
    eta(V_b) = sum_j f_j F0(e V_b / j),    f = (0.70, 0.25, 0.05).

Not included: reionization of the neutrals between the neutralizer and the plasma, and geometric losses (beam
scraping on apertures and the duct).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers.cross_sections import cross_sections_array

# Current (= power) fractions of the extracted X+, X2+, X3+ ions, i.e. of the full, 1/2 and 1/3 energy components
SPECIES_MIX = (0.70, 0.25, 0.05)

# nbi.gas_type in MDSplus -> (beam ion species, neutralizer gas) for cross_sections.py
GAS_TYPES = {'deuterium': ('D', 'D2'), 'hydrogen': ('H', 'H2')}

# Beam voltages [V] at which eta is tabulated; outside this range eta is held at the end values
_V_TABLE = np.linspace(1e3, 60e3, 591)


def species_from_gas_type(gasType):
    """(ionSpecies, neutralSpecies) for the NBI gas type stored in MDSplus (nbi.gas_type, e.g. 'Deuterium')."""

    key = str(gasType).strip().lower()
    if key not in GAS_TYPES:
        raise ValueError(f'No cross sections for NBI gas type {gasType!r}; expected one of {list(GAS_TYPES)}')
    return GAS_TYPES[key]


def equilibrium_charge_fractions(energy, ionSpecies='D', neutralSpecies='D2'):
    """
    Steady-state (infinite line density) fractions [F+, F0, F-] of a fast atom beam of the given energy [eV].

    They are the null vector of the rate matrix M of neutralizer.rhs(), dn/dl = n_gas M n, normalized to sum to 1.
    For an array of energies the result has shape (3, len(energy)).
    """

    energy = np.atleast_1d(np.asarray(energy, dtype=float))
    s1_0, s0_1, s0_n1, s1_n1, sn1_0, sn1_1 = cross_sections_array(energy, ionSpecies=ionSpecies,
                                                                   neutralSpecies=neutralSpecies)

    fractions = np.zeros((3, len(energy)))
    for k in range(len(energy)):
        M = np.array([[-s1_0[k] - s1_n1[k],  s0_1[k],             sn1_1[k]],
                      [ s1_0[k],            -s0_1[k] - s0_n1[k],  sn1_0[k]],
                      [ s1_n1[k],            s0_n1[k],           -sn1_0[k] - sn1_1[k]]])
        # Null vector = right singular vector of the smallest singular value
        v = np.linalg.svd(M)[2][-1]
        fractions[:, k] = v / v.sum()

    return fractions


def component_neutral_fractions(voltage, gasType, nComponents=len(SPECIES_MIX)):
    """
    Steady-state neutral fraction F0(e V / j) of the full (j = 1), 1/2 (j = 2) and 1/3 (j = 3) energy components at the
    given beam voltage(s) [V]. Shape (nComponents,) + shape of voltage. Tabulated on _V_TABLE and interpolated;
    outside the table it is held constant (the beam is off there). NaN voltages give NaN.
    """

    ionSpecies, neutralSpecies = species_from_gas_type(gasType)
    voltage = np.asarray(voltage, dtype=float)
    return np.array([np.interp(voltage, _V_TABLE, equilibrium_charge_fractions(_V_TABLE/j, ionSpecies, neutralSpecies)[1])
                     for j in range(1, nComponents + 1)])


def neutralization_efficiency(voltage, gasType, speciesMix=SPECIES_MIX):
    """
    Neutralization efficiency eta and its derivative d(eta)/dV [1/V] at the given beam voltage(s) [V].

    eta(V) = sum_j f_j F0(e V / j). It is tabulated on _V_TABLE and interpolated; outside the table it is held
    constant (the beam is off there). NaN voltages give NaN.
    """

    etaTable = np.tensordot(speciesMix, component_neutral_fractions(_V_TABLE, gasType, len(speciesMix)), axes=1)
    dEtaTable = np.gradient(etaTable, _V_TABLE)

    voltage = np.asarray(voltage, dtype=float)
    eta = np.interp(voltage, _V_TABLE, etaTable)
    dEta = np.where((voltage < _V_TABLE[0]) | (voltage > _V_TABLE[-1]), 0, np.interp(voltage, _V_TABLE, dEtaTable))

    return eta, dEta


if __name__ == '__main__':
    # Print eta vs beam voltage
    for gas in GAS_TYPES:
        V = np.array([10e3, 15e3, 20e3, 25e3, 30e3, 40e3])
        eta, dEta = neutralization_efficiency(V, gas)
        print(gas + ':  ' + '  '.join(f'{v/1e3:.0f} kV: {e:.3f}' for v, e in zip(V, eta)))
