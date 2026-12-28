# -*- coding: utf-8 -*-
"""
Copied unchanged (apart from this note) from ~/nbi_neutralizers/cross_sections.py on 2026-12-13.

Charge-changing cross sections for a fast hydrogen-isotope beam (H or D)
passing through a neutralizer target.

Notation: sigmaA_B is the cross section for a fast particle going from charge
state A to charge state B (1 = positive ion, 0 = neutral, n1 = negative ion).

All public functions take the beam energy in eV and return the cross section
in m^2. They accept scalars or numpy arrays. The fits are in keV/amu, so the
beam energy is scaled by the mass of the beam ion.

Supported targets: 'D' (atomic), 'H2'/'D2' (molecular, same fit), 'Na', 'Li'.
A process without a fit for a given target returns 0, so it drops out of the
rate equations.

References
----------
[Tabata-H2]  'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+, H2+, H3+, H, H2
             AND H- WITH HYDROGEN MOLECULES'
             https://www.sciencedirect.com/science/article/pii/S0092640X00908350
[Tabata-MV]  'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER OF HYDROGEN ATOMS
             AND IONS COLLIDING WITH METAL VAPORS'
             https://www.sciencedirect.com/science/article/pii/0168583X88903345
[Igenbergs]  'Database for inelastic collisions of sodium atoms with
             electrons, protons, and multiply charged ions'
             https://www.sciencedirect.com/science/article/pii/S0092640X08000405
[IAEA-4]     'ATOMIC AND PLASMA-MATERIAL INTERACTION DATA FOR FUSION VOL. 4'
             https://inis.iaea.org/collection/NCLCollectionStore/_Public/25/024/25024274.pdf
[Janev-Smith] Native to the aurora package (only needed for atomic D targets).
"""

import numpy as np

# Mass of the beam ion [amu]
ION_MASS_AMU = {'H': 1, 'D': 2}

MOLECULAR_TARGETS = ('H2', 'D2')
TARGETS = ('D',) + MOLECULAR_TARGETS + ('Na', 'Li')

# Order of the processes in cross_sections_array() and the rate equations
PROCESSES = ('sigma1_0', 'sigma0_1', 'sigma0_n1', 'sigma1_n1', 'sigman1_0', 'sigman1_1')

SIGMA0 = 1e-16          # Cross section normalization [cm^2]
CM2_PER_M2 = 1e4

# =============================================================================
# Analytic fit functions (same format as the papers to ease comparison)
# =============================================================================

def f_metal_vapor(E1, a1, a2, a3, a4, a5, a6):
    """
    Sub function defined in the Tabata et. al. paper for H on metal vapors.
    a3 and a4 are None where the paper omits that term.
    """

    #Rydberg energy
    Er=25 # [keV]

    if a3 is None or a4 is None:
        return a1 * ((E1/Er)**a2) / (1 + ((E1/a5)**(a2+a6)))

    return a1 * ((E1/Er)**a2) / (1 + ((E1/a3)**(a2+a4)) + ((E1/a5)**(a2+a6)))


def f_H1(E1, c1, c2):
    """
    Sub function defined in the Tabata et. al. paper for H on H2.
    """

    #Rydberg energy
    Er=1.361e-2 # [keV]

    return SIGMA0 * c1 * ((E1/Er)**c2)


def f_H2(E1, c1, c2, c3, c4):
    """
    Sub function defined in the Tabata et. al. paper for H on H2.
    """
    return f_H1(E1,c1,c2) / (1 + (E1/c3)**(c2+c4))


def f_H3(E1, c1, c2, c3, c4, c5, c6):
    """
    Sub function defined in the Tabata et. al. paper for H on H2.
    """
    return f_H1(E1,c1,c2) / (1 + (E1/c3)**(c2+c4) + (E1/c5)**(c2+c6))


def f_H4(E1, c1, c2, c3, c4, c5, c6, c7, c8):
    """
    Sub function defined in the Tabata et. al. paper for H on H2.
    """
    return f_H1(E1,c1,c2) * (1 + (E1/c3)**(c4-c2))/ (1 + (E1/c5)**(c4+c6) + (E1/c7)**(c4+c8))


def metal_vapor_sigma(E, Et, a1, a2, a3, a4, a5, a6, a7=None, a8=None):
    """
    Tabata et. al. metal vapor cross section [cm^2]:
        sigma = sigma0 * (f(E1) + a7*f(E1/a8)),  E1 = E - Et
    The second term is dropped when a7 is None.
    """
    E1 = E - Et
    sigma = f_metal_vapor(E1, a1, a2, a3, a4, a5, a6)
    if a7 is not None:
        sigma = sigma + a7*f_metal_vapor(E1/a8, a1, a2, a3, a4, a5, a6)
    return SIGMA0 * sigma

# =============================================================================
# Helpers
# =============================================================================

def energy_per_amu(energy, ionSpecies):
    """Convert beam energy [eV] to [keV/amu]."""
    if ionSpecies not in ION_MASS_AMU:
        raise ValueError(f'Unknown ion species {ionSpecies!r}; expected one of {tuple(ION_MASS_AMU)}')
    return np.asarray(energy, dtype=float) / (1e3 * ION_MASS_AMU[ionSpecies])


def _check_target(neutralSpecies):
    if neutralSpecies not in TARGETS:
        raise ValueError(f'Unknown neutralizer species {neutralSpecies!r}; expected one of {TARGETS}')


def _to_m2(sigma):
    """Convert [cm^2] to [m^2], returning a scalar for scalar input."""
    return (np.asarray(sigma, dtype=float) / CM2_PER_M2)[()]


def _janev_smith_cx(E):
    """Janev-Smith charge exchange cross section [cm^2] from aurora."""
    import aurora  # Optional dependency, only needed for atomic D targets
    return np.vectorize(aurora.janev_smith_rates.js_sigma_cx_n1_q1, otypes=[float])(E)

# =============================================================================
# Cross sections
# =============================================================================

def ion_to_neutral_cross_section(energy, ionSpecies='D', neutralSpecies='D'):
    """
    Charge exchange cross section, D+ to D0 (sigma1_0) [m^2].

    Parameters
    ----------
    energy : float or np.array
        Energy of the fast ion [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'D'.
    """
    E = energy_per_amu(energy, ionSpecies)
    _check_target(neutralSpecies)

    if neutralSpecies == 'D':
        sigma = _janev_smith_cx(E)

    elif neutralSpecies in MOLECULAR_TARGETS:
        # [Tabata-H2] Eqn. 6
        Eth=2.5e-3
        c1=2.12e2
        c2=1.721
        c3=6.7e-4
        c4=3.239e-1
        c5=4.34e-3
        c6=1.296
        c7=0.142
        c8=9.34
        c9=2.997

        E1=E-Eth
        sigma=f_H2(E1, c1, c2, c3, c4) + f_H3(E1, c5, c2, c6, c7, c8, c9)

    elif neutralSpecies == 'Na':
        # [Igenbergs] Section 3.3. Only valid for E>0.5keV/amu
        a1=24.21
        a2=1
        a3=0
        a4=1.68e-3
        a5=5.02
        a6=-18.34
        a7=3.342
        a8=0.798
        a9=8.155e-4
        a10=3.25
        a11=1
        a12=0

        sigma=SIGMA0*a1 * (np.exp(-a2*E)*(a12+np.log(a11+a3*E))/E + a4*np.exp(-a5*E)/(E**a6) + a7*np.exp(-a8/E)/(1+a9*E**a10))

    elif neutralSpecies == 'Li':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=-8.21e-3, a1=2.88e4, a2=2, a3=0.63, a4=-0.71,
                                a5=3.72, a6=2.96, a7=2.8e-3, a8=15.6)

    return _to_m2(sigma)


def neutral_to_ion_cross_section(energy, ionSpecies='D', neutralSpecies='D'):
    """
    Impact ionization cross section, D0 to D+ (sigma0_1) [m^2].

    Parameters
    ----------
    energy : float or np.array
        Energy of the fast neutral [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'D'.
    """
    E = energy_per_amu(energy, ionSpecies)
    _check_target(neutralSpecies)

    if neutralSpecies == 'D':
        # [IAEA-4] Section 2.2.1
        a1=12.899
        a2=61.897
        a3=9.2731e+3
        a4=4.9749e-4
        a5=3.989e-2
        a6=-1.59
        a7=3.1834
        a8=-3.7154

        sigma=SIGMA0*a1 * ( (np.exp(-a2/E)*np.log(1+a3*E)/E) + (a4*np.exp(-a5*E)/(E**a6 + a7*E**a8)) )

    elif neutralSpecies in MOLECULAR_TARGETS:
        # [Tabata-H2] Eqn. 31
        Eth=2.0e-2
        c1=2.53e-4
        c2=1.728
        c3=2.164
        c4=7.74e-1
        c5=1.639
        c6=14.3

        E1=E-Eth
        sigma=f_H2(E1, c1, c2, c3, c4) + c5*f_H2(E1/c6, c1, c2, c3, c4)

    elif neutralSpecies == 'Na':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=1.36e-2, a1=4.4, a2=1.79, a3=25.2, a4=0.3,
                                a5=200, a6=1, a7=1.8e-2, a8=3.3e-2)

    elif neutralSpecies == 'Li':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=1.36e-2, a1=5.92, a2=1.5, a3=20, a4=0.295,
                                a5=60, a6=1)

    return _to_m2(sigma)


def neutral_to_negative_cross_section(energy, ionSpecies='D', neutralSpecies='Na'):
    """
    Single electron capture cross section, D0 to D- (sigma0_n1) [m^2].

    Parameters
    ----------
    energy : float or np.array
        Energy of the fast neutral [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'Na'.
    """
    E = energy_per_amu(energy, ionSpecies)
    _check_target(neutralSpecies)
    sigma = np.zeros_like(E)

    if neutralSpecies in MOLECULAR_TARGETS:
        # [Tabata-H2] Eqn. 29
        Eth=2.1e-2
        c1=9.73e-3
        c2=2.38
        c3=1.39e-2
        c4=-5.51e-1
        c5=7.7e-2
        c6=2.12
        c7=1.97e-6
        c8=2.051
        c9=5.5
        c10=6.62e-1
        c11=20.2
        c12=3.62

        E1=E-Eth
        sigma=f_H3(E1, c1, c2, c3, c4, c5, c6) + f_H3(E1, c7, c8, c9, c10, c11, c12)

    elif neutralSpecies == 'Na':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=4.38e-3, a1=6.88e5, a2=4, a3=0.97, a4=-7.7e-2,
                                a5=2.54, a6=3.4, a7=8.1e-3, a8=21)

    elif neutralSpecies == 'Li':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=4.64e-3, a1=5.6e4, a2=3.5, a3=1, a4=0.15,
                                a5=3.08, a6=3.5, a7=8e-3, a8=20)

    return _to_m2(sigma)


def ion_to_negative_ion_cross_section(energy, ionSpecies='D', neutralSpecies='Na'):
    """
    Double electron capture cross section, D+ to D- (sigma1_n1) [m^2].

    Parameters
    ----------
    energy : float or np.array
        Energy of the fast ion [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'Na'.
    """
    E = energy_per_amu(energy, ionSpecies)
    _check_target(neutralSpecies)
    sigma = np.zeros_like(E)

    if neutralSpecies == 'Na':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=3.81e-2, a1=82, a2=1.45, a3=None, a4=None,
                                a5=4.47, a6=1.94)

    elif neutralSpecies == 'Li':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=6.67e-2, a1=1.68, a2=0.83, a3=None, a4=None,
                                a5=8.4, a6=3.97)

    return _to_m2(sigma)


def negative_to_neutral_cross_section(energy, ionSpecies='D', neutralSpecies='Na'):
    """
    Single electron loss cross section, D- to D0 (sigman1_0) [m^2].

    Parameters
    ----------
    energy : float or np.array
        Energy of the fast negative ion [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'Na'.
    """
    E = energy_per_amu(energy, ionSpecies)
    _check_target(neutralSpecies)
    sigma = np.zeros_like(E)

    if neutralSpecies in MOLECULAR_TARGETS:
        # [Tabata-H2] Eqn. 47
        Eth=2.25e-3
        c1=4.19e-2
        c2=1.89
        c3=0.178
        c4=-0.23
        c5=1.04
        c6=0.87
        c7=16.5
        c8=1.088
        c9=5.33e-3
        c10=0.166

        E1=E-Eth
        sigma=f_H3(E1, c1, c2, c3, c4, c5, c6) + f_H2(E1, c7, c8, c9, c10)

    elif neutralSpecies == 'Na':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=3.5e-4, a1=4.56e4, a2=1.4, a3=0.23, a4=0.298,
                                a5=1.5e2, a6=1)

    elif neutralSpecies == 'Li':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=1.7e-4, a1=8.86e3, a2=1, a3=0.23, a4=0.357,
                                a5=100, a6=1)

    return _to_m2(sigma)


def negative_to_ion_cross_section(energy, ionSpecies='D', neutralSpecies='Na'):
    """
    Double electron loss cross section, D- to D+ (sigman1_1) [m^2].

    Parameters
    ----------
    energy : float or np.array
        Energy of the fast negative ion [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'Na'.
    """
    E = energy_per_amu(energy, ionSpecies)
    _check_target(neutralSpecies)
    sigma = np.zeros_like(E)

    if neutralSpecies in MOLECULAR_TARGETS:
        # [Tabata-H2] Eqn. 49
        Eth=0
        c1=1.75e-8
        c2=3.88
        c3=0.906
        c4=-0.274
        c5=3.19
        c6=1.19

        E1=E-Eth
        sigma=f_H3(E1, c1, c2, c3, c4, c5, c6)

    elif neutralSpecies == 'Na':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=1.4e-2, a1=1.07, a2=2, a3=23, a4=0.154,
                                a5=200, a6=1)

    elif neutralSpecies == 'Li':
        # [Tabata-MV]
        sigma=metal_vapor_sigma(E, Et=1.4e-2, a1=1.43, a2=2, a3=23, a4=0.638,
                                a5=200, a6=1)

    return _to_m2(sigma)


def cross_sections_array(energy, ionSpecies='D', neutralSpecies='D2'):
    """
    All six cross sections [m^2] in the order of PROCESSES:
        [sigma1_0, sigma0_1, sigma0_n1, sigma1_n1, sigman1_0, sigman1_1]

    For an array of energies the result has shape (6, len(energy)).
    """
    funcs = (ion_to_neutral_cross_section,
             neutral_to_ion_cross_section,
             neutral_to_negative_cross_section,
             ion_to_negative_ion_cross_section,
             negative_to_neutral_cross_section,
             negative_to_ion_cross_section)
    return np.array([f(energy, ionSpecies=ionSpecies, neutralSpecies=neutralSpecies) for f in funcs])


def tabata_ion_to_neutral_na(energy, ionSpecies='D'):
    """
    Alternative D+ to D0 cross section [m^2] on Na from [Tabata-MV], for
    comparison with the [Igenbergs] fit used in ion_to_neutral_cross_section().

    Note: unlike metal_vapor_sigma(), the second term here is evaluated at
    E/a8 - Et rather than (E - Et)/a8. This is kept as in the original script.
    """
    E = energy_per_amu(energy, ionSpecies)

    Et=-8.46e-3
    a1=8.16e4
    a2=2
    a3=0.6
    a4=-0.5
    a5=3.21
    a6=2.86
    a7=5.4e-3
    a8=17.5

    sigma=SIGMA0 * (f_metal_vapor(E-Et, a1, a2, a3, a4, a5, a6) +
                    a7*f_metal_vapor(E/a8-Et, a1, a2, a3, a4, a5, a6))

    return _to_m2(sigma)
