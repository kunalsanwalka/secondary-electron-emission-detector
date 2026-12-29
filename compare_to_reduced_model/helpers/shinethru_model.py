"""
Shine-through fraction of the beam predicted from the profiles of a simulation, along the line of sight of each SEE detector. The local
attenuation coefficient is that of beam_stopping.py.
"""

import h5py
import numpy as np

from helpers import beam_stopping as bs, model_output as mo


def load_plasma_profiles(simulationName, simulation_directory=None):
    """
    Simulation data of model_output.load_simulation(), plus the electron temperature and the Z_eff of the run.

    Adds to the dict
    ----------------
    'Te'      : electron temperature [time x R], constant along each flux surface. [eV]
    'Zeff'    : Z_eff of the run, an array over R if the output has a 'Zeff' dataset, otherwise a scalar.
    'Z_IMP'   : charge of the run's impurity species.
    """

    sim = mo.load_simulation(simulationName, simulation_directory)

    with h5py.File(mo.simulation_output_path(simulationName, simulation_directory), 'r') as f:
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

    The density along each line of sight is that of the synthetic diagnostic (model_output.density_interpolator()), and T_e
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

    densFunc = mo.density_interpolator(sim)
    zeffFunc = zeff_function(zeff, sim, timeIdx)

    fraction = np.zeros(len(detDictList))
    lineDensity = np.zeros(len(detDictList))

    for i, detDict in enumerate(detDictList):

        # Line of sight points (r, z) [mm] to [m]
        r, z = detDict['los_rz'] / 1e3
        spacing = np.hypot(r[1] - r[0], z[1] - z[0])

        ne = densFunc(r, z)[:, timeIdx]

        # Flux surface through each point
        rMid = r * np.sqrt(mo.mirror_ratio(z, sim))
        Te = np.interp(rMid, sim['R'], sim['Te'][timeIdx])

        zeffLos = zeffFunc(rMid)

        for energy, weight in zip(energies, weights):
            alpha, _ = bs.attenuation_coefficient(ne, Te, zeffLos, energy, beamMass,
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
