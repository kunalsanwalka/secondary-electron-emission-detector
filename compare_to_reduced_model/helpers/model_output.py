"""
Reading the output of the reduced mirror model (ReducedMirrorTransport, main_fsolve.py): finding the runs of a scan, their input parameters,
profiles and diffusion coefficients, and the synthetic SEE signal.

Each simulation is a directory <scan directory>/<simulationName>/ holding <simulationName>_fsolve_output.h5.
The scan directory is passed to the functions as simulation_directory, and defaults to simulationScanDir.
The 2D density is the recorded ni_z [time x R x Z]: the ion density along each flux surface, labelled by
its midplane radius R, at the axial positions Z_map (0 <= Z <= L_p). Flux conservation puts the flux
surface through a point (r, z) at the midplane radius R = r sqrt(b(z)), where b(z) = B(z)/B0.
"""

import os
import pickle
import re

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from helpers import paths
import cql3d_vs_data as cvd

# Default simulation scan directory, used when no simulation_directory is given
simulationScanDir = paths.scan_dir('coarse_dens_scan')

# SEE detector geometry
detectorDictionaryPath = paths.lookupTableDir + 'see_detector_dictionary.pkl'


def scan_directory(simulation_directory=None):
    """
    Scan directory to use- simulation_directory if it is given, otherwise simulationScanDir.
    """

    return simulationScanDir if simulation_directory is None else simulation_directory


def scan_name(simulation_directory=None):
    """
    Name of the simulation scan (the last directory of the scan directory), e.g. 'coarse_dens_scan'.
    It is used to label the saved plots, so that simulations of the same name in different scans do not
    overwrite each other's plots.
    """

    return os.path.basename(os.path.normpath(scan_directory(simulation_directory)))


def simulation_output_path(simulationName, simulation_directory=None):
    """
    Location of the main_fsolve.py output file of a simulation.
    """

    return os.path.join(scan_directory(simulation_directory), simulationName, simulationName + '_fsolve_output.h5')


def zeff_label(simulationName, simulation_directory=None):
    """
    Plot label for the Z_eff of a simulation as the shine-through forward model uses it by default (as carbon), e.g.
    'Z$_{eff}$ = 1.5 (C)'.
    """

    with h5py.File(simulation_output_path(simulationName, simulation_directory), 'r') as f:
        if 'Zeff' in f:
            return r'Z$_{eff}$ profile of the simulation (C)'
        return r'Z$_{eff}$ = ' + f"{float(f.attrs.get('Zeff', 1.0)):g} (C)"


def find_simulation_names(simulation_directory=None):
    """
    Find the names of all the simulations in a scan directory that have finished, i.e. that have a
    <simulationName>_fsolve_output.h5 file.

    Parameters
    ----------
    simulation_directory : str
        Scan directory.
        Default is None, which is simulationScanDir.

    Returns
    -------
    simNameList : list of str
        Names of all the finished simulations.
    """

    scanDir = scan_directory(simulation_directory)

    simNameList = [d for d in sorted(os.listdir(scanDir))
                   if os.path.isfile(simulation_output_path(d, scanDir))]

    return simNameList


def parse_simulation_name(simulationName):
    """
    Extract the main vessel and gas box neutral densities from a simulation name.

    The simulation names follow the format
    mainVessel_XXX_gasBox_YYY
    where XXX is the main vessel neutral density (nH_at_wall) and YYY is the gas box neutral density
    (nH_at_wall_GB).

    Parameters
    ----------
    simulationName : str
        Name of the simulation.

    Returns
    -------
    mainVesselDens : float
        Main vessel neutral density. [m^-3]
        None if the name could not be parsed.
    gasBoxDens : float
        Gas box neutral density. [m^-3]
        None if the name could not be parsed.
    """

    match = re.search(r'mainVessel_([0-9.]+e[+-]?[0-9]+)_gasBox_([0-9.]+e[+-]?[0-9]+)', simulationName)

    if match is None:
        return None, None

    return float(match.group(1)), float(match.group(2))


def load_simulation(simulationName, simulation_directory=None):
    """
    Load the ion density and the field geometry from the output of a reduced model simulation.

    Parameters
    ----------
    simulationName : str
        Name of the simulation.
    simulation_directory : str
        Scan directory the simulation is in.
        Default is None, which is simulationScanDir.

    Returns
    -------
    sim : dict
        't'      : 1D array of the simulation times. [s]
        'R'      : 1D array of the midplane radii of the flux surfaces (cell centres). [m]
        'Z'      : 1D array of the axial positions of ni_z, from 0 to L_p. [m]
        'ni_z'   : 3D array of the ion density [time x R x Z]. [m^-3]
        'a0'     : midplane radius of the limiter (edge of the core). [m]
        'a_edge' : midplane radius of the outer edge of the modelled plasma (a0 + d_SOL). [m]
        'Lp'     : distance from the midplane to the mirror throat. [m]
        'Rm'     : mirror ratio B(L_p)/B0.
        'w', 'k' : squareness and taper of the field (Egedal 2022).
    """

    filename = simulation_output_path(simulationName, simulation_directory)

    if not os.path.isfile(filename):
        raise FileNotFoundError(f'No output for {simulationName}. Expected- \n {filename}')

    with h5py.File(filename, 'r') as f:

        sim = {'t': f['t'][:],
               'R': f['R'][:],
               'Z': f['Z_map'][:],
               'ni_z': f['ni_z'][:],
               'a0': float(f.attrs['a0']),
               'a_edge': float(f.attrs['a_edge']),
               'Lp': float(f.attrs['Lp']),
               'Rm': float(f.attrs['R_m']),
               'w': float(f.attrs['w']),
               'k': float(f.attrs['k'])}

    return sim


def mirror_ratio(z, sim):
    """
    Local mirror ratio b = B(z)/B0 of the field used by the simulation.

    This is the Egedal 2022 field shape of the reduced model (get_b_at_z() in
    reduced_mirror_transport/endplug_helpers.py). |z| is clipped to L_p.

    Parameters
    ----------
    z : np.array
        Axial positions. [m]
    sim : dict
        Simulation data from load_simulation().

    Returns
    -------
    b : np.array
        B(z)/B0, 1 at the midplane and Rm at the mirror throat.
    """

    zNorm = np.minimum(np.abs(z), sim['Lp']) / sim['Lp']
    w, k, Rm = sim['w'], sim['k'], sim['Rm']

    return 1 + (Rm - 1) * (np.exp(-(np.abs(zNorm - 1) / w)**k) - np.exp(-w**(-k))) / (1 - np.exp(-w**(-k)))


def density_interpolator(sim):
    """
    Interpolation function for the (r, z) ion density at every simulation time.

    The point (r, z) lies on the flux surface with midplane radius R = r sqrt(b(z)), so the density there is
    ni_z interpolated (linearly) to (R, |z|). The density is the cell centre value of the innermost flux
    surface from the axis out to its centre, and that of the outermost surface from its centre out to the
    edge of the modelled plasma (a_edge). It is 0 beyond a_edge and beyond the mirror throat.

    The line integral of the synthetic diagnostic is linear in the density, so every time is interpolated
    in one call.

    Parameters
    ----------
    sim : dict
        Simulation data from load_simulation().

    Returns
    -------
    interpFunc : function
        interpFunc(r, z) takes 1D arrays of r and z [m] and returns the density [point x time]. [m^-3]
    """

    R = sim['R']

    # Hold the innermost value down to the axis and the outermost one out to the plasma edge
    rGrid = np.concatenate([[0.0], R, [sim['a_edge']]])

    # [R x Z x time]
    dens = np.transpose(sim['ni_z'], (1, 2, 0))
    dens = np.concatenate([dens[:1], dens, dens[-1:]], axis=0)

    interp = RegularGridInterpolator((rGrid, sim['Z']), dens,
                                     method='linear',
                                     bounds_error=False,
                                     fill_value=0.0)

    def interpFunc(r, z):

        r = np.asarray(r, dtype=float)
        z = np.abs(np.asarray(z, dtype=float))

        # Midplane radius of the flux surface through each point
        rMid = r * np.sqrt(mirror_ratio(z, sim))

        # Points beyond the mirror throat fall outside the Z grid, so are given 0
        return interp(np.column_stack((rMid, z)))

    return interpFunc


def load_detector_dictionary(pickleFilePath=detectorDictionaryPath):

    with open(pickleFilePath, 'rb') as pickleFile:
        detDictList = pickle.load(pickleFile)

    return detDictList


def synthetic_see_signal(simulationName, detDictList=None, simulation_directory=None):
    """
    Run the synthetic SEE diagnostic on every timestep of a simulation.

    Parameters
    ----------
    simulationName : str
        Name of the simulation.
    detDictList : list
        List of dictionaries defining the detector parameters.
        Default is None, which loads them from detectorDictionaryPath.
    simulation_directory : str
        Scan directory the simulation is in.
        Default is None, which is simulationScanDir.

    Returns
    -------
    syntheticSignal : np.array
        2D array of the line-integrated density [time x detector]. [m^-2]
        The detectors are in the same order as detDictList.
    simTimeArr : np.array
        1D array of the simulation times. [s]
    """

    if detDictList is None:
        detDictList = load_detector_dictionary()

    sim = load_simulation(simulationName, simulation_directory)
    interpFunc = density_interpolator(sim)

    syntheticSignal = np.zeros(shape=(len(sim['t']), len(detDictList)))

    for i in range(len(detDictList)):

        # Line of sight points of the detector, (r, z) [mm] to [m]
        losPoints = detDictList[i]['los_rz'] / 1e3

        # The points are evenly spaced along the line of sight
        spacing = np.hypot(losPoints[0, 1] - losPoints[0, 0], losPoints[1, 1] - losPoints[1, 0])

        # [point x time]
        densityAlongLos = interpFunc(losPoints[0], losPoints[1])

        syntheticSignal[:, i] = np.trapezoid(densityAlongLos, dx=spacing, axis=0)

    return syntheticSignal, sim['t']


# Plot labels of the input parameters, used to label the simulations of a scan (others are labelled by their name)
parameterLabels = {'nH_at_wall': 'Main Vessel ' + r'$n_n$',
                   'nH_at_wall_GB': 'Gas Box ' + r'$n_n$',
                   'Drr_ie_coeff': r'$D_{ie}$ multiplier'}

# Input parameters that are neutral densities [m^-3]
densityParameters = ('nH_at_wall', 'nH_at_wall_GB')


def simulation_parameters(simulationName, simulation_directory=None):
    """
    Input parameters of a simulation, as stored in the attributes of its output file (e.g. 'Drr_ie_coeff',
    'nH_at_wall').

    The output file also stores run diagnostics as attributes (e.g. 'n_nbi_updates'). These are left out by
    keeping only the names assigned in the simulation's inputs.py, if it is there.
    """

    with h5py.File(simulation_output_path(simulationName, simulation_directory), 'r') as f:
        params = {key: f.attrs[key] for key in f.attrs}

    inputsPath = os.path.join(scan_directory(simulation_directory), simulationName, 'inputs.py')
    if os.path.isfile(inputsPath):
        with open(inputsPath) as f:
            inputNames = set(re.findall(r'^([A-Za-z_]\w*)\s*=', f.read(), flags=re.MULTILINE))
        params = {key: value for key, value in params.items() if key in inputNames}

    return params


def varied_parameters(paramDictList):
    """
    Names of the scalar input parameters whose values are not the same in every simulation of a scan.

    Parameters
    ----------
    paramDictList : list of dict
        Input parameters of each simulation, from simulation_parameters().

    Returns
    -------
    varied : list of str
        Names of the parameters that differ, in alphabetical order.
    """

    commonKeys = set.intersection(*(set(paramDict) for paramDict in paramDictList))

    varied = []
    for key in sorted(commonKeys):

        values = [paramDict[key] for paramDict in paramDictList]

        # Only scalar parameters can label a curve
        if any(np.ndim(value) != 0 for value in values):
            continue

        if any(value != values[0] for value in values[1:]):
            varied.append(key)

    return varied


def parameter_value_label(key, value):
    """
    Label of the value of an input parameter, e.g. '50' or '$5\\times10^{18}\\,m^{-3}$'.
    """

    if key in densityParameters:
        return cvd.density_label(value)

    if isinstance(value, bytes):
        value = value.decode()

    if isinstance(value, (str, bool, np.bool_)):
        return str(value)

    return f'{value:g}'


def simulated_profiles(simulationName, simulation_directory, timeToPlot):
    """
    Midplane n_e [m^-3] and T_e [eV] of a run at the time closest to timeToPlot.

    Returns
    -------
    sim : dict
        'R' [m], 'ne', 'Te', 'a0' [m], 'a_edge' [m], 't' [s].
    """

    with h5py.File(simulation_output_path(simulationName, simulation_directory), 'r') as f:
        t = f['t'][:]
        k = int(np.argmin(np.abs(t - timeToPlot)))
        return {'R': f['R'][:], 'ne': f['ne'][k], 'Te': f['Te'][k] * 1e3, 'a0': float(f.attrs['a0']),
                'a_edge': float(f.attrs['a_edge']), 't': t[k]}


def load_d_ie(simulationName, simulation_directory=None):
    """
    Ion-electron radial diffusion coefficient of a run: the density-weighted mean over the ion speeds of the D_ie
    actually used (classical D_ie times the multiplier of each bin), from the 'D_ie' dataset of the output.

    Returns
    -------
    R : np.array
        Midplane radius of the radial bins (core, then SOL). [m]
    D_ie : np.array
        [time x R]. [m^2/s]
    """

    with h5py.File(simulation_output_path(simulationName, simulation_directory), 'r') as f:
        return f['R'][:], f['D_ie'][:]


def decompose_d(simulationName, simulation_directory, timeIdx):
    """
    The diffusion coefficients of a run at one output time: the total (the 'D_ie' dataset, the density-weighted mean
    over the ion speeds of D_ie + D_anom), D_anom and D_ie.
        D_ie   : from the end of the run, total - D_anom_final (the D_anom the driver saved then), which is exact because
                 D_anom is the same for every ion speed. Taken at timeIdx it would be the small difference of two large
                 numbers: the classical D_ie under Bohm is ~0.02 m^2/s, 1/1000 of D_anom. It varies slowly once the
                 profiles are steady.
        D_anom : Bohm, GyroBohm: recomputed from the T_e of the output at timeIdx with the formula of the driver (it
                 reproduces D_anom_final to 0.1%). CritGrad, Interchange: the relaxed, stiff coefficient lags its target and is
                 ragged near a0, so it cannot be recomputed; D_anom = total - D_ie at timeIdx, set to 0 below 5% of
                 D_ie, where it is the noise of that difference.

    Returns
    -------
    R [m], D_total, D_anom, D_ie : np.array (NR,) [m^2/s]
    """

    with h5py.File(simulation_output_path(simulationName, simulation_directory), 'r') as f:
        R, total, Te = f['R'][:], f['D_ie'][timeIdx], f['Te'][timeIdx]                 # Te [keV]
        att = {k: f.attrs[k] for k in ('D_anom', 'D_anom_coeff', 'D_anom_crit', 'B0', 'a0', 'mu')}
        dIeFinal = f['D_ie'][-1] - np.asarray(f.attrs['D_anom_final'])
    model, C, B0, a0 = str(att['D_anom']), float(att['D_anom_coeff']), abs(float(att['B0'])), float(att['a0'])
    TeEv = np.maximum(Te, 0.0) * 1e3
    dB = TeEv / (16.0 * B0)
    if model == 'Bohm':
        anom = C * dB
    elif model == 'GyroBohm':
        rhoS = np.sqrt(float(att['mu']) * 1.67262192e-27 * TeEv * 1.602176634e-19) / (1.602176634e-19 * B0)
        anom = C * dB * rhoS / a0
    elif model in ('CritGrad', 'Interchange'):
        anom = total - dIeFinal
        return R, total, np.where(anom > 0.05 * dIeFinal, anom, 0.0), dIeFinal
    else:
        anom = np.zeros_like(total)
    return R, total, anom, dIeFinal


def bohm_equivalent_coefficient(simulationName, simulation_directory, timeIdx):
    """
    The coefficient of a run in units of Bohm on axis: D_anom / (T_e / (16 e B0)) at the innermost bin. C for Bohm;
    C rho_s / a0 for gyro-Bohm, with rho_s at the run's own T_e on axis.
    """

    R, _, anom, _ = decompose_d(simulationName, simulation_directory, timeIdx)
    with h5py.File(simulation_output_path(simulationName, simulation_directory), 'r') as f:
        dB0 = f['Te'][timeIdx][0] * 1e3 / (16.0 * abs(float(f.attrs['B0'])))
    return anom[0] / dB0
