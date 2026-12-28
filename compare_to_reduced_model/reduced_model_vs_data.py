"""
This script compares the line-integrated density measured by the SEE detectors to a synthetic diagnostic
run on the output of the reduced mirror model (ReducedMirrorTransport, main_fsolve.py).

It is the reduced model counterpart of compare_to_simulation/cql3d_vs_data.py. The experimental data
handling (loading, discarding bad detectors, up-down symmetrization), the comparison metrics and the
steady state analysis are imported from there, so both comparisons stay consistent.

The reduced model resolves the plasma out to the edge of its scrape-off layer, so the simulation is not
extended with the AXUV plasma radius as it is for CQL3D. That also means the synthetic signal only depends
on the simulated time, and the comparison is made on the timebase of the SEE data itself.

Simulation data
---------------
Each simulation is a directory <scan directory>/<simulationName>/ holding <simulationName>_fsolve_output.h5.
The scan directory is passed to the functions as simulation_directory, and defaults to simulationScanDir.
The 2D density is the recorded ni_z [time x R x Z]: the ion density along each flux surface, labelled by
its midplane radius R, at the axial positions Z_map (0 <= Z <= L_p). Flux conservation puts the flux
surface through a point (r, z) at the midplane radius R = r sqrt(b(z)), where b(z) = B(z)/B0.
"""

import os
import re
import sys
import pickle
import subprocess
import numpy as np
import h5py
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

# The CQL3D comparison scripts, whose experimental data handling and metrics are reused here
compareToSimulationDir = '/home/sanwalka/shinethru/compare_to_simulation'
sys.path.append(compareToSimulationDir)

import cql3d_vs_data as cvd        # noqa: E402
import comparison_metrics as cm    # noqa: E402

# Make the font size larger
plt.rcParams.update({'font.size': 18})

# Default simulation scan directory, used when no simulation_directory is given
simulationScanDir = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/coarse_dens_scan/'

# SEE detector geometry
detectorDictionaryPath = '/home/sanwalka/shinethru/lookup_tables/see_detector_dictionary.pkl'

# Where the plots are saved
plotDir = '/home/sanwalka/shinethru/plots/reduced_model'

# Detectors discarded from the analysis when no others are specified, as their index in detDictList
defaultDetectorsToDrop = cvd.defaultDetectorsToDrop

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

def comparison_title(simulationName, shotnum):
    """
    Title of a plot comparing a simulation to a shot.

    The simulation is labelled by its neutral densities, falling back on its name if they cannot be parsed
    out of it.
    """

    mainVesselDens, gasBoxDens = parse_simulation_name(simulationName)

    if mainVesselDens is not None:
        return (f'{shotnum} vs. \n Main Vessel {cvd.density_label(mainVesselDens)}, '
                f'Gas Box {cvd.density_label(gasBoxDens)}')

    return f'{shotnum} vs. {simulationName}'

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

def load_experimental_data(shotnum, detectorsToDrop=None, makeplot=False):
    """
    Load the experimental data for a given shot, with the bad detectors discarded and the data made up-down
    symmetric (see load_experimental_data() in cql3d_vs_data.py).

    If the data has not been calculated yet, experimental_data.py is run from compare_to_simulation/ to
    calculate it.

    Parameters
    ----------
    shotnum : int
        Shot number.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are discarded from the analysis.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards defaultDetectorsToDrop (the railed detector, index 15).
    makeplot : bool
        Plot the experimental data.
        Default is False.

    Returns
    -------
    detDictList : list
        List of dictionaries with the detector information and the line-integrated density. [m^-2]
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    # cql3d_vs_data runs experimental_data.py relative to the working directory, so it is run from its own
    # directory here instead
    if not os.path.isfile(f'/home/sanwalka/shinethru/data/{shotnum}.pkl'):

        print(f'Experimental data for shot {shotnum} was not calculated. Computing now.')

        subprocess.run([sys.executable, 'experimental_data.py', '-s', f'{shotnum}'],
                       cwd=compareToSimulationDir, check=True)

    return cvd.load_experimental_data(shotnum, makeplot=makeplot, detectorsToDrop=detectorsToDrop)

def experimental_arrays(detDictList, expTMin=None, expTMax=None):
    """
    Put the experimental data on a common timebase.

    The timebase is that of the detector whose data ends first, so that no detector is extrapolated past the
    end of its data.

    Parameters
    ----------
    detDictList : list
        List of detector dictionaries from load_experimental_data().
    expTMin : float
        Start of the experimental time window. [s]
        Default is None, which keeps the data from the start of the shot.
    expTMax : float
        End of the experimental time window. [s]
        Default is None, which keeps the data to the end of the shot.

    Returns
    -------
    expTimeArr : np.array
        1D array of the experimental times. [s]
    expDataArr : np.array
        2D array of the line-integrated density of the detectors with data [detector x time]. [m^-2]
        The detectors are in the same order as detDictList.
    expDataSigmaArr : np.array
        2D array of the uncertainty on expDataArr. [m^-2]
    dataPresent : np.array
        1D boolean array over detDictList of the detectors that have data.
    """

    dataPresent = np.array([detDict['line_integrated_density'] is not None for detDict in detDictList])

    timeList = [detDictList[i]['time_arr_slow'] for i in np.nonzero(dataPresent)[0]]
    dataList = [detDictList[i]['line_integrated_density'] for i in np.nonzero(dataPresent)[0]]
    sigmaList = [detDictList[i]['line_integrated_density_sigma'] for i in np.nonzero(dataPresent)[0]]

    # Timebase of the detector whose data ends first
    expTimeArr = np.asarray(timeList[int(np.argmin([timeArr[-1] for timeArr in timeList]))])

    # Only keep the requested window
    inWindow = np.ones(len(expTimeArr), dtype=bool)
    if expTMin is not None:
        inWindow &= expTimeArr >= expTMin
    if expTMax is not None:
        inWindow &= expTimeArr <= expTMax
    expTimeArr = expTimeArr[inWindow]

    expDataArr = np.array([np.interp(expTimeArr, t, d) for t, d in zip(timeList, dataList)])
    expDataSigmaArr = np.array([np.interp(expTimeArr, t, s) for t, s in zip(timeList, sigmaList)])

    return expTimeArr, expDataArr, expDataSigmaArr, dataPresent

def steady_state_window(expTimeArr, expSignal, simTimeArr, simSignal, steadyStateTol=0.05, expActiveFrac=0.1,
                        innerImpactParam=None, verbose=True):
    """
    Find where the simulation and the experiment are each in steady state, using the innermost chord.

    The experiment is only looked at while it is active (up to tExpEnd, see experiment_end_time() in
    cql3d_vs_data.py), so that the time after the plasma ends does not count as part of its flat-top.

    Parameters
    ----------
    expTimeArr, simTimeArr : np.array
        Experimental and simulated times. [s]
    expSignal, simSignal : np.array
        Experimental and simulated line-integrated density of the innermost chord. [m^-2]
    steadyStateTol : float
        Fractional deviation from the flat-top level still counted as steady state.
        Default is 0.05.
    expActiveFrac : float
        Fraction of its peak the experimental signal has to be above for the experiment to count as active.
        Default is 0.1.
    innerImpactParam : float
        Impact parameter of the innermost chord, only used for the printout. [mm]
        Default is None.
    verbose : bool
        Print the times found.
        Default is True.

    Returns
    -------
    ss : dict
        'tExpEnd'    : last time the experiment is active [s]
        'tExpSteady' : start of the experimental steady state [s]
        'tSimSteady' : start of the simulated steady state [s]
    """

    tExpEnd = cvd.experiment_end_time(expTimeArr, expSignal, frac=expActiveFrac)

    active = expTimeArr <= tExpEnd

    tExpSteady = cvd.steady_state_time(expTimeArr[active], expSignal[active], tol=steadyStateTol)
    tSimSteady = cvd.steady_state_time(simTimeArr, simSignal, tol=steadyStateTol)

    if verbose:
        chordLabel = '' if innerImpactParam is None else f' ({innerImpactParam:.2f} mm)'
        print(f'Innermost chord{chordLabel} reaches steady state at '
              f'{tExpSteady*1e3:.2f} ms in the experiment (active until {tExpEnd*1e3:.2f} ms) '
              f'and {tSimSteady*1e3:.2f} ms in the simulation')

        if tSimSteady >= simTimeArr[-1]:
            print(f'The simulation (ran to {simTimeArr[-1]*1e3:.2f} ms) never reaches steady state')

    return {'tExpEnd': tExpEnd,
            'tExpSteady': tExpSteady,
            'tSimSteady': tSimSteady}

def comparison_data(simulationName, shotnum, metric=cm.normalized_mean_abs_error, expTMin=None, expTMax=None,
                    detectorsToDrop=None, steadyStateTol=0.05, simulation_directory=None, detDictList=None,
                    verbose=True):
    """
    Compare the line-integrated density of a reduced model simulation to that of a shot at every pair of
    simulated and experimental times, and find where each of them is in steady state.

    The synthetic diagnostic is cheap to run on the reduced model, so nothing is cached on disk.

    Parameters
    ----------
    simulationName : str
        Simulation name we want to compare against.
    shotnum : int
        Shot number we want to compare against.
    metric : function
        Comparison metric from comparison_metrics.py.
        Default is cm.normalized_mean_abs_error.
    expTMin : float
        Start of the experimental time window of the comparison. [s]
        Default is None, which keeps the data from the start of the shot.
    expTMax : float
        End of the experimental time window of the comparison. [s]
        Default is None, which keeps the data to the end of the shot.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are left out of the comparison.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards defaultDetectorsToDrop (the railed detector, index 15).
    steadyStateTol : float
        Fractional deviation from the flat-top level of the innermost chord still counted as steady state.
        Default is 0.05.
    simulation_directory : str
        Scan directory the simulation is in.
        Default is None, which is simulationScanDir.
    detDictList : list
        Experimental data from load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop), so that it is
        not reloaded when many simulations are compared against the same shot. It has to have been loaded with
        the same detectorsToDrop.
        Default is None, which loads it.
    verbose : bool
        Print the steady state times.
        Default is True.

    Returns
    -------
    data : dict
        'comparisonArr'    : comparison [simulation time x experimental time]
        'simTimeArr'       : simulation times [s]
        'expTimeArr'       : experimental times [s]
        'innerImpactParam' : impact parameter of the innermost chord with data [mm]
        'expInner'         : experimental signal of the innermost chord on expTimeArr [m^-2]
        'simInner'         : simulated signal of the innermost chord on simTimeArr [m^-2]
        'tExpEnd'          : last time the experiment is active [s]
        'tExpSteady'       : start of the experimental steady state [s]
        'tSimSteady'       : start of the simulated steady state [s]
        'steadyMean'       : average comparison where both are in steady state (NaN if there is no such region)
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    #### Experimental data, with the bad detectors discarded

    if detDictList is None:
        detDictList = load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop)

    # [detector x expTime]
    expTimeArr, expDataArr, expDataSigmaArr, dataPresent = experimental_arrays(detDictList, expTMin, expTMax)

    #### Synthetic diagnostic

    # [simTime x detector]
    syntheticSignal, simTimeArr = synthetic_see_signal(simulationName, detDictList,
                                                       simulation_directory=simulation_directory)

    # [detector x simTime], only the detectors with experimental data
    simDataArr = syntheticSignal.T[dataPresent]

    #### Sort the detectors by impact parameter [m]

    impactParams = np.array([detDict['impact_param_vertical'] for detDict in detDictList])[dataPresent] / 1e3

    sortIdx = np.argsort(impactParams)
    impactParams = impactParams[sortIdx]
    simDataArr = simDataArr[sortIdx]
    expDataArr = expDataArr[sortIdx]
    expDataSigmaArr = expDataSigmaArr[sortIdx]

    #### Compare every simulation time against every experimental time in one call

    # The metrics reduce over the first (detector) axis and broadcast over the rest, so the result is
    # [simTime x expTime]
    comparisonArr = metric(expDataArr = expDataArr[:, np.newaxis, :],
                           expDataSigmaArr = expDataSigmaArr[:, np.newaxis, :],
                           simDataArr = simDataArr[:, :, np.newaxis],
                           impactParams = impactParams,
                           expTime = expTimeArr[np.newaxis, :],
                           simTime = simTimeArr[:, np.newaxis])

    #### Steady state of the innermost chord

    innerIdx = np.argmin(np.abs(impactParams))
    innerImpactParam = impactParams[innerIdx] * 1e3

    ss = steady_state_window(expTimeArr, expDataArr[innerIdx], simTimeArr, simDataArr[innerIdx],
                             steadyStateTol=steadyStateTol, innerImpactParam=innerImpactParam, verbose=verbose)

    steadyMean = cvd.steady_state_average(comparisonArr, simTimeArr, expTimeArr,
                                          ss['tExpSteady'], ss['tSimSteady'], ss['tExpEnd'])

    return {'comparisonArr': comparisonArr,
            'simTimeArr': simTimeArr,
            'expTimeArr': expTimeArr,
            'innerImpactParam': innerImpactParam,
            'expInner': expDataArr[innerIdx],
            'simInner': simDataArr[innerIdx],
            'tExpEnd': ss['tExpEnd'],
            'tExpSteady': ss['tExpSteady'],
            'tSimSteady': ss['tSimSteady'],
            'steadyMean': steadyMean}

def plot_comparison(data, simulationName, shotnum, metricName, detectorsToDrop=None, annotateRegions=True,
                    saveplot=False, simulation_directory=None):
    """
    Plot a comparison from comparison_data().

    The plots are not shown, so that the caller can show or close them.

    Parameters
    ----------
    data : dict
        Output of comparison_data().
    simulationName : str
        Name of the simulation.
    shotnum : int
        Shot number.
    metricName : str
        Name of the comparison metric, from cm.metric_name(), used to label the saved plots.
    detectorsToDrop : list of int
        Detectors that were left out of the comparison, used to label the saved plots.
        Default is None, which is defaultDetectorsToDrop.
    annotateRegions : bool
        Also plot the innermost chord vs. time for the simulation and experiment, and a copy of the comparison
        with the transient and steady state regions marked.
        Default is True.
    saveplot : bool
        Save the plots in plotDir.
        Default is False.
    simulation_directory : str
        Scan directory the simulation is in, used to label the saved plots.
        Default is None, which is simulationScanDir.

    Returns
    -------
    figs : list of matplotlib.figure.Figure
        The figures.
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    comparisonArr = data['comparisonArr']
    simTimeArr = data['simTimeArr']
    expTimeArr = data['expTimeArr']

    saveStem = (plotDir + f'/{shotnum}_vs_{scan_name(simulation_directory)}_{simulationName}_{metricName}'
                f'{cvd.drop_suffix(detectorsToDrop)}')

    if saveplot:
        # Make a directory to store plots if it does not already exist
        os.makedirs(plotDir, exist_ok=True)

    figs = []

    #### Plain comparison

    fig, ax = cvd.plot_comparison_contour(comparisonArr, simTimeArr, expTimeArr, simulationName, shotnum)
    ax.set_title(comparison_title(simulationName, shotnum))
    figs.append(fig)

    if saveplot:
        fig.savefig(saveStem + '.png', dpi=300, bbox_inches='tight')

    if annotateRegions:

        #### Innermost chord vs. time, with the start of the flat-top marked

        figTrace = cvd.plot_innermost_chord_traces(expTimeArr, data['expInner'], data['tExpSteady'],
                                                   simTimeArr, data['simInner'], data['tSimSteady'],
                                                   data['innerImpactParam'], simulationName, shotnum)
        figTrace.axes[0].set_title(comparison_title(simulationName, shotnum))
        figs.append(figTrace)

        if saveplot:
            figTrace.savefig(plotDir + f'/{shotnum}_vs_{scan_name(simulation_directory)}_{simulationName}'
                             f'_innermost_chord{cvd.drop_suffix(detectorsToDrop)}.png',
                             dpi=300, bbox_inches='tight')

        #### Comparison with the transient and steady state regions marked

        figRegions, axRegions = cvd.plot_comparison_contour(comparisonArr, simTimeArr, expTimeArr,
                                                            simulationName, shotnum)
        axRegions.set_title(comparison_title(simulationName, shotnum))
        cvd.annotate_steady_state_regions(axRegions, expTimeArr, simTimeArr,
                                          data['tExpSteady'], data['tSimSteady'], data['tExpEnd'],
                                          steadyMean = data['steadyMean'])
        figs.append(figRegions)

        if saveplot:
            figRegions.savefig(saveStem + '_regions.png', dpi=300, bbox_inches='tight')

    return figs

def compare_simulation_and_experiment(simulationName, shotnum, metric=cm.normalized_mean_abs_error,
                                      makeplot=False, saveplot=False, expTMin=None, expTMax=None,
                                      detectorsToDrop=None, annotateRegions=True, steadyStateTol=0.05,
                                      simulation_directory=None):
    """
    Compare the line-integrated density of a reduced model simulation to that of a shot, at every pair of
    simulated and experimental times.

    Parameters
    ----------
    simulationName : str
        Simulation name we want to compare against.
    shotnum : int
        Shot number we want to compare against.
    metric : function
        Comparison metric from comparison_metrics.py.
        Default is cm.normalized_mean_abs_error.
    makeplot : bool
        Plot the comparison.
        Default is False.
    saveplot : bool
        Save the plots in plotDir.
        Default is False.
    expTMin : float
        Start of the experimental time window of the comparison. [s]
        Default is None, which keeps the data from the start of the shot.
    expTMax : float
        End of the experimental time window of the comparison. [s]
        Default is None, which keeps the data to the end of the shot.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are left out of the comparison.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards defaultDetectorsToDrop (the railed detector, index 15).
    annotateRegions : bool
        With makeplot, also plot the innermost chord vs. time for the simulation and experiment, and a copy of
        the comparison with the transient and steady state regions marked.
        The steady state starts when the innermost chord flat-tops (see steady_state_time() in
        cql3d_vs_data.py).
        Default is True.
    steadyStateTol : float
        Fractional deviation from the flat-top level of the innermost chord still counted as steady state.
        Default is 0.05.
    simulation_directory : str
        Scan directory the simulation is in.
        Default is None, which is simulationScanDir.

    Returns
    -------
    comparisonArr : np.array
        Comparison between the simulation and experiment.
        [simulation time x experimental time]
    simTimeArr : np.array
        Corresponding simulation time. [s]
    expTimeArr : np.array
        Corresponding experimental time. [s]
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    metricName = cm.metric_name(metric)

    data = comparison_data(simulationName, shotnum,
                           metric = metric,
                           expTMin = expTMin,
                           expTMax = expTMax,
                           detectorsToDrop = detectorsToDrop,
                           steadyStateTol = steadyStateTol,
                           simulation_directory = simulation_directory)

    if makeplot:

        plot_comparison(data, simulationName, shotnum, metricName,
                        detectorsToDrop = detectorsToDrop,
                        annotateRegions = annotateRegions,
                        saveplot = saveplot,
                        simulation_directory = simulation_directory)

        if annotateRegions:
            print(f'Mean {metricName} in the steady state region = {data["steadyMean"]:.3g}')

        plt.show()

    return data['comparisonArr'], data['simTimeArr'], data['expTimeArr']

def scan_comparisons(shotnum, metric=cm.normalized_mean_abs_error, simulation_directory=None, simNameList=None,
                     expTMin=None, expTMax=None, detectorsToDrop=None, steadyStateTol=0.05):
    """
    Run comparison_data() for every simulation in a scan, loading the experimental data only once.

    Parameters
    ----------
    shotnum : int
        Shot number the simulations are compared against.
    metric : function
        Comparison metric from comparison_metrics.py.
        Default is cm.normalized_mean_abs_error.
    simulation_directory : str
        Scan directory.
        Default is None, which is simulationScanDir.
    simNameList : list of str
        Simulations to compare.
        Default is None, which is every finished simulation in the scan directory.
    expTMin, expTMax, detectorsToDrop, steadyStateTol :
        See comparison_data().

    Returns
    -------
    comparisonDict : dict
        Output of comparison_data() keyed by simulation name.
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    if simNameList is None:
        simNameList = find_simulation_names(simulation_directory)

    detDictList = load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop)

    comparisonDict = {}

    for simulationName in simNameList:

        comparisonDict[simulationName] = comparison_data(simulationName, shotnum,
                                                         metric = metric,
                                                         expTMin = expTMin,
                                                         expTMax = expTMax,
                                                         detectorsToDrop = detectorsToDrop,
                                                         steadyStateTol = steadyStateTol,
                                                         simulation_directory = simulation_directory,
                                                         detDictList = detDictList,
                                                         verbose = False)

    return comparisonDict

def best_steady_state_simulation(comparisonDict, metricName):
    """
    Simulation of a scan that best matches the experiment in steady state.

    Lower is better for every metric apart from the scale factor, where 1 is. Simulations that never reach
    steady state, or whose neutral densities cannot be parsed from their name, are left out, as they are in
    plot_steady_state_scan().

    Parameters
    ----------
    comparisonDict : dict
        Output of scan_comparisons().
    metricName : str
        Name of the comparison metric, from cm.metric_name().

    Returns
    -------
    bestSimulationName : str
        Name of the best simulation. None if no simulation reaches steady state.
    """

    steadyMeanDict = {}

    for simulationName, data in comparisonDict.items():

        if parse_simulation_name(simulationName)[0] is None:
            continue

        if data['tSimSteady'] >= data['simTimeArr'][-1]:
            continue

        # The steady state plot is on a log scale, so only positive values are counted
        if np.isfinite(data['steadyMean']) and data['steadyMean'] > 0:
            steadyMeanDict[simulationName] = data['steadyMean']

    if len(steadyMeanDict) == 0:
        return None

    if metricName.startswith('best_fit_scale_factor'):
        return min(steadyMeanDict, key=lambda name: np.abs(np.log(steadyMeanDict[name])))

    return min(steadyMeanDict, key=steadyMeanDict.get)

def best_steady_state_times(data, metricName):
    """
    Pair of simulated and experimental times with the best comparison in the region where both the
    simulation and the experiment are in steady state.

    Lower is better for every metric apart from the scale factor, where 1 is.

    Parameters
    ----------
    data : dict
        Output of comparison_data().
    metricName : str
        Name of the comparison metric, from cm.metric_name().

    Returns
    -------
    tSimBest : float
        Simulated time of the best match. [s]
        None if the steady state region has no finite comparison.
    tExpBest : float
        Experimental time of the best match. [s]
        None if the steady state region has no finite comparison.
    """

    simTimeArr = data['simTimeArr']
    expTimeArr = data['expTimeArr']

    # Same region as cvd.steady_state_average()
    simIn = simTimeArr >= data['tSimSteady']
    expIn = (expTimeArr >= data['tExpSteady']) & (expTimeArr <= data['tExpEnd'])

    region = data['comparisonArr'][np.ix_(simIn, expIn)]

    with np.errstate(divide='ignore', invalid='ignore'):
        score = np.abs(np.log(region)) if metricName.startswith('best_fit_scale_factor') else region

    score = np.where(np.isfinite(score), score, np.inf)

    if score.size == 0 or not np.isfinite(score).any():
        return None, None

    simIdx, expIdx = np.unravel_index(np.argmin(score), score.shape)

    return simTimeArr[simIn][simIdx], expTimeArr[expIn][expIdx]

def plot_simulation_scan_panel(shotnum, metric=cm.normalized_mean_abs_error, simulation_directory=None,
                               simNameList=None, expTMin=None, expTMax=None, vmin=None, vmax=None,
                               detectorsToDrop=None, saveplot=False, showPlot=True, comparisonDict=None):
    """
    Make a panel plot of the comparison between the experiment and every simulation in a scan.

    The columns are the gas box neutral density and the rows are the main vessel neutral density (both
    increasing). All the sub-plots share the same colorbar so that they can be compared directly.

    Parameters
    ----------
    shotnum : int
        Shot number the simulations are compared against.
    metric : function
        Comparison metric from comparison_metrics.py.
        Default is cm.normalized_mean_abs_error.
    simulation_directory : str
        Scan directory.
        Default is None, which is simulationScanDir.
    simNameList : list of str
        Simulations to include in the plot.
        Default is None, which is every finished simulation in the scan directory.
    expTMin, expTMax : float
        Experimental time window of the comparison. [s]
        Default is None, which is the whole shot.
    vmin : float
        Lower limit of the shared colorbar.
        Default is None, in which case it is taken from the data.
    vmax : float
        Upper limit of the shared colorbar.
        Default is None, in which case it is taken from the data.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors left out of the comparison.
        Default is None, which is defaultDetectorsToDrop (the railed detector, index 15).
    saveplot : bool
        Save the plot in plotDir.
        Default is False.
    showPlot : bool
        Show the plot. Otherwise it is closed.
        Default is True.
    comparisonDict : dict
        Pre-computed output of scan_comparisons() for the same metric, window and detectors.
        Default is None, which computes it.

    Returns
    -------
    None
    """

    import matplotlib.ticker as ticker
    from matplotlib.colors import LogNorm

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    # Name of the comparison metric, used to label the plot
    metricName = cm.metric_name(metric)

    if comparisonDict is None:
        comparisonDict = scan_comparisons(shotnum, metric=metric, simulation_directory=simulation_directory,
                                          simNameList=simNameList, expTMin=expTMin, expTMax=expTMax,
                                          detectorsToDrop=detectorsToDrop)

    # =========================================================================
    # Comparison data keyed by (mainVesselDens, gasBoxDens)
    # =========================================================================

    dataDict = {}

    for simulationName, data in comparisonDict.items():

        mainVesselDens, gasBoxDens = parse_simulation_name(simulationName)

        if mainVesselDens is None:
            print(f'Could not parse the neutral densities from {simulationName}. Skipping it.')
            continue

        dataDict[(mainVesselDens, gasBoxDens)] = (data['comparisonArr'], data['simTimeArr'], data['expTimeArr'],
                                                  simulationName)

    if len(dataDict) == 0:
        print(f'No {metricName} comparison data for shot {shotnum}.')
        return

    # =========================================================================
    # Set up the grid of the panel plot
    # =========================================================================

    # Unique densities, in increasing order
    mainVesselDensArr = np.array(sorted(set([key[0] for key in dataDict.keys()])))
    gasBoxDensArr = np.array(sorted(set([key[1] for key in dataDict.keys()])))

    nRows = len(mainVesselDensArr)
    nCols = len(gasBoxDensArr)

    # =========================================================================
    # Shared color scale across every sub-plot
    # =========================================================================

    # Ignore any non-finite values (e.g. overflow in the metric) when setting the color scale
    finiteArrs = [arr[np.isfinite(arr)] for arr, _, _, _ in dataDict.values()]

    if vmin is None:
        # Smallest positive value across all the simulations
        vmin = np.min([arr[arr > 0].min() for arr in finiteArrs if np.any(arr > 0)])
        vmin = max(1e-5, vmin)
    if vmax is None:
        vmax = np.max([arr.max() for arr in finiteArrs if arr.size > 0])

    # Common set of log-spaced levels so every panel uses the same colors
    logLevels = np.logspace(np.log10(vmin), np.log10(vmax), 100)
    norm = LogNorm(vmin=vmin, vmax=vmax)

    # =========================================================================
    # Make the plot
    # =========================================================================

    # Smaller fonts since there are a lot of sub-plots
    with plt.rc_context({'font.size': 10}):

        fig, axs = plt.subplots(nRows, nCols,
                                figsize = (4*nCols, 3.2*nRows),
                                squeeze = False,
                                sharex = True)

        pltObj = None

        for i in range(nRows):
            for j in range(nCols):

                ax = axs[i, j]

                key = (mainVesselDensArr[i], gasBoxDensArr[j])

                if key not in dataDict:
                    # No data for this combination of densities
                    ax.set_axis_off()
                    continue

                comparisonArr, simTimeArr, expTimeArr, simulationName = dataDict[key]

                X, Y = np.meshgrid(expTimeArr*1e3, simTimeArr*1e3)

                pltObj = ax.contourf(X, Y, np.clip(comparisonArr, vmin, vmax),
                                     levels = logLevels,
                                     norm = norm,
                                     cmap = 'viridis')

                # Only label the outer axes
                if i == nRows-1:
                    ax.set_xlabel('Experimental Time [ms]')
                if j == 0:
                    ax.set_ylabel('Simulation Time [ms]')

        fig.tight_layout(rect=[0.04, 0, 0.92, 0.97])

        # The grid cell each sub-plot was given by tight_layout(). The sub-plots are resized
        # within their cells below, so everything else is placed relative to the cells.
        cells = [[axs[i, j].get_position() for j in range(nCols)] for i in range(nRows)]

        figWidthIn, figHeightIn = fig.get_size_inches()

        # Every sub-plot uses the same scale [in/ms] on both axes, so that the height of each
        # one shows how long that simulation ran for. The scale is the largest one at which
        # the longest simulation still fits in its cell.
        expSpan = max(np.ptp(expTimeArr) for _, _, expTimeArr, _ in dataDict.values()) * 1e3
        simSpan = max(np.ptp(simTimeArr) for _, simTimeArr, _, _ in dataDict.values()) * 1e3
        scale = min(min(cell.width for row in cells for cell in row) * figWidthIn / expSpan,
                    min(cell.height for row in cells for cell in row) * figHeightIn / simSpan)

        for i in range(nRows):
            for j in range(nCols):

                key = (mainVesselDensArr[i], gasBoxDensArr[j])

                if key not in dataDict:
                    continue

                _, simTimeArr, expTimeArr, _ = dataDict[key]

                axWidth = scale * np.ptp(expTimeArr) * 1e3 / figWidthIn
                axHeight = scale * np.ptp(simTimeArr) * 1e3 / figHeightIn

                # Centered horizontally and sat on the bottom of the cell, so that every
                # simulation starts from the same baseline
                cell = cells[i][j]
                axs[i, j].set_position([cell.x0 + 0.5*(cell.width - axWidth), cell.y0,
                                        axWidth, axHeight])

                axs[i, j].set_xlim(expTimeArr.min()*1e3, expTimeArr.max()*1e3)
                axs[i, j].set_ylim(simTimeArr.min()*1e3, simTimeArr.max()*1e3)

        # Offsets from the grid in points, converted to figure fractions. Figure text is used
        # rather than annotations so that bbox_inches='tight' keeps it in the saved image.
        figWidthPts, figHeightPts = 72 * figWidthIn, 72 * figHeightIn

        # Label the rows and columns with the neutral densities. The units are in the
        # row and column titles, so they are left off the individual labels.
        for j in range(nCols):
            fig.text(0.5*(cells[0][j].x0 + cells[0][j].x1), cells[0][j].y1 + 10/figHeightPts,
                     cvd.density_label(gasBoxDensArr[j], units=False),
                     ha = 'center', va = 'bottom', fontsize = 24)
        for i in range(nRows):
            fig.text(cells[i][0].x0 - 60/figWidthPts, 0.5*(cells[i][0].y0 + cells[i][0].y1),
                     cvd.density_label(mainVesselDensArr[i], units=False),
                     ha = 'right', va = 'center', fontsize = 24, rotation = 90)

        # The titles are centered on the grid of sub-plots
        topPos = cells[0][0]
        gridCenterX = 0.5 * (topPos.x0 + cells[0][-1].x1)
        gridCenterY = 0.5 * (cells[-1][0].y0 + topPos.y1)

        # Column title, above the column labels
        fig.text(gridCenterX, topPos.y1 + 50/figHeightPts,
                 r'Gas Box Density [$\mathrm{m^{-3}}$]',
                 ha = 'center', va = 'bottom', fontsize = 26)

        # Row title, to the left of the row labels
        fig.text(topPos.x0 - 100/figWidthPts, gridCenterY,
                 r'Main Vessel Density [$\mathrm{m^{-3}}$]',
                 ha = 'right', va = 'center', fontsize = 26, rotation = 90)

        # Figure title, above the column title
        fig.text(gridCenterX, topPos.y1 + 95/figHeightPts,
                 f'{shotnum} vs. {scan_name(simulation_directory)} using {metricName}',
                 ha = 'center', va = 'bottom', fontsize = 30)

        # Single shared colorbar for all the sub-plots
        if pltObj is not None:

            cbarAx = fig.add_axes([0.94, 0.1, 0.015, 0.8])

            cbar = fig.colorbar(pltObj, cax=cbarAx)
            cbar.locator = ticker.LogLocator(base=10.0, numticks=10)
            cbar.update_ticks()
            cbar.ax.tick_params(labelsize=20)
            # The metric is named in the figure title
            cbar.set_label('Comparison', rotation=90, fontsize=24)

        if saveplot:

            # Make a directory to store plots if it does not already exist
            os.makedirs(plotDir, exist_ok=True)

            savePath = (plotDir + f'/{shotnum}_{scan_name(simulation_directory)}_scan_panel_{metricName}'
                        f'{cvd.drop_suffix(detectorsToDrop)}.png')
            print(f'Saving the panel plot to {savePath}')
            # The titles sit outside the area tight_layout() arranges, so the saved image is
            # cropped to include them
            fig.savefig(savePath, dpi=300, bbox_inches='tight')

        if showPlot:
            plt.show()
        else:
            plt.close(fig)

    return

def plot_steady_state_scan(shotnum, metric=cm.normalized_mean_abs_error, simulation_directory=None,
                           simNameList=None, expTMin=None, expTMax=None, detectorsToDrop=None, steadyStateTol=0.05,
                           saveplot=False, showPlot=True, comparisonDict=None):
    """
    Contour plot of the steady state comparison over a whole simulation scan.

    For each simulation the comparison is averaged over the region where both the simulation and the experiment
    are in steady state (see comparison_data()), which reduces it to a single number. That number is then
    plotted against the gas box (x) and main vessel (y) neutral densities.

    Parameters
    ----------
    shotnum : int
        Shot number the simulations are compared against.
    metric : function
        Comparison metric from comparison_metrics.py.
        Default is cm.normalized_mean_abs_error.
    simulation_directory : str
        Scan directory.
        Default is None, which is simulationScanDir.
    simNameList : list of str
        Simulations to include.
        Default is None, which is every finished simulation in the scan directory.
    expTMin, expTMax, detectorsToDrop, steadyStateTol :
        See comparison_data().
    saveplot : bool
        Save the plot in plotDir.
        Default is False.
    showPlot : bool
        Show the plot. Otherwise it is closed.
        Default is True.
    comparisonDict : dict
        Pre-computed output of scan_comparisons() for the same metric, window, detectors and steadyStateTol.
        Default is None, which computes it.

    Returns
    -------
    mainVesselDensArr : np.array
        Main vessel neutral densities of the scan (rows). [m^-3]
    gasBoxDensArr : np.array
        Gas box neutral densities of the scan (columns). [m^-3]
    steadyMeanArr : np.array
        Steady state average comparison [mainVesselDens x gasBoxDens]. NaN where there is no data.
    """

    import matplotlib.ticker as ticker
    from matplotlib.colors import LogNorm

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    metricName = cm.metric_name(metric)

    if comparisonDict is None:
        comparisonDict = scan_comparisons(shotnum, metric=metric, simulation_directory=simulation_directory,
                                          simNameList=simNameList, expTMin=expTMin, expTMax=expTMax,
                                          detectorsToDrop=detectorsToDrop, steadyStateTol=steadyStateTol)

    #### Steady state average of every simulation

    # Keyed by (mainVesselDens, gasBoxDens)
    steadyMeanDict = {}

    for simulationName, data in comparisonDict.items():

        mainVesselDens, gasBoxDens = parse_simulation_name(simulationName)

        if mainVesselDens is None:
            print(f'Could not parse the neutral densities from {simulationName}. Skipping it.')
            continue

        # A simulation that never flat-tops (e.g. one that stopped early) has no steady state to compare, so
        # it is left out rather than represented by its last time slice
        if data['tSimSteady'] >= data['simTimeArr'][-1]:
            print(f'{simulationName} (ran to {data["simTimeArr"][-1]*1e3:.2f} ms) never reaches steady state. '
                  'Leaving it out.')
            steadyMeanDict[(mainVesselDens, gasBoxDens)] = np.nan
            continue

        steadyMeanDict[(mainVesselDens, gasBoxDens)] = data['steadyMean']

    if len(steadyMeanDict) == 0:
        print(f'No {metricName} comparison data for shot {shotnum}.')
        return None, None, None

    # Unique densities, in increasing order
    mainVesselDensArr = np.array(sorted(set(key[0] for key in steadyMeanDict)))
    gasBoxDensArr = np.array(sorted(set(key[1] for key in steadyMeanDict)))

    # [mainVesselDens x gasBoxDens]
    steadyMeanArr = np.full((len(mainVesselDensArr), len(gasBoxDensArr)), np.nan)
    for (mainVesselDens, gasBoxDens), value in steadyMeanDict.items():
        steadyMeanArr[np.searchsorted(mainVesselDensArr, mainVesselDens),
                      np.searchsorted(gasBoxDensArr, gasBoxDens)] = value

    #### Make the plot

    # Each simulation is drawn as an equal square, so the squares sit on the index of each density in the
    # scan and the ticks are labelled with the densities themselves
    X, Y = np.meshgrid(np.arange(len(gasBoxDensArr)), np.arange(len(mainVesselDensArr)))

    plotArr = np.ma.masked_invalid(steadyMeanArr)
    plotArr = np.ma.masked_less_equal(plotArr, 0)

    if plotArr.mask.all():
        print(f'No simulation in the scan reaches steady state, so there is nothing to plot.')
        return mainVesselDensArr, gasBoxDensArr, steadyMeanArr

    # Square figure, as the axes have an equal aspect and a wide figure leaves the colorbar detached from them
    fig = plt.figure(figsize=(8.5, 8), layout='constrained')
    ax = fig.add_subplot(111)

    # Simulations without a steady state are left as grey squares
    ax.set_facecolor('0.85')

    # The squares are centred on each simulation, so their edges sit half way between them
    xEdges = np.arange(len(gasBoxDensArr) + 1) - 0.5
    yEdges = np.arange(len(mainVesselDensArr) + 1) - 0.5

    # The bottom of the colorbar is taken down to the decade below the data, so that the colorbar always has
    # at least one labelled decade below the best match
    vmin = 10**np.floor(np.log10(plotArr.min()))
    vmax = plotArr.max()

    pltObj = ax.pcolormesh(xEdges, yEdges, plotArr,
                           norm = LogNorm(vmin=vmin, vmax=vmax),
                           cmap = 'viridis',
                           edgecolors = 'w',
                           linewidth = 1)

    ax.set_aspect('equal')

    # Simulations without a steady state
    if np.ma.getmaskarray(plotArr).any():
        mask = np.ma.getmaskarray(plotArr)
        ax.scatter(X[mask], Y[mask], marker='x', color='0.4', s=120, linewidths=2, zorder=3,
                   label='No steady state')

    # Best match, chosen the same way as in the __main__ block, which plots it in more detail
    bestMainVesselDens, bestGasBoxDens = parse_simulation_name(best_steady_state_simulation(comparisonDict,
                                                                                            metricName))
    bestIdx = (np.searchsorted(mainVesselDensArr, bestMainVesselDens),
               np.searchsorted(gasBoxDensArr, bestGasBoxDens))

    ax.scatter(X[bestIdx], Y[bestIdx], marker='*', color='r', edgecolor='k', s=500, zorder=4,
               label = (f'Best: Main Vessel {cvd.density_label(mainVesselDensArr[bestIdx[0]], units=False)}, '
                        f'Gas Box {cvd.density_label(gasBoxDensArr[bestIdx[1]], units=False)}'))

    print(f'Best steady state match for shot {shotnum} ({metricName}): '
          f'main vessel {mainVesselDensArr[bestIdx[0]]:.1e} m^-3, gas box {gasBoxDensArr[bestIdx[1]]:.1e} m^-3, '
          f'value {steadyMeanArr[bestIdx]:.3g}')

    # Rotated so the labels of neighbouring squares do not run into each other
    ax.set_xticks(np.arange(len(gasBoxDensArr)), [cvd.density_label(d, units=False) for d in gasBoxDensArr],
                  rotation=45, ha='right', rotation_mode='anchor')
    ax.set_yticks(np.arange(len(mainVesselDensArr)),
                  [cvd.density_label(d, units=False) for d in mainVesselDensArr])

    ax.set_xlabel(r'Gas Box Density [$\mathrm{m^{-3}}$]')
    ax.set_ylabel(r'Main Vessel Density [$\mathrm{m^{-3}}$]')
    ax.set_title(f'{shotnum} Steady State vs. {scan_name(simulation_directory)}\n'
                 f'using {cvd.metric_label(metricName)}')

    # Below everything else, so it does not run into the x-axis label
    fig.legend(loc='outside lower center', frameon=False)

    # Same log colorbar as the comparison plots. It is placed against the axes so that it is the same height
    # as the grid of squares.
    cbar = fig.colorbar(pltObj, cax=ax.inset_axes([1.04, 0, 0.05, 1]))
    cbar.locator = ticker.LogLocator(base=10.0, numticks=10)
    cbar.update_ticks()
    cbar.set_label('Steady State Comparison', rotation=90)

    if saveplot:

        os.makedirs(plotDir, exist_ok=True)

        savePath = (plotDir + f'/{shotnum}_{scan_name(simulation_directory)}_scan_steady_state_{metricName}'
                    f'{cvd.drop_suffix(detectorsToDrop)}.png')
        print(f'Saving the steady state scan plot to {savePath}')
        fig.savefig(savePath, dpi=300, bbox_inches='tight')

    if showPlot:
        plt.show()
    else:
        plt.close(fig)

    return mainVesselDensArr, gasBoxDensArr, steadyMeanArr

#%% Comparison in shine-through fraction

def fraction_comparison_data(simulationName, measuredData, metric=cm.normalized_mean_abs_error,
                             simulation_directory=None, zeff=None, stopping='plasma', seeYield=None,
                             steadyStateTol=0.05):
    """
    Compare a measured shine-through fraction at one time with the fraction predicted from a simulation at every
    simulation time, with the forward model of reduced_model_shinethru_fraction.py (ADAS beam stopping, the full,
    1/2 and 1/3 energy components, the offset and background corrections of the measurement).

    The comparison is made on the attenuation A = -ln f, which is linear in the density like int n dl, so the
    metrics of comparison_metrics.py mean the same as in comparison_data(). The steady state of the simulation is
    found on the int n dl of its innermost chord, as in comparison_data(). The measurement is at a single time (the
    multi-shot mean of reduced_model_shinethru_fraction.average_measured_at_time() is), so its steady state window
    is that time.

    Parameters
    ----------
    simulationName : str
        Simulation to compare.
    measuredData : dict
        Measured fraction at one time, from measured_at_time() or average_measured_at_time() in
        reduced_model_shinethru_fraction.py.
    metric : function
        Comparison metric from comparison_metrics.py. Default is cm.normalized_mean_abs_error. A metric with a
        density floor needs it below the attenuation (~0.3-1.5), e.g. partial(cm.log_ratio_rms, densFloor=1e-6).
    simulation_directory : str
        Scan directory. Default is None, which is simulationScanDir.
    zeff : see reduced_model_shinethru_fraction.zeff_function(). Default is None, the Z_eff of the simulation (as
        carbon), so the impurities the simulation has are in the forward model too.
    stopping : str
        'plasma', 'analytic' or 'table' (reduced_model_shinethru_fraction.attenuation_coefficient()).
        Default is 'plasma'.
    seeYield : str
        SEE yield model for the weights of the energy components. Default is None, which is
        reduced_model_shinethru_fraction.defaultSeeYield.
    steadyStateTol : float
        Fractional deviation from the flat-top level of the innermost chord still counted as steady state.
        Default is 0.05.

    Returns
    -------
    data : dict
        The keys of comparison_data() (with expTimeArr the single measured time, and tExpSteady = tExpEnd = it), plus
        'predicted' : predicted fraction [simulation time x detector]
        'measured'  : measured fraction [detector]
        'impactParams' : impact parameters of the detectors [m]
    """

    # Imported here, as reduced_model_shinethru_fraction imports this module
    import reduced_model_shinethru_fraction as rsf

    md = measuredData
    gasType = md['gasType'] if md['gasType'] in rsf.lookupTableFiles else 'Hydrogen'
    beamMass = rsf.beamMasses.get(md['gasType'], 1.0)
    beamVoltage = md['beamVoltage']

    if seeYield is None:
        seeYield = rsf.defaultSeeYield

    components = None if stopping == 'table' else rsf.beam_component_weights(beamVoltage, gasType, seeYield=seeYield)
    tableCrossSection = rsf.lookup_table_cross_section(beamVoltage, gasType) if stopping == 'table' else None

    sim = rsf.load_plasma_profiles(simulationName, simulation_directory)

    geometry = load_detector_dictionary()
    detWithData = [geometry[i] for i in md['detectors']]

    predicted = np.zeros((len(sim['t']), len(detWithData)))
    lineDensity = np.zeros((len(sim['t']), len(detWithData)))
    for k in range(len(sim['t'])):
        predicted[k], lineDensity[k] = rsf.predicted_fraction(sim, k, detWithData, beamVoltage, beamMass, zeff=zeff,
                                                              stopping=stopping, tableCrossSection=tableCrossSection,
                                                              components=components)

    impactParams = np.asarray(md['impactParams'])

    # Attenuation, [detector x simTime x expTime]
    expA = -np.log(md['measured'])
    expASigma = md['sigmaThick'] / md['measured']
    simA = -np.log(predicted).T

    simTimeArr = sim['t']
    expTimeArr = np.array([md['tExp']])

    comparisonArr = metric(expDataArr = expA[:, np.newaxis, np.newaxis],
                           expDataSigmaArr = expASigma[:, np.newaxis, np.newaxis],
                           simDataArr = simA[:, :, np.newaxis],
                           impactParams = impactParams,
                           expTime = expTimeArr[np.newaxis, :],
                           simTime = simTimeArr[:, np.newaxis])

    # Steady state of the simulation from the int n dl of its innermost chord, as in comparison_data()
    innerIdx = np.argmin(np.abs(impactParams))
    tSimSteady = cvd.steady_state_time(simTimeArr, lineDensity[:, innerIdx], tol=steadyStateTol)

    steadyMean = cvd.steady_state_average(comparisonArr, simTimeArr, expTimeArr, md['tExp'], tSimSteady, md['tExp'])

    return {'comparisonArr': comparisonArr,
            'simTimeArr': simTimeArr,
            'expTimeArr': expTimeArr,
            'innerImpactParam': impactParams[innerIdx] * 1e3,
            'expInner': expA[innerIdx] * np.ones(1),
            'simInner': simA[innerIdx],
            'tExpEnd': md['tExp'],
            'tExpSteady': md['tExp'],
            'tSimSteady': tSimSteady,
            'steadyMean': steadyMean,
            'predicted': predicted,
            'measured': md['measured'],
            'impactParams': impactParams}

def fraction_scan_comparisons(measuredData, metric=cm.normalized_mean_abs_error, simulation_directory=None,
                              simNameList=None, zeff=None, stopping='plasma', seeYield=None, steadyStateTol=0.05):
    """
    Run fraction_comparison_data() for every simulation in a scan. The output can be given to
    plot_steady_state_scan() and best_steady_state_simulation() as comparisonDict.

    Parameters
    ----------
    measuredData : dict
        Measured fraction at one time (see fraction_comparison_data()).
    simNameList : list of str
        Simulations to compare. Default is None, which is every finished simulation in the scan directory.
    metric, simulation_directory, zeff, stopping, seeYield, steadyStateTol :
        See fraction_comparison_data().

    Returns
    -------
    comparisonDict : dict
        Output of fraction_comparison_data() keyed by simulation name.
    """

    if simNameList is None:
        simNameList = find_simulation_names(simulation_directory)

    return {simulationName: fraction_comparison_data(simulationName, measuredData, metric=metric,
                                                     simulation_directory=simulation_directory, zeff=zeff,
                                                     stopping=stopping, seeYield=seeYield,
                                                     steadyStateTol=steadyStateTol)
            for simulationName in simNameList}

def compare_all_simulations(shotnum, simulation_directory, metricList=None, makeIndividualPlots=True,
                            makePanelPlot=True, makeSteadyStatePlot=True, expTMin=None, expTMax=None,
                            detectorsToDrop=None, steadyStateTol=0.05):
    """
    Compare a given shot against every simulation in a 2D scan directory, using every comparison metric.

    Only the simulations that have finished (that have a <simulationName>_fsolve_output.h5) are compared, so this
    can be run while the scan is still going.

    Parameters
    ----------
    shotnum : int
        Shot number we want to compare against.
    simulation_directory : str
        The 2D scan directory, holding one sub-directory per simulation named mainVessel_XXX_gasBox_YYY,
        e.g. '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/coarse_dens_scan/'.
    metricList : list of functions
        Comparison metrics from comparison_metrics.py.
        Default is None, in which case every metric in cm.METRICS is used.
    makeIndividualPlots : bool
        Save the individual comparison plots (see plot_comparison()) of each simulation and metric to plotDir.
        They are closed rather than shown, as there are three per simulation.
        Default is True.
    makePanelPlot : bool
        Make (and save) the panel plot of the whole scan for each metric.
        Default is True.
    makeSteadyStatePlot : bool
        Make (and save) the contour plot of the steady state average comparison over the scan for each metric.
        Default is True.
    expTMin : float
        Start of the experimental time window of the comparison. [s]
        Default is None, which keeps the data from the start of the shot.
    expTMax : float
        End of the experimental time window of the comparison. [s]
        Default is None, which keeps the data to the end of the shot.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are left out of the comparison,
        e.g. [9, 13, 15] for the detectors at -5.24 cm, 0.55 cm and -13.68 cm.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards defaultDetectorsToDrop (the railed detector, index 15).
    steadyStateTol : float
        Fractional deviation from the flat-top level of the innermost chord still counted as steady state.
        Default is 0.05.

    Returns
    -------
    results : dict
        Output of scan_comparisons() (comparison_data() of every simulation), keyed by metric name.
    """

    # Use every metric by default
    if metricList is None:
        metricList = cm.METRICS

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    # Every finished simulation in the scan
    simNameList = find_simulation_names(simulation_directory)

    numSubDirs = len([d for d in os.listdir(simulation_directory)
                      if os.path.isdir(os.path.join(simulation_directory, d))])
    print(f'{len(simNameList)} of the {numSubDirs} directories in {simulation_directory} have a finished simulation')

    if len(simNameList) == 0:
        return {}

    results = {}

    for metric in metricList:

        metricName = cm.metric_name(metric)

        print(f'Using the comparison metric {metricName}')

        comparisonDict = scan_comparisons(shotnum, metric=metric, simulation_directory=simulation_directory,
                                          simNameList=simNameList, expTMin=expTMin, expTMax=expTMax,
                                          detectorsToDrop=detectorsToDrop, steadyStateTol=steadyStateTol)

        results[metricName] = comparisonDict

        # Individual plots of every simulation, saved and closed
        if makeIndividualPlots:

            for simulationName, data in comparisonDict.items():

                figs = plot_comparison(data, simulationName, shotnum, metricName,
                                       detectorsToDrop = detectorsToDrop,
                                       saveplot = True,
                                       simulation_directory = simulation_directory)

                for fig in figs:
                    plt.close(fig)

        # Panel plot of the scan
        if makePanelPlot:

            plot_simulation_scan_panel(shotnum, metric=metric, simulation_directory=simulation_directory,
                                       detectorsToDrop=detectorsToDrop, saveplot=True,
                                       comparisonDict=comparisonDict)

        # Steady state average of each simulation over the scan
        if makeSteadyStatePlot:

            plot_steady_state_scan(shotnum, metric=metric, simulation_directory=simulation_directory,
                                   detectorsToDrop=detectorsToDrop, steadyStateTol=steadyStateTol, saveplot=True,
                                   comparisonDict=comparisonDict)

    return results

if __name__ == '__main__':

    # 2D scan directory
    simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/coarse_dens_scan/'
    # Shot number
    shotnum = 260709060
    # Discard the detectors at -5.24 cm, 0.55 cm and -13.68 cm
    detectorsToDrop = [9, 13, 15]
    # Experimental time window of the comparison [s]
    expTMin = 2e-3
    expTMax = 12e-3
    # Comparison metric
    metric = cm.normalized_mean_abs_error
    metricName = cm.metric_name(metric)

    # Load the experimental data for a given shot
    # detDictList = load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop, makeplot=True)

    #### 1. Steady state comparison of the experiment against every simulation in the scan

    results = compare_all_simulations(shotnum, simulation_directory,
                                      metricList=[metric],
                                      makeIndividualPlots=False, makePanelPlot=False, makeSteadyStatePlot=True,
                                      expTMin=expTMin, expTMax=expTMax, detectorsToDrop=detectorsToDrop)

    comparisonDict = results.get(metricName, {})

    # The simulation starred in the steady state plot
    bestSimName = best_steady_state_simulation(comparisonDict, metricName)

    if bestSimName is None:
        sys.exit(f'No simulation in {simulation_directory} reaches steady state, so there is no best match to plot.')

    bestData = comparisonDict[bestSimName]
    print(f'Best steady state match: {bestSimName} ({metricName} = {bestData["steadyMean"]:.3g})')

    #### 2. Annotated comparison and innermost chord traces of the best simulation

    # The experimental window is cut at the end of the experiment, so that the time after the plasma ends
    # is left off both plots. The steady state times and average only use the data up to tExpEnd, so they
    # are unchanged.
    compare_simulation_and_experiment(bestSimName, shotnum, metric=metric,
                                      makeplot=True, saveplot=True,
                                      expTMin=expTMin, expTMax=min(expTMax, bestData['tExpEnd']),
                                      detectorsToDrop=detectorsToDrop,
                                      simulation_directory=simulation_directory)

    #### 3. Radial profile and synthetic diagnostic at the best match in the steady state region

    tSimBest, tExpBest = best_steady_state_times(bestData, metricName)

    if tSimBest is None:
        sys.exit(f'{bestSimName} has no finite comparison in its steady state region.')

    print(f'Best match in the steady state region: simulation {tSimBest*1e3:.2f} ms, '
          f'experiment {tExpBest*1e3:.2f} ms')

    # Imported here as it sets a larger font size for the whole session
    import reduced_model_radial_profiles as rmrp

    rmrp.plot_radial_and_synthetic(bestSimName, shotnum, [tSimBest], [tExpBest],
                                   saveplot=True, detectorsToDrop=detectorsToDrop,
                                   simulation_directory=simulation_directory)

    #### 4. The same scan in shine-through fraction (ADAS stopping, three energy components, corrected signals,
    #### Z_eff = 1), against the mean of the 27 plasma shots of 2026-07-09 at 6.45 ms

    import reduced_model_shinethru_fraction as rsf

    # That script sets a larger font size for the whole session
    plt.rcParams.update({'font.size': 18})

    shotList = (list(range(260709060, 260709069)) + list(range(260709070, 260709079))
                + list(range(260709080, 260709089)))
    measuredMean = rsf.average_measured_at_time(shotList, 6.45e-3, detectorsToDrop=detectorsToDrop,
                                                checkDetectors=(16, 17, 18, 19, 20))

    fractionDict = fraction_scan_comparisons(measuredMean, metric=metric, simulation_directory=simulation_directory)

    # Labelled as the mean of the 27 shots, in shine-through fraction
    plot_steady_state_scan('mean27_f', metric=metric,
                           simulation_directory=simulation_directory, detectorsToDrop=detectorsToDrop,
                           saveplot=True, comparisonDict=fractionDict)

    bestFractionSim = best_steady_state_simulation(fractionDict, metricName)
    tSimBestFraction, _ = best_steady_state_times(fractionDict[bestFractionSim], metricName)
    print(f'Best steady state match in shine-through fraction: {bestFractionSim} at {tSimBestFraction*1e3:.2f} ms '
          f'({metricName} = {fractionDict[bestFractionSim]["steadyMean"]:.3g})')
