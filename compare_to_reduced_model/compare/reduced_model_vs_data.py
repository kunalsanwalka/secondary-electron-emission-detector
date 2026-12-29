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
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, beam_stopping as bs, model_output as mo, plotting, shinethru_model as stm
import comparison_metrics as cm
import cql3d_vs_data as cvd
from experiment import see_data
from compare import reduced_model_radial_profiles as rmrp

# The CQL3D comparison scripts, whose experimental data handling and metrics are reused here

# Where the plots are saved


def comparison_title(simulationName, shotnum):
    """
    Title of a plot comparing a simulation to a shot.

    The simulation is labelled by its neutral densities, falling back on its name if they cannot be parsed
    out of it.
    """

    mainVesselDens, gasBoxDens = mo.parse_simulation_name(simulationName)

    if mainVesselDens is not None:
        return (f'{shotnum} vs. \n Main Vessel {cvd.density_label(mainVesselDens)}, '
                f'Gas Box {cvd.density_label(gasBoxDens)}')

    return f'{shotnum} vs. {simulationName}'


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
        detectorsToDrop = see_data.defaultDetectorsToDrop

    #### Experimental data, with the bad detectors discarded

    if detDictList is None:
        detDictList = see_data.load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop)

    # [detector x expTime]
    expTimeArr, expDataArr, expDataSigmaArr, dataPresent = see_data.experimental_arrays(detDictList, expTMin, expTMax)

    #### Synthetic diagnostic

    # [simTime x detector]
    syntheticSignal, simTimeArr = mo.synthetic_see_signal(simulationName, detDictList,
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
        detectorsToDrop = see_data.defaultDetectorsToDrop

    comparisonArr = data['comparisonArr']
    simTimeArr = data['simTimeArr']
    expTimeArr = data['expTimeArr']

    saveStem = (f'{shotnum}_vs_{mo.scan_name(simulation_directory)}_{simulationName}_{metricName}'
                f'{cvd.drop_suffix(detectorsToDrop)}')

    figs = []

    #### Plain comparison

    fig, ax = cvd.plot_comparison_contour(comparisonArr, simTimeArr, expTimeArr, simulationName, shotnum)
    ax.set_title(comparison_title(simulationName, shotnum))
    figs.append(fig)

    if saveplot:
        plotting.save_figure(fig, saveStem + '.png', dpi=300, bbox_inches='tight')

    if annotateRegions:

        #### Innermost chord vs. time, with the start of the flat-top marked

        figTrace = cvd.plot_innermost_chord_traces(expTimeArr, data['expInner'], data['tExpSteady'],
                                                   simTimeArr, data['simInner'], data['tSimSteady'],
                                                   data['innerImpactParam'], simulationName, shotnum)
        figTrace.axes[0].set_title(comparison_title(simulationName, shotnum))
        figs.append(figTrace)

        if saveplot:
            plotting.save_figure(figTrace, f'{shotnum}_vs_{mo.scan_name(simulation_directory)}_{simulationName}'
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
            plotting.save_figure(figRegions, saveStem + '_regions.png', dpi=300, bbox_inches='tight')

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
        detectorsToDrop = see_data.defaultDetectorsToDrop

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
        detectorsToDrop = see_data.defaultDetectorsToDrop

    if simNameList is None:
        simNameList = mo.find_simulation_names(simulation_directory)

    detDictList = see_data.load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop)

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

        if mo.parse_simulation_name(simulationName)[0] is None:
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
        detectorsToDrop = see_data.defaultDetectorsToDrop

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

        mainVesselDens, gasBoxDens = mo.parse_simulation_name(simulationName)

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
                 f'{shotnum} vs. {mo.scan_name(simulation_directory)} using {metricName}',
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
            saveName = (f'{shotnum}_{mo.scan_name(simulation_directory)}_scan_panel_{metricName}'
                        f'{cvd.drop_suffix(detectorsToDrop)}.png')
            # The titles sit outside the area tight_layout() arranges, so the saved image is
            # cropped to include them
            plotting.save_figure(fig, saveName, dpi=300, bbox_inches='tight')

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
        detectorsToDrop = see_data.defaultDetectorsToDrop

    metricName = cm.metric_name(metric)

    if comparisonDict is None:
        comparisonDict = scan_comparisons(shotnum, metric=metric, simulation_directory=simulation_directory,
                                          simNameList=simNameList, expTMin=expTMin, expTMax=expTMax,
                                          detectorsToDrop=detectorsToDrop, steadyStateTol=steadyStateTol)

    #### Steady state average of every simulation

    # Keyed by (mainVesselDens, gasBoxDens)
    steadyMeanDict = {}

    for simulationName, data in comparisonDict.items():

        mainVesselDens, gasBoxDens = mo.parse_simulation_name(simulationName)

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
    bestMainVesselDens, bestGasBoxDens = mo.parse_simulation_name(best_steady_state_simulation(comparisonDict,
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
    ax.set_title(f'{shotnum} Steady State vs. {mo.scan_name(simulation_directory)}\n'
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

        saveName = (f'{shotnum}_{mo.scan_name(simulation_directory)}_scan_steady_state_{metricName}'
                    f'{cvd.drop_suffix(detectorsToDrop)}.png')
        plotting.save_figure(fig, saveName, dpi=300, bbox_inches='tight')

    if showPlot:
        plt.show()
    else:
        plt.close(fig)

    return mainVesselDensArr, gasBoxDensArr, steadyMeanArr


def fraction_comparison_data(simulationName, measuredData, metric=cm.normalized_mean_abs_error,
                             simulation_directory=None, zeff=None, stopping='plasma', seeYield=None,
                             steadyStateTol=0.05):
    """
    Compare a measured shine-through fraction at one time with the fraction predicted from a simulation at every
    simulation time, with the forward model of helpers/shinethru_model.py (ADAS beam stopping, the full,
    1/2 and 1/3 energy components, the offset and background corrections of the measurement).

    The comparison is made on the attenuation A = -ln f, which is linear in the density like int n dl, so the
    metrics of comparison_metrics.py mean the same as in comparison_data(). The steady state of the simulation is
    found on the int n dl of its innermost chord, as in comparison_data(). The measurement is at a single time (the
    multi-shot mean of see_data.average_measured_at_time() is), so its steady state window
    is that time.

    Parameters
    ----------
    simulationName : str
        Simulation to compare.
    measuredData : dict
        Measured fraction at one time, from measured_at_time() or average_measured_at_time() in
        experiment/see_data.py.
    metric : function
        Comparison metric from comparison_metrics.py. Default is cm.normalized_mean_abs_error. A metric with a
        density floor needs it below the attenuation (~0.3-1.5), e.g. partial(cm.log_ratio_rms, densFloor=1e-6).
    simulation_directory : str
        Scan directory. Default is None, which is simulationScanDir.
    zeff : see shinethru_model.zeff_function(). Default is None, the Z_eff of the simulation (as
        carbon), so the impurities the simulation has are in the forward model too.
    stopping : str
        'plasma', 'analytic' or 'table' (beam_stopping.attenuation_coefficient()).
        Default is 'plasma'.
    seeYield : str
        SEE yield model for the weights of the energy components. Default is None, which is
        beam_stopping.defaultSeeYield.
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

    md = measuredData
    gasType = md['gasType'] if md['gasType'] in bs.lookupTableFiles else 'Hydrogen'
    beamMass = bs.beamMasses.get(md['gasType'], 1.0)
    beamVoltage = md['beamVoltage']

    if seeYield is None:
        seeYield = bs.defaultSeeYield

    components = None if stopping == 'table' else bs.beam_component_weights(beamVoltage, gasType, seeYield=seeYield)
    tableCrossSection = bs.lookup_table_cross_section(beamVoltage, gasType) if stopping == 'table' else None

    sim = stm.load_plasma_profiles(simulationName, simulation_directory)

    geometry = mo.load_detector_dictionary()
    detWithData = [geometry[i] for i in md['detectors']]

    predicted = np.zeros((len(sim['t']), len(detWithData)))
    lineDensity = np.zeros((len(sim['t']), len(detWithData)))
    for k in range(len(sim['t'])):
        predicted[k], lineDensity[k] = stm.predicted_fraction(sim, k, detWithData, beamVoltage, beamMass, zeff=zeff,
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
        simNameList = mo.find_simulation_names(simulation_directory)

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
        detectorsToDrop = see_data.defaultDetectorsToDrop

    # Every finished simulation in the scan
    simNameList = mo.find_simulation_names(simulation_directory)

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

    plt.rcParams.update({'font.size': 18})

    # 2D scan directory
    simulation_directory = paths.scan_dir('coarse_dens_scan')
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

    with plt.rc_context({'font.size': 28}):
        rmrp.plot_radial_and_synthetic(bestSimName, shotnum, [tSimBest], [tExpBest],
                                       saveplot=True, detectorsToDrop=detectorsToDrop,
                                       simulation_directory=simulation_directory)

    #### 4. The same scan in shine-through fraction (ADAS stopping, three energy components, corrected signals,
    #### Z_eff = 1), against the mean of the 27 plasma shots of 2026-07-09 at 6.45 ms


    measuredMean = see_data.mean_27_shots()

    fractionDict = fraction_scan_comparisons(measuredMean, metric=metric, simulation_directory=simulation_directory)

    # Labelled as the mean of the 27 shots, in shine-through fraction
    plot_steady_state_scan('mean27_f', metric=metric,
                           simulation_directory=simulation_directory, detectorsToDrop=detectorsToDrop,
                           saveplot=True, comparisonDict=fractionDict)

    bestFractionSim = best_steady_state_simulation(fractionDict, metricName)
    tSimBestFraction, _ = best_steady_state_times(fractionDict[bestFractionSim], metricName)
    print(f'Best steady state match in shine-through fraction: {bestFractionSim} at {tSimBestFraction*1e3:.2f} ms '
          f'({metricName} = {fractionDict[bestFractionSim]["steadyMean"]:.3g})')
