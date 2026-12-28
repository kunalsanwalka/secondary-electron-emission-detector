"""
This script plots the midplane radial density profile of a reduced mirror model simulation, and its synthetic
SEE signal against the measured one, at chosen simulated and experimental times.

It is the reduced model counterpart of compare_to_simulation/cql3d_radial_profiles.py.
"""

import os
import re

import h5py
import numpy as np
import matplotlib.pyplot as plt

import reduced_model_vs_data as rmd
from reduced_model_vs_data import cvd

plt.rcParams.update({'font.size': 28})

# Plot labels of the input parameters, used to label the simulations of a scan (others are labelled by their name)
parameterLabels = {'nH_at_wall': 'Main Vessel ' + r'$n_n$',
                   'nH_at_wall_GB': 'Gas Box ' + r'$n_n$',
                   'Drr_ie_coeff': r'$D_{ie}$ multiplier'}

# Input parameters that are neutral densities [m^-3]
densityParameters = ('nH_at_wall', 'nH_at_wall_GB')

def plot_experiment(ax, impactParams, expTimeArr, expDataArr, expDataSigmaArr, timeToPlotExp):
    """
    Draw the measured SEE signal at the experimental time closest to timeToPlotExp, in black, with 1 sigma (thick)
    and 3 sigma (thin) error bars.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Synthetic diagnostic axis.
    impactParams : np.array
        Impact parameters of the detectors. [m]
    expTimeArr : np.array
        Experimental times. [s]
    expDataArr, expDataSigmaArr : np.array
        Measured line-integrated density and its uncertainty [detector x expTime]. [m^-2]
    timeToPlotExp : float
        Experimental time to plot. [s]
    """

    # Find the index of the closest time in the experimental data
    timeIdx = np.argmin(np.abs(expTimeArr - timeToPlotExp))

    ax.plot(impactParams, expDataArr[:, timeIdx],
            color='k',
            linewidth=3,
            linestyle='dashed')

    ax.errorbar(impactParams, expDataArr[:, timeIdx],
                yerr=expDataSigmaArr[:, timeIdx],
                color='k',
                fmt='o',
                ms=10,
                elinewidth=7)

    ax.errorbar(impactParams, expDataArr[:, timeIdx],
                yerr=3*expDataSigmaArr[:, timeIdx],
                label=f'SEE Array {expTimeArr[timeIdx]*1e3:.2f}ms',
                color='k',
                fmt='o',
                ms=10,
                elinewidth=3)

def simulation_parameters(simulationName, simulation_directory=None):
    """
    Input parameters of a simulation, as stored in the attributes of its output file (e.g. 'Drr_ie_coeff',
    'nH_at_wall').

    The output file also stores run diagnostics as attributes (e.g. 'n_nbi_updates'). These are left out by
    keeping only the names assigned in the simulation's inputs.py, if it is there.
    """

    with h5py.File(rmd.simulation_output_path(simulationName, simulation_directory), 'r') as f:
        params = {key: f.attrs[key] for key in f.attrs}

    inputsPath = os.path.join(rmd.scan_directory(simulation_directory), simulationName, 'inputs.py')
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

def plot_radial_and_synthetic(simulationName, shotnum, timesToPlotSim, timesToPlotExp, showPlot=True,
                              detectorsToDrop=None, saveplot=False, axes=None, simulation_directory=None):
    """
    Plot the midplane radial density profile and the synthetic diagnostic for the given times.

    Simulated curve i is drawn in the same color in both panels. The measured signals are drawn in black.

    Parameters
    ----------
    simulationName : str
        The name of the simulation.
    shotnum : int
        The shot number the experimental data is taken from.
    timesToPlotSim : np.array
        The simulation times at which to plot the radial profiles. [s]
        The closest available simulated timestep is used.
    timesToPlotExp : np.array
        The experimental times at which to plot the measured signals. [s]
        The closest available experimental timestep is used.
    showPlot : bool
        Show the figure before returning. Set to False to add to the figure afterwards.
        Default is True.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are left out of the plot.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards rmd.defaultDetectorsToDrop (the railed detector, index 15).
    saveplot : bool
        Save the plot in rmd.plotDir as
        f'{shotnum}_{scanName}_{simulationName}_radial_and_synthetic{drop_suffix(detectorsToDrop)}.png',
        where scanName is the name of the scan directory.
        Default is False.
    axes : tuple of matplotlib.axes.Axes
        (radial profile axis, synthetic diagnostic axis) to draw into instead of making a new figure, e.g. to
        place this plot in a column of a larger figure.
        Default is None, which makes a new figure.
    simulation_directory : str
        Scan directory the simulation is in.
        Default is None, which is rmd.simulationScanDir.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax1 : matplotlib.axes.Axes
        The radial profile axis.
    ax2 : matplotlib.axes.Axes
        The synthetic diagnostic axis.
    """

    if detectorsToDrop is None:
        detectorsToDrop = rmd.defaultDetectorsToDrop

    timesToPlotSim = np.atleast_1d(timesToPlotSim)
    timesToPlotExp = np.atleast_1d(timesToPlotExp)

    #### Simulation

    sim = rmd.load_simulation(simulationName, simulation_directory)
    simTimeArr = sim['t']

    # Midplane radial profile, from the same interpolation the synthetic diagnostic integrates through
    radialGrid = np.linspace(0, 1.05 * sim['a_edge'], 500)
    interpFunc = rmd.density_interpolator(sim)
    # [radius x time]
    radialDens = interpFunc(radialGrid, np.zeros_like(radialGrid))

    # Load the experimental data, with the bad detectors discarded
    detDictList = rmd.load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop)

    # Synthetic SEE signal [simTime x detector]
    syntheticSignal, _ = rmd.synthetic_see_signal(simulationName, detDictList,
                                                  simulation_directory=simulation_directory)

    #### Experiment

    # [detector x expTime]
    expTimeArr, expDataArr, expDataSigmaArr, dataPresent = rmd.experimental_arrays(detDictList)

    # Impact parameters [m] of the detectors with data
    impactParams = np.array([detDict['impact_param_vertical'] for detDict in detDictList])[dataPresent] / 1e3

    # [detector x simTime], only the detectors with data
    simDataArr = syntheticSignal.T[dataPresent]

    # Sort based on the impact parameter
    sortIdx = np.argsort(impactParams)
    impactParams = impactParams[sortIdx]
    simDataArr = simDataArr[sortIdx]
    expDataArr = expDataArr[sortIdx]
    expDataSigmaArr = expDataSigmaArr[sortIdx]

    # Keep the two panels on the same x axis without clipping either
    xLim = 1.1 * max(np.max(np.abs(impactParams)), sim['a_edge'])

    if axes is None:

        # Create a figure for the radial profiles
        fig = plt.figure(figsize=(12, 10), tight_layout=True)

        # Synthetic diagnostic on top
        ax2 = fig.add_subplot(2, 1, 1)
        # Radial profile at the midplane on the bottom
        ax1 = fig.add_subplot(2, 1, 2)

    else:

        ax1, ax2 = axes
        fig = ax1.figure

    # Plot the simulated radial profiles and synthetic diagnostics for the specified times
    for i in range(len(timesToPlotSim)):

        # Find the index of the closest time in the simulation data
        timeIdx = np.argmin(np.abs(simTimeArr - timesToPlotSim[i]))

        if np.abs(simTimeArr[timeIdx] - timesToPlotSim[i]) > 0.1e-3:
            print(f'Requested simulation time {timesToPlotSim[i]*1e3:.2f} ms, using the closest one, '
                  f'{simTimeArr[timeIdx]*1e3:.2f} ms (the simulation runs to {simTimeArr[-1]*1e3:.2f} ms)')

        #### Radial profile at the midplane

        ax1.plot(radialGrid, radialDens[:, timeIdx],
                 color=f'C{i}',
                 linewidth=3)
        ax1.plot(-radialGrid, radialDens[:, timeIdx],
                 color=f'C{i}',
                 linewidth=3)

        #### Synthetic SEE signal
        ax2.plot(impactParams, simDataArr[:, timeIdx],
                 label=f'Simulation {simTimeArr[timeIdx]*1e3:.2f}ms',
                 color=f'C{i}',
                 linewidth=3)

    # Plot the experimental data
    for i in range(len(timesToPlotExp)):
        plot_experiment(ax2, impactParams, expTimeArr, expDataArr, expDataSigmaArr, timesToPlotExp[i])

    ax1.set_ylabel(r'n$_i$ [m$^{-3}$]')
    ax1.set_ylim(0, None)

    ax1.set_xlim(-xLim, xLim)
    ax1.set_xlabel('Radius [m]')

    ax2.set_ylabel(r'$\int n_i \cdot dl$ [m$^{-2}$]')
    ax2.set_ylim(0, None)

    ax2.set_xticks([])
    ax2.set_xlim(-xLim, xLim)

    ax2.set_title(f'Shot #{shotnum}', loc='right')

    # Label the bottom panel with the neutral densities of the simulation
    mainVesselDens, gasBoxDens = rmd.parse_simulation_name(simulationName)
    if mainVesselDens is not None:
        densText = (f'Gas Box '+r'$n_n$'+f': {cvd.density_label(gasBoxDens)}\n'
                    f'Main Vessel '+r'$n_n$'+f': {cvd.density_label(mainVesselDens)}')
        ax1.text(0.98, 0.05, densText,
                 transform=ax1.transAxes,
                 ha='right', va='bottom',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Label the simulated and experimental signals with their times
    ax2.legend(loc='lower left')

    if saveplot:
        savePath = (rmd.plotDir + f'/{shotnum}_{rmd.scan_name(simulation_directory)}_{simulationName}_radial_and_synthetic'
                    f'{cvd.drop_suffix(detectorsToDrop)}.png')
        fig.savefig(savePath, dpi=600)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, ax1, ax2

def plot_radial_and_synthetic_scan(shotnum, timeToPlotSim, timeToPlotExp, simulation_directory=None, simNameList=None,
                                   showPlot=True, detectorsToDrop=None, saveplot=False, axes=None):
    """
    Plot the midplane radial density profile and the synthetic diagnostic of every simulation in a scan
    directory at one simulated time, against the measured signal at one experimental time.

    This is plot_radial_and_synthetic() with one curve per simulation instead of one per time. It is meant
    for 1D scans (e.g. radial_transport_scan, which varies Drr_ie_coeff): the input parameters that differ
    between the simulations are read from their output files and used to order and label the curves. The
    parameters common to every simulation are not shown, except the neutral densities, which are written in
    the bottom panel.

    Parameters
    ----------
    shotnum : int
        The shot number the experimental data is taken from.
    timeToPlotSim : float
        The simulation time at which to plot the radial profiles. [s]
        The closest available timestep of each simulation is used.
    timeToPlotExp : float
        The experimental time at which to plot the measured signal. [s]
        The closest available experimental timestep is used.
    simulation_directory : str
        Scan directory the simulations are in.
        Default is None, which is rmd.simulationScanDir.
    simNameList : list of str
        Names of the simulations to plot.
        Default is None, which plots every finished simulation in simulation_directory.
    showPlot : bool
        Show the figure before returning. Set to False to add to the figure afterwards.
        Default is True.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are left out of the plot.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards rmd.defaultDetectorsToDrop (the railed detector, index 15).
    saveplot : bool
        Save the plot in rmd.plotDir as
        f'{shotnum}_{scanName}_radial_and_synthetic_sim{t_sim}ms_exp{t_exp}ms{drop_suffix(detectorsToDrop)}.png',
        where scanName is the name of the scan directory.
        Default is False.
    axes : tuple of matplotlib.axes.Axes
        (radial profile axis, synthetic diagnostic axis) to draw into instead of making a new figure.
        Default is None, which makes a new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax1 : matplotlib.axes.Axes
        The radial profile axis.
    ax2 : matplotlib.axes.Axes
        The synthetic diagnostic axis.
    """

    if detectorsToDrop is None:
        detectorsToDrop = rmd.defaultDetectorsToDrop

    if simNameList is None:
        simNameList = rmd.find_simulation_names(simulation_directory)

    if len(simNameList) == 0:
        raise FileNotFoundError(f'No finished simulations in {rmd.scan_directory(simulation_directory)}')

    #### Input parameters of the simulations

    paramDicts = {simName: simulation_parameters(simName, simulation_directory) for simName in simNameList}

    varied = varied_parameters(list(paramDicts.values())) if len(simNameList) > 1 else []

    # Order the simulations by the values of the parameters that are scanned
    if len(varied) > 0:
        simNameList = sorted(simNameList, key=lambda simName: tuple(paramDicts[simName][key] for key in varied))

    #### Experiment

    # Load the experimental data, with the bad detectors discarded
    detDictList = rmd.load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop)

    # [detector x expTime]
    expTimeArr, expDataArr, expDataSigmaArr, dataPresent = rmd.experimental_arrays(detDictList)

    # Impact parameters [m] of the detectors with data
    impactParams = np.array([detDict['impact_param_vertical'] for detDict in detDictList])[dataPresent] / 1e3

    # Sort based on the impact parameter
    sortIdx = np.argsort(impactParams)
    impactParams = impactParams[sortIdx]
    expDataArr = expDataArr[sortIdx]
    expDataSigmaArr = expDataSigmaArr[sortIdx]

    if axes is None:

        # Wide enough for the legend to the right of the panels
        fig = plt.figure(figsize=(17, 10), layout='constrained')

        # Synthetic diagnostic on top
        ax2 = fig.add_subplot(2, 1, 1)
        # Radial profile at the midplane on the bottom
        ax1 = fig.add_subplot(2, 1, 2)

    else:

        ax1, ax2 = axes
        fig = ax1.figure

    # Default color cycle, or a sequential colormap if there are more simulations than it has colors
    if len(simNameList) <= 10:
        colors = [f'C{i}' for i in range(len(simNameList))]
    else:
        colors = plt.cm.viridis(np.linspace(0, 1, len(simNameList)))

    xLim = 1.1 * np.max(np.abs(impactParams))
    usedSimTimes = []

    #### Simulations

    for i, simName in enumerate(simNameList):

        sim = rmd.load_simulation(simName, simulation_directory)
        simTimeArr = sim['t']

        # Find the index of the closest time in the simulation data
        timeIdx = np.argmin(np.abs(simTimeArr - timeToPlotSim))
        usedSimTimes.append(simTimeArr[timeIdx])

        if np.abs(simTimeArr[timeIdx] - timeToPlotSim) > 0.1e-3:
            print(f'{simName}: requested simulation time {timeToPlotSim*1e3:.2f} ms, using the closest one, '
                  f'{simTimeArr[timeIdx]*1e3:.2f} ms (the simulation runs to {simTimeArr[-1]*1e3:.2f} ms)')

        # Midplane radial profile, from the same interpolation the synthetic diagnostic integrates through
        radialGrid = np.linspace(0, 1.05 * sim['a_edge'], 500)
        interpFunc = rmd.density_interpolator(sim)
        radialDens = interpFunc(radialGrid, np.zeros_like(radialGrid))[:, timeIdx]

        # Synthetic SEE signal [simTime x detector], only the detectors with data, sorted by impact parameter
        syntheticSignal, _ = rmd.synthetic_see_signal(simName, detDictList, simulation_directory=simulation_directory)
        simData = syntheticSignal[timeIdx, dataPresent][sortIdx]

        # Label by the values of the scanned parameters, or by the name if nothing is scanned
        if len(varied) == 1:
            label = parameter_value_label(varied[0], paramDicts[simName][varied[0]])
        elif len(varied) > 1:
            label = ', '.join(f'{parameterLabels.get(key, key)} {parameter_value_label(key, paramDicts[simName][key])}'
                              for key in varied)
        else:
            label = simName

        #### Radial profile at the midplane
        ax1.plot(radialGrid, radialDens,
                 color=colors[i],
                 linewidth=3)
        ax1.plot(-radialGrid, radialDens,
                 color=colors[i],
                 linewidth=3)

        #### Synthetic SEE signal
        ax2.plot(impactParams, simData,
                 label=label,
                 color=colors[i],
                 linewidth=3)

        xLim = max(xLim, 1.1 * sim['a_edge'])

    # Plot the experimental data
    plot_experiment(ax2, impactParams, expTimeArr, expDataArr, expDataSigmaArr, timeToPlotExp)

    ax1.set_ylabel(r'n$_i$ [m$^{-3}$]')
    ax1.set_ylim(0, None)

    ax1.set_xlim(-xLim, xLim)
    ax1.set_xlabel('Radius [m]')

    ax2.set_ylabel(r'$\int n_i \cdot dl$ [m$^{-2}$]')
    ax2.set_ylim(0, None)

    ax2.set_xticks([])
    ax2.set_xlim(-xLim, xLim)

    ax2.set_title(f'Shot #{shotnum}', loc='right')

    # Label the bottom panel with the neutral densities, if they are the same in every simulation
    firstParams = paramDicts[simNameList[0]]
    if all(key in firstParams and key not in varied for key in densityParameters):
        densText = (f'Gas Box '+r'$n_n$'+f': {cvd.density_label(firstParams["nH_at_wall_GB"])}\n'
                    f'Main Vessel '+r'$n_n$'+f': {cvd.density_label(firstParams["nH_at_wall"])}')
        ax1.text(0.98, 0.05, densText,
                 transform=ax1.transAxes,
                 ha='right', va='bottom',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Legend title: the simulated time (the range, if the closest timesteps differ) and the scanned parameter
    tMinStr, tMaxStr = f'{min(usedSimTimes)*1e3:.2f}', f'{max(usedSimTimes)*1e3:.2f}'
    if tMinStr == tMaxStr:
        legendTitle = f'Simulation {tMinStr}ms'
    else:
        legendTitle = f'Simulation {tMinStr}-{tMaxStr}ms'
    if len(varied) == 1:
        legendTitle += '\n' + parameterLabels.get(varied[0], varied[0])

    ax2.legend(title=legendTitle, loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize='small',
               title_fontsize='small')

    if saveplot:
        savePath = (rmd.plotDir + f'/{shotnum}_{rmd.scan_name(simulation_directory)}_radial_and_synthetic'
                    f'_sim{timeToPlotSim*1e3:.2f}ms_exp{timeToPlotExp*1e3:.2f}ms{cvd.drop_suffix(detectorsToDrop)}.png')
        fig.savefig(savePath, dpi=600)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, ax1, ax2

if __name__ == "__main__":

    # 2D scan directory and a simulation in it
    simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/coarse_dens_scan/'
    simName = 'mainVessel_1e18_gasBox_1e21'
    shotnum = 261012050
    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timesToPlotSim = np.array([0.2, 0.3, 0.4, 0.5, 2.8]) * 1e-3
    timesToPlotExp = np.array([6.45, 6.45, 6.45, 6.45, 6.45]) * 1e-3

    plot_radial_and_synthetic(simName, shotnum, timesToPlotSim, timesToPlotExp,
                              saveplot=True, detectorsToDrop=detectorsToDrop,
                              simulation_directory=simulation_directory)

    # Every simulation of a 1D scan (here Drr_ie_coeff) at one simulated and one experimental time
    radialScanDirectory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/radial_transport_scan_drr_none/'
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    plot_radial_and_synthetic_scan(shotnum, timeToPlotSim, timeToPlotExp,
                                   simulation_directory=radialScanDirectory,
                                   saveplot=True, detectorsToDrop=detectorsToDrop)
