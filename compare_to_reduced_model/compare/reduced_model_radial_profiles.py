"""
This script plots the midplane radial density profile of a reduced mirror model simulation, and its synthetic
SEE signal against the measured one, at chosen simulated and experimental times.

It is the reduced model counterpart of compare_to_simulation/cql3d_radial_profiles.py.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, model_output as mo, plotting
import cql3d_vs_data as cvd
from helpers.density_see_figure import DensitySeeFigure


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
        Default is None, which discards see_data.defaultDetectorsToDrop (the railed detector, index 15).
    saveplot : bool
        Save the plot in paths.plotDir as
        f'{shotnum}_{scanName}_{simulationName}_radial_and_synthetic{drop_suffix(detectorsToDrop)}.png',
        where scanName is the name of the scan directory.
        Default is False.
    axes : tuple of matplotlib.axes.Axes
        (radial profile axis, synthetic diagnostic axis) to draw into instead of making a new figure, e.g. to
        place this plot in a column of a larger figure.
        Default is None, which makes a new figure.
    simulation_directory : str
        Scan directory the simulation is in.
        Default is None, which is model_output.simulationScanDir.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax1 : matplotlib.axes.Axes
        The radial profile axis.
    ax2 : matplotlib.axes.Axes
        The synthetic diagnostic axis.
    """

    figure = DensitySeeFigure(shotnum, detectorsToDrop, axes, figsize=(12, 10), tight_layout=True)

    for i, t in enumerate(np.atleast_1d(timesToPlotSim)):
        figure.add_simulation(simulationName, simulation_directory, t, color=f'C{i}', label=lambda tSim: f'Simulation {tSim*1e3:.2f}ms')
    for t in np.atleast_1d(timesToPlotExp):
        figure.add_measurement(t)
    figure.finish()

    # Label the bottom panel with the neutral densities of the simulation
    mainVesselDens, gasBoxDens = mo.parse_simulation_name(simulationName)
    if mainVesselDens is not None:
        figure.density_text(mainVesselDens, gasBoxDens)

    figure.axSee.legend(loc='lower left')

    if saveplot:
        saveName = (f'{shotnum}_{mo.scan_name(simulation_directory)}_{simulationName}_radial_and_synthetic'
                    f'{cvd.drop_suffix(figure.detectorsToDrop)}.png')
        plotting.save_figure(figure.fig, saveName, dpi=600)

    if showPlot:
        plt.show()

    return figure.fig, figure.axDens, figure.axSee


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
        Default is None, which is model_output.simulationScanDir.
    simNameList : list of str
        Names of the simulations to plot.
        Default is None, which plots every finished simulation in simulation_directory.
    showPlot : bool
        Show the figure before returning. Set to False to add to the figure afterwards.
        Default is True.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are left out of the plot.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards see_data.defaultDetectorsToDrop (the railed detector, index 15).
    saveplot : bool
        Save the plot in paths.plotDir as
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

    if simNameList is None:
        simNameList = mo.find_simulation_names(simulation_directory)

    if len(simNameList) == 0:
        raise FileNotFoundError(f'No finished simulations in {mo.scan_directory(simulation_directory)}')

    #### Input parameters of the simulations

    paramDicts = {simName: mo.simulation_parameters(simName, simulation_directory) for simName in simNameList}

    varied = mo.varied_parameters(list(paramDicts.values())) if len(simNameList) > 1 else []

    # Order the simulations by the values of the parameters that are scanned
    if len(varied) > 0:
        simNameList = sorted(simNameList, key=lambda simName: tuple(paramDicts[simName][key] for key in varied))

    #### Figure

    figure = DensitySeeFigure(shotnum, detectorsToDrop, axes)

    # Default color cycle, or a sequential colormap if there are more simulations than it has colors
    if len(simNameList) <= 10:
        colors = [f'C{i}' for i in range(len(simNameList))]
    else:
        colors = plt.cm.viridis(np.linspace(0, 1, len(simNameList)))

    for i, simName in enumerate(simNameList):

        # Label by the values of the scanned parameters, or by the name if nothing is scanned
        if len(varied) == 1:
            label = mo.parameter_value_label(varied[0], paramDicts[simName][varied[0]])
        elif len(varied) > 1:
            label = ', '.join(f'{mo.parameterLabels.get(key, key)} {mo.parameter_value_label(key, paramDicts[simName][key])}'
                              for key in varied)
        else:
            label = simName

        figure.add_simulation(simName, simulation_directory, timeToPlotSim, color=colors[i], label=label)

    figure.add_measurement(timeToPlotExp)
    figure.finish()

    # Label the bottom panel with the neutral densities, if they are the same in every simulation
    firstParams = paramDicts[simNameList[0]]
    if all(key in firstParams and key not in varied for key in mo.densityParameters):
        figure.density_text(firstParams['nH_at_wall'], firstParams['nH_at_wall_GB'])

    figure.time_legend('\n' + mo.parameterLabels.get(varied[0], varied[0]) if len(varied) == 1 else '',
                       loc='upper left', bbox_to_anchor=(1.01, 1.0))

    if saveplot:
        figure.save(mo.scan_name(simulation_directory), timeToPlotSim, timeToPlotExp)

    if showPlot:
        plt.show()

    return figure.fig, figure.axDens, figure.axSee


if __name__ == "__main__":

    plt.rcParams.update({'font.size': 28})

    # 2D scan directory and a simulation in it
    simulation_directory = paths.scan_dir('coarse_dens_scan')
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
    radialScanDirectory = paths.scan_dir('radial_transport_scan_drr_none')
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    plot_radial_and_synthetic_scan(shotnum, timeToPlotSim, timeToPlotExp,
                                   simulation_directory=radialScanDirectory,
                                   saveplot=True, detectorsToDrop=detectorsToDrop)
