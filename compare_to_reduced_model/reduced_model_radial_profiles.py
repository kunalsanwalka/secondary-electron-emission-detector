"""
This script plots the midplane radial density profile of a reduced mirror model simulation, and its synthetic
SEE signal against the measured one, at chosen simulated and experimental times.

It is the reduced model counterpart of compare_to_simulation/cql3d_radial_profiles.py.
"""

import numpy as np
import matplotlib.pyplot as plt

import reduced_model_vs_data as rmd
from reduced_model_vs_data import cvd

plt.rcParams.update({'font.size': 28})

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

        # Find the index of the closest time in the experimental data
        timeIdx = np.argmin(np.abs(expTimeArr - timesToPlotExp[i]))

        ax2.plot(impactParams, expDataArr[:, timeIdx],
                 color='k',
                 linewidth=3,
                 linestyle='dashed')

        ax2.errorbar(impactParams, expDataArr[:, timeIdx],
                     yerr=expDataSigmaArr[:, timeIdx],
                     color='k',
                     fmt='o',
                     ms=10,
                     elinewidth=7)

        ax2.errorbar(impactParams, expDataArr[:, timeIdx],
                     yerr=3*expDataSigmaArr[:, timeIdx],
                     label=f'SEE Array {expTimeArr[timeIdx]*1e3:.2f}ms',
                     color='k',
                     fmt='o',
                     ms=10,
                     elinewidth=3)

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

if __name__ == "__main__":

    # 2D scan directory and a simulation in it
    simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/coarse_dens_scan/'
    simName = 'mainVessel_5e18_gasBox_2e16'
    shotnum = 261012050
    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timesToPlotSim = np.array([0.2, 0.3, 0.4, 0.5, 0.6]) * 1e-3
    timesToPlotExp = np.array([6.45, 6.45, 6.45, 6.45, 6.45]) * 1e-3

    plot_radial_and_synthetic(simName, shotnum, timesToPlotSim, timesToPlotExp,
                              saveplot=True, detectorsToDrop=detectorsToDrop,
                              simulation_directory=simulation_directory)
