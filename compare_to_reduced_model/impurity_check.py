"""
This script compares the reduced mirror model simulations of the impurity check (reduced_mirror_model/impurity_check)
to the SEE array. They differ only in the impurity species that Zeff > 1 is attributed to (Z_IMP, A_IMP):
    reference     Z_IMP = 74, A_IMP = 184 (tungsten), i.e. radial_transport_scan_drr_none/Drr_ie_coeff_100
    carbon_6plus  Z_IMP = 6,  A_IMP = 12  (fully stripped carbon 12)
    carbon_4plus  Z_IMP = 4,  A_IMP = 12  (C4+)

It makes the same plot as drr_scan.py (midplane radial density profile on the bottom, synthetic SEE signal against
the measured one on top), with one color per simulation, labelled by its Z_IMP and A_IMP.
"""

import numpy as np
import matplotlib.pyplot as plt

import reduced_model_vs_data as rmd
from reduced_model_vs_data import cvd
import reduced_model_radial_profiles as rmrp     # also sets the font size

# Scan directory and the simulations to plot, in this order
simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/impurity_check/'
simNameList = ['reference', 'carbon_6plus', 'carbon_4plus']

# Legend label of each simulation, before its Z_IMP and A_IMP
simLabels = {'reference': 'Reference (W)',
             'carbon_6plus': r'C$^{6+}$',
             'carbon_4plus': r'C$^{4+}$'}

def plot_impurity_check(shotnum, timeToPlotSim, timeToPlotExp, simulation_directory=simulation_directory,
                        simNameList=simNameList, showPlot=True, detectorsToDrop=None, saveplot=False):
    """
    Plot the midplane radial density profile and the synthetic diagnostic of the impurity check simulations at
    one simulated time, against the measured signal at one experimental time.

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
        Default is the impurity_check directory.
    simNameList : list of str
        Names of the simulations to plot. Those that have not finished are skipped.
        Default is reference, carbon_6plus, carbon_4plus.
    showPlot : bool
        Show the figure before returning.
        Default is True.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are left out of the plot.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards rmd.defaultDetectorsToDrop (the railed detector, index 15).
    saveplot : bool
        Save the plot in rmd.plotDir as
        f'{shotnum}_impurity_check_radial_and_synthetic_sim{t_sim}ms_exp{t_exp}ms{drop_suffix(detectorsToDrop)}.png'.
        Default is False.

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

    #### Simulations that have finished, with their input parameters

    finished = set(rmd.find_simulation_names(simulation_directory))
    missing = [simName for simName in simNameList if simName not in finished]
    if len(missing) > 0:
        print(f'Skipping the simulations that have not finished: {missing}')
    simNameList = [simName for simName in simNameList if simName in finished]

    if len(simNameList) == 0:
        raise FileNotFoundError(f'No finished simulations in {simulation_directory}')

    paramDicts = {simName: rmrp.simulation_parameters(simName, simulation_directory) for simName in simNameList}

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

    #### Figure

    fig = plt.figure(figsize=(17, 10), layout='constrained')

    # Synthetic diagnostic on top
    ax2 = fig.add_subplot(2, 1, 1)
    # Radial profile at the midplane on the bottom
    ax1 = fig.add_subplot(2, 1, 2)

    xLim = 1.1 * np.max(np.abs(impactParams))
    usedSimTimes = []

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

        params = paramDicts[simName]
        label = (f"{simLabels.get(simName, simName)}: "
                 f"Z$_{{imp}}$ = {params['Z_IMP']:g}, A$_{{imp}}$ = {params['A_IMP']:g}")

        #### Radial profile at the midplane
        ax1.plot(radialGrid, radialDens,
                 color=f'C{i}',
                 linewidth=3)
        ax1.plot(-radialGrid, radialDens,
                 color=f'C{i}',
                 linewidth=3)

        #### Synthetic SEE signal
        ax2.plot(impactParams, simData,
                 label=label,
                 color=f'C{i}',
                 linewidth=3)

        xLim = max(xLim, 1.1 * sim['a_edge'])

    # Plot the experimental data
    rmrp.plot_experiment(ax2, impactParams, expTimeArr, expDataArr, expDataSigmaArr, timeToPlotExp)

    ax1.set_ylabel(r'n$_i$ [m$^{-3}$]')
    ax1.set_ylim(0, None)

    ax1.set_xlim(-xLim, xLim)
    ax1.set_xlabel('Radius [m]')

    ax2.set_ylabel(r'$\int n_i \cdot dl$ [m$^{-2}$]')
    ax2.set_ylim(0, None)

    ax2.set_xticks([])
    ax2.set_xlim(-xLim, xLim)

    ax2.set_title(f'Shot #{shotnum}', loc='right')

    # Label the bottom panel with the parameters every simulation shares: neutral densities, Zeff, Drr_ie_coeff
    firstParams = paramDicts[simNameList[0]]
    sharedText = (f'Gas Box '+r'$n_n$'+f': {cvd.density_label(firstParams["nH_at_wall_GB"])}\n'
                  f'Main Vessel '+r'$n_n$'+f': {cvd.density_label(firstParams["nH_at_wall"])}\n'
                  r'Z$_{eff}$'+f': {firstParams["Zeff"]:g}, '
                  f'{rmrp.parameterLabels["Drr_ie_coeff"]}: {firstParams["Drr_ie_coeff"]:g}')
    for key in ('nH_at_wall', 'nH_at_wall_GB', 'Zeff', 'Drr_ie_coeff'):
        if any(paramDicts[simName][key] != firstParams[key] for simName in simNameList):
            print(f'Warning: {key} is not the same in every simulation; the label shows that of {simNameList[0]}')
    ax1.text(0.98, 0.05, sharedText,
             transform=ax1.transAxes,
             ha='right', va='bottom',
             fontsize='small',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Legend title: the simulated time (the range, if the closest timesteps differ)
    tMinStr, tMaxStr = f'{min(usedSimTimes)*1e3:.2f}', f'{max(usedSimTimes)*1e3:.2f}'
    legendTitle = f'Simulation {tMinStr}ms' if tMinStr == tMaxStr else f'Simulation {tMinStr}-{tMaxStr}ms'

    ax2.legend(title=legendTitle, loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize='small',
               title_fontsize='small')

    if saveplot:
        savePath = (rmd.plotDir + f'/{shotnum}_impurity_check_radial_and_synthetic'
                    f'_sim{timeToPlotSim*1e3:.2f}ms_exp{timeToPlotExp*1e3:.2f}ms{cvd.drop_suffix(detectorsToDrop)}.png')
        fig.savefig(savePath, dpi=600)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, ax1, ax2

if __name__ == "__main__":

    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    plot_impurity_check(shotnum, timeToPlotSim, timeToPlotExp,
                        saveplot=True, detectorsToDrop=detectorsToDrop)
