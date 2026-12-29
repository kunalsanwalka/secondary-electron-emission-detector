"""
This script compares the reduced mirror model simulations of the impurity check (reduced_mirror_model/impurity_check)
to the SEE array. They differ only in the impurity species that Zeff > 1 is attributed to (Z_IMP, A_IMP):
    reference     Z_IMP = 74, A_IMP = 184 (tungsten), i.e. radial_transport_scan_drr_none/Drr_ie_coeff_100
    carbon_6plus  Z_IMP = 6,  A_IMP = 12  (fully stripped carbon 12)
    carbon_4plus  Z_IMP = 4,  A_IMP = 12  (C4+)

It makes the same plot as drr_scan.py (midplane radial density profile on the bottom, synthetic SEE signal against
the measured one on top), with one color per simulation, labelled by its Z_IMP and A_IMP.
"""

import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, model_output as mo
from helpers.density_see_figure import DensitySeeFigure

# Scan directory and the simulations to plot, in this order
simulation_directory = paths.scan_dir('impurity_check')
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
        Default is None, which discards see_data.defaultDetectorsToDrop (the railed detector, index 15).
    saveplot : bool
        Save the plot in paths.plotDir as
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

    #### Simulations that have finished, with their input parameters

    finished = set(mo.find_simulation_names(simulation_directory))
    missing = [simName for simName in simNameList if simName not in finished]
    if len(missing) > 0:
        print(f'Skipping the simulations that have not finished: {missing}')
    simNameList = [simName for simName in simNameList if simName in finished]

    if len(simNameList) == 0:
        raise FileNotFoundError(f'No finished simulations in {simulation_directory}')

    paramDicts = {simName: mo.simulation_parameters(simName, simulation_directory) for simName in simNameList}

    #### Figure

    figure = DensitySeeFigure(shotnum, detectorsToDrop)

    for i, simName in enumerate(simNameList):
        params = paramDicts[simName]
        figure.add_simulation(simName, simulation_directory, timeToPlotSim, color=f'C{i}',
                              label=f"{simLabels.get(simName, simName)}: "
                                    f"Z$_{{imp}}$ = {params['Z_IMP']:g}, A$_{{imp}}$ = {params['A_IMP']:g}")

    figure.add_measurement(timeToPlotExp)
    figure.finish()

    # Label the bottom panel with the parameters every simulation shares: neutral densities, Zeff, Drr_ie_coeff
    firstParams = paramDicts[simNameList[0]]
    for key in ('nH_at_wall', 'nH_at_wall_GB', 'Zeff', 'Drr_ie_coeff'):
        if any(paramDicts[simName][key] != firstParams[key] for simName in simNameList):
            print(f'Warning: {key} is not the same in every simulation; the label shows that of {simNameList[0]}')
    figure.density_text(firstParams['nH_at_wall'], firstParams['nH_at_wall_GB'],
                        '\n'+r'Z$_{eff}$'+f': {firstParams["Zeff"]:g}, '
                        f'{mo.parameterLabels["Drr_ie_coeff"]}: {firstParams["Drr_ie_coeff"]:g}', fontsize='small')

    figure.time_legend(loc='upper left', bbox_to_anchor=(1.01, 1.0))

    if saveplot:
        figure.save('impurity_check', timeToPlotSim, timeToPlotExp)

    if showPlot:
        plt.show()

    return figure.fig, figure.axDens, figure.axSee


if __name__ == "__main__":

    plt.rcParams.update({'font.size': 28})

    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    plot_impurity_check(shotnum, timeToPlotSim, timeToPlotExp,
                        saveplot=True, detectorsToDrop=detectorsToDrop)
