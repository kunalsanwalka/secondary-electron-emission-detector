"""
This script compares the two 1D Drr_ie_coeff scans of the reduced mirror model, with and without classical
ion-ion radial diffusion (Drr = "None" and Drr = "Classical"), to the SEE array.

It makes the same plot as plot_radial_and_synthetic_scan() in reduced_model_radial_profiles.py (midplane radial
density profile on the bottom, synthetic SEE signal against the measured one on top), with every simulation of
both scans on the same axes. The color of a simulation is set by its Drr_ie_coeff (viridis, log scale, shown in
the colorbar) and its line style by its Drr (dashed for "None", solid for "Classical").
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, model_output as mo
from helpers.density_see_figure import DensitySeeFigure

# The two scans to compare
scanRoot = paths.scansDir
scanDirectories = [scanRoot + 'radial_transport_scan_drr_none/',
                   scanRoot + 'radial_transport_scan_drr_classical/']

# Line style of the simulations for each value of Drr
drrLineStyles = {'None': 'dashed',
                 'Classical': 'solid'}


def parameter_string(value):
    """
    String value of an input parameter read from an output file (h5py may return bytes).
    """

    return value.decode() if isinstance(value, bytes) else str(value)


def plot_drr_scans(shotnum, timeToPlotSim, timeToPlotExp, scanDirectories=scanDirectories, showPlot=True,
                   detectorsToDrop=None, saveplot=False):
    """
    Plot the midplane radial density profile and the synthetic diagnostic of every simulation of the Drr scans
    at one simulated time, against the measured signal at one experimental time.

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
    scanDirectories : list of str
        Scan directories whose finished simulations are plotted.
        Default is the Drr = "None" and Drr = "Classical" scans.
    showPlot : bool
        Show the figure before returning.
        Default is True.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are left out of the plot.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards see_data.defaultDetectorsToDrop (the railed detector, index 15).
    saveplot : bool
        Save the plot in paths.plotDir as
        f'{shotnum}_drr_scan_radial_and_synthetic_sim{t_sim}ms_exp{t_exp}ms{drop_suffix(detectorsToDrop)}.png'.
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

    #### Simulations of every scan, with their Drr and Drr_ie_coeff

    simList = []
    for scanDir in scanDirectories:
        for simName in mo.find_simulation_names(scanDir):
            params = mo.simulation_parameters(simName, scanDir)
            simList.append({'name': simName,
                            'dir': scanDir,
                            'params': params,
                            'Drr': parameter_string(params['Drr']),
                            'coeff': float(params['Drr_ie_coeff'])})

    if len(simList) == 0:
        raise FileNotFoundError(f'No finished simulations in {scanDirectories}')

    # Order by Drr, then Drr_ie_coeff
    simList.sort(key=lambda s: (s['Drr'], s['coeff']))

    for s in simList:
        if s['Drr'] not in drrLineStyles:
            raise ValueError(f"{s['dir']}{s['name']} has Drr = {s['Drr']}, which has no line style in drrLineStyles")

    #### Figure

    figure = DensitySeeFigure(shotnum, detectorsToDrop)
    fig, ax1, ax2 = figure.fig, figure.axDens, figure.axSee

    # Color of each simulation from its Drr_ie_coeff, on a log scale (the scan values span 1 to 500)
    coeffs = np.unique([s['coeff'] for s in simList])
    norm = LogNorm(vmin=coeffs.min(), vmax=coeffs.max()) if len(coeffs) > 1 else None
    cmap = plt.cm.viridis

    for s in simList:
        figure.add_simulation(s['name'], s['dir'], timeToPlotSim, color=cmap(norm(s['coeff'])) if norm is not None else cmap(0.5),
                              linestyle=drrLineStyles[s['Drr']])

    figure.add_measurement(timeToPlotExp)
    figure.finish()

    # Colorbar of Drr_ie_coeff, ticked at the scanned values
    if norm is not None:
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=[ax1, ax2])
        cbar.set_ticks(coeffs)
        cbar.set_ticklabels([f'{c:g}' for c in coeffs])
        cbar.ax.minorticks_off()
        cbar.set_label(mo.parameterLabels['Drr_ie_coeff'])

    # Label the bottom panel with the neutral densities, if they are the same in every simulation
    firstParams = simList[0]['params']
    if all(key in firstParams and all(s['params'].get(key) == firstParams[key] for s in simList)
           for key in mo.densityParameters):
        figure.density_text(firstParams['nH_at_wall'], firstParams['nH_at_wall_GB'])

    # Legend: the line style of each Drr present, and the measured signal
    handles = [Line2D([], [], color='gray', linestyle=drrLineStyles[drr], linewidth=3, label=f'Drr {drr}')
               for drr in drrLineStyles if any(s['Drr'] == drr for s in simList)]
    expHandles, expLabels = ax2.get_legend_handles_labels()

    figure.time_legend(handles=handles + expHandles, labels=[h.get_label() for h in handles] + expLabels, loc='lower center')

    if saveplot:
        figure.save('drr_scan', timeToPlotSim, timeToPlotExp)

    if showPlot:
        plt.show()

    return fig, ax1, ax2


if __name__ == "__main__":

    plt.rcParams.update({'font.size': 28})

    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    plot_drr_scans(shotnum, timeToPlotSim, timeToPlotExp,
                   saveplot=True, detectorsToDrop=detectorsToDrop)
