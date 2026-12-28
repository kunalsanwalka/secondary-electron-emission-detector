"""
This script compares the two 1D Drr_ie_coeff scans of the reduced mirror model, with and without classical
ion-ion radial diffusion (Drr = "None" and Drr = "Classical"), to the SEE array.

It makes the same plot as plot_radial_and_synthetic_scan() in reduced_model_radial_profiles.py (midplane radial
density profile on the bottom, synthetic SEE signal against the measured one on top), with every simulation of
both scans on the same axes. The color of a simulation is set by its Drr_ie_coeff (viridis, log scale, shown in
the colorbar) and its line style by its Drr (dashed for "None", solid for "Classical").
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

import reduced_model_vs_data as rmd
from reduced_model_vs_data import cvd
import reduced_model_radial_profiles as rmrp     # also sets the font size

# The two scans to compare
scanRoot = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/'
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
        Default is None, which discards rmd.defaultDetectorsToDrop (the railed detector, index 15).
    saveplot : bool
        Save the plot in rmd.plotDir as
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

    if detectorsToDrop is None:
        detectorsToDrop = rmd.defaultDetectorsToDrop

    #### Simulations of every scan, with their Drr and Drr_ie_coeff

    simList = []
    for scanDir in scanDirectories:
        for simName in rmd.find_simulation_names(scanDir):
            params = rmrp.simulation_parameters(simName, scanDir)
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

    # Color of each simulation from its Drr_ie_coeff, on a log scale (the scan values span 1 to 500)
    coeffs = np.unique([s['coeff'] for s in simList])
    norm = LogNorm(vmin=coeffs.min(), vmax=coeffs.max()) if len(coeffs) > 1 else None
    cmap = plt.cm.viridis

    xLim = 1.1 * np.max(np.abs(impactParams))
    usedSimTimes = []

    for s in simList:

        sim = rmd.load_simulation(s['name'], s['dir'])
        simTimeArr = sim['t']

        # Find the index of the closest time in the simulation data
        timeIdx = np.argmin(np.abs(simTimeArr - timeToPlotSim))
        usedSimTimes.append(simTimeArr[timeIdx])

        if np.abs(simTimeArr[timeIdx] - timeToPlotSim) > 0.1e-3:
            print(f"{rmd.scan_name(s['dir'])}/{s['name']}: requested simulation time {timeToPlotSim*1e3:.2f} ms, "
                  f"using the closest one, {simTimeArr[timeIdx]*1e3:.2f} ms "
                  f"(the simulation runs to {simTimeArr[-1]*1e3:.2f} ms)")

        # Midplane radial profile, from the same interpolation the synthetic diagnostic integrates through
        radialGrid = np.linspace(0, 1.05 * sim['a_edge'], 500)
        interpFunc = rmd.density_interpolator(sim)
        radialDens = interpFunc(radialGrid, np.zeros_like(radialGrid))[:, timeIdx]

        # Synthetic SEE signal [simTime x detector], only the detectors with data, sorted by impact parameter
        syntheticSignal, _ = rmd.synthetic_see_signal(s['name'], detDictList, simulation_directory=s['dir'])
        simData = syntheticSignal[timeIdx, dataPresent][sortIdx]

        color = cmap(norm(s['coeff'])) if norm is not None else cmap(0.5)
        lineStyle = drrLineStyles[s['Drr']]

        #### Radial profile at the midplane
        ax1.plot(radialGrid, radialDens,
                 color=color,
                 linestyle=lineStyle,
                 linewidth=3)
        ax1.plot(-radialGrid, radialDens,
                 color=color,
                 linestyle=lineStyle,
                 linewidth=3)

        #### Synthetic SEE signal
        ax2.plot(impactParams, simData,
                 color=color,
                 linestyle=lineStyle,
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

    # Colorbar of Drr_ie_coeff, ticked at the scanned values
    if norm is not None:
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=[ax1, ax2])
        cbar.set_ticks(coeffs)
        cbar.set_ticklabels([f'{c:g}' for c in coeffs])
        cbar.ax.minorticks_off()
        cbar.set_label(rmrp.parameterLabels['Drr_ie_coeff'])

    # Label the bottom panel with the neutral densities, if they are the same in every simulation
    firstParams = simList[0]['params']
    if all(key in firstParams and all(s['params'].get(key) == firstParams[key] for s in simList)
           for key in rmrp.densityParameters):
        densText = (f'Gas Box '+r'$n_n$'+f': {cvd.density_label(firstParams["nH_at_wall_GB"])}\n'
                    f'Main Vessel '+r'$n_n$'+f': {cvd.density_label(firstParams["nH_at_wall"])}')
        ax1.text(0.98, 0.05, densText,
                 transform=ax1.transAxes,
                 ha='right', va='bottom',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Legend: the line style of each Drr present, and the measured signal
    handles = [Line2D([], [], color='gray', linestyle=drrLineStyles[drr], linewidth=3, label=f'Drr {drr}')
               for drr in drrLineStyles if any(s['Drr'] == drr for s in simList)]
    expHandles, expLabels = ax2.get_legend_handles_labels()

    # Legend title: the simulated time (the range, if the closest timesteps differ)
    tMinStr, tMaxStr = f'{min(usedSimTimes)*1e3:.2f}', f'{max(usedSimTimes)*1e3:.2f}'
    legendTitle = f'Simulation {tMinStr}ms' if tMinStr == tMaxStr else f'Simulation {tMinStr}-{tMaxStr}ms'

    ax2.legend(handles=handles + expHandles, labels=[h.get_label() for h in handles] + expLabels,
               title=legendTitle, loc='lower center', fontsize='small', title_fontsize='small')

    if saveplot:
        savePath = (rmd.plotDir + f'/{shotnum}_drr_scan_radial_and_synthetic'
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

    plot_drr_scans(shotnum, timeToPlotSim, timeToPlotExp,
                   saveplot=True, detectorsToDrop=detectorsToDrop)
