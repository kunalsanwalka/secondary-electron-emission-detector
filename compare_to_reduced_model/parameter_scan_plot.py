"""
Plot of a 1D scan of one input parameter of the reduced mirror model against the SEE array, shared by the scan
scripts (sol_width_scan.py, nbi_energy_scan.py, nbi_impact_scan.py).

Used by limiter_bias_scan.py as well. It makes the same plot as drr_scan.py (midplane radial density profile on the bottom, synthetic SEE signal against
the measured one on top), with every simulation of the scan colored (viridis) by the value of the scanned
parameter, which is read from the simulation's output file and shown in the colorbar.
"""

import ast
import os
import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
from matplotlib.cm import ScalarMappable

import reduced_model_vs_data as rmd
from reduced_model_vs_data import cvd
import reduced_model_radial_profiles as rmrp     # also sets the font size

def scanned_value(simName, simulation_directory, parameter, params):
    """
    Value of the scanned parameter of a simulation: from its output file (params, from
    rmrp.simulation_parameters()) if it is stored there, otherwise from the line `parameter = ...` of its
    inputs.py (not every input is stored in the output file, e.g. b0).
    """

    if parameter in params:
        return float(params[parameter])

    inputsPath = os.path.join(rmd.scan_directory(simulation_directory), simName, 'inputs.py')
    with open(inputsPath) as f:
        match = re.search(rf'^{re.escape(parameter)}\s*=\s*([^#\n]+)', f.read(), flags=re.MULTILINE)
    if match is None:
        raise KeyError(f'{parameter} is neither in the output file nor in {inputsPath}')

    return float(ast.literal_eval(match.group(1).strip()))

def plot_parameter_scan(shotnum, timeToPlotSim, timeToPlotExp, simulation_directory, parameter, parameterLabel,
                        logScale=False, symlogThresh=None, markLimiter=False, showPlot=True, detectorsToDrop=None,
                        saveplot=False):
    """
    Plot the midplane radial density profile and the synthetic diagnostic of every finished simulation of a 1D
    scan at one simulated time, against the measured signal at one experimental time.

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
    parameter : str
        Name of the scanned inputs.py parameter, e.g. 'd_SOL'. It sets the color of each simulation.
    parameterLabel : str
        Colorbar label of the parameter, with its units, e.g. r'$d_{SOL}$ [m]'.
    logScale : bool
        Color on a log scale of the parameter (all its values must be > 0).
        Default is False.
    symlogThresh : float
        Color on a symmetric log scale of the parameter, linear within +-symlogThresh of 0 and logarithmic beyond
        it, for scans that include 0 and span decades (e.g. I_BIAS = 0, 1, ..., 100 A with symlogThresh = 1).
        Default is None (a linear or log scale, as logScale says).
    markLimiter : bool
        Draw grey dashed vertical lines at +-a0 in both panels: the midplane radius of the limiter flux surface
        (the edge of the core, where the SOL bins start), and the impact parameter of the chord that grazes it.
        Default is False.
    showPlot : bool
        Show the figure before returning.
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

    #### Finished simulations of the scan, ordered by the scanned parameter

    simNameList = rmd.find_simulation_names(simulation_directory)

    if len(simNameList) == 0:
        raise FileNotFoundError(f'No finished simulations in {simulation_directory}')

    paramDicts = {simName: rmrp.simulation_parameters(simName, simulation_directory) for simName in simNameList}
    values = {simName: scanned_value(simName, simulation_directory, parameter, paramDicts[simName])
              for simName in simNameList}
    simNameList = sorted(simNameList, key=lambda simName: values[simName])

    # Warn if anything besides the scanned parameter differs between the simulations
    otherVaried = [key for key in rmrp.varied_parameters(list(paramDicts.values())) if key not in (parameter, 'RUN_NAME')]
    if len(otherVaried) > 0:
        print(f'Note: besides {parameter}, these parameters differ between the simulations (they may be derived '
              f'from {parameter}, e.g. NR_SOL from d_SOL): {otherVaried}')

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

    # Color of each simulation from the value of the scanned parameter
    uniqueValues = np.unique(list(values.values()))
    if len(uniqueValues) > 1:
        if symlogThresh is not None:
            norm = SymLogNorm(linthresh=symlogThresh, vmin=uniqueValues.min(), vmax=uniqueValues.max(), base=10)
        else:
            normClass = LogNorm if logScale else Normalize
            norm = normClass(vmin=uniqueValues.min(), vmax=uniqueValues.max())
    else:
        norm = None
    cmap = plt.cm.viridis

    xLim = 1.1 * np.max(np.abs(impactParams))
    usedSimTimes = []
    a0List = []

    for simName in simNameList:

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

        color = cmap(norm(values[simName])) if norm is not None else cmap(0.5)

        #### Radial profile at the midplane
        ax1.plot(radialGrid, radialDens,
                 color=color,
                 linewidth=3)
        ax1.plot(-radialGrid, radialDens,
                 color=color,
                 linewidth=3)

        #### Synthetic SEE signal
        ax2.plot(impactParams, simData,
                 color=color,
                 linewidth=3)

        xLim = max(xLim, 1.1 * sim['a_edge'])
        a0List.append(sim['a0'])

    # Limiter flux surface at the midplane
    if markLimiter:
        a0 = a0List[0]
        if np.ptp(a0List) > 1e-9:
            print(f'Warning: the limiter radius a0 differs between the simulations ({min(a0List):.4f} to '
                  f'{max(a0List):.4f} m); marking that of {simNameList[0]}')
        for ax in (ax1, ax2):
            for sign in (-1, 1):
                ax.axvline(sign * a0, color='gray', linestyle='dashed', linewidth=2,
                           label=f'Limiter surface, $a_0$ = {a0:.3f} m' if (ax is ax2 and sign == 1) else None)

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

    # Colorbar of the scanned parameter, ticked at the scanned values
    if norm is not None:
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=[ax1, ax2])
        cbar.set_ticks(uniqueValues)
        cbar.set_ticklabels([f'{v:g}' for v in uniqueValues])
        cbar.ax.minorticks_off()
        cbar.set_label(parameterLabel)
    else:
        print(f'Only one value of {parameter} ({uniqueValues[0]:g}), so no colorbar')

    # Label the bottom panel with the neutral densities, if they are the same in every simulation
    firstParams = paramDicts[simNameList[0]]
    if all(key in firstParams and key not in otherVaried and key != parameter for key in rmrp.densityParameters):
        densText = (f'Gas Box '+r'$n_n$'+f': {cvd.density_label(firstParams["nH_at_wall_GB"])}\n'
                    f'Main Vessel '+r'$n_n$'+f': {cvd.density_label(firstParams["nH_at_wall"])}')
        ax1.text(0.98, 0.05, densText,
                 transform=ax1.transAxes,
                 ha='right', va='bottom',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Legend title: the simulated time (the range, if the closest timesteps differ)
    tMinStr, tMaxStr = f'{min(usedSimTimes)*1e3:.2f}', f'{max(usedSimTimes)*1e3:.2f}'
    legendTitle = f'Simulation {tMinStr}ms' if tMinStr == tMaxStr else f'Simulation {tMinStr}-{tMaxStr}ms'

    ax2.legend(title=legendTitle, loc='lower center', fontsize='small', title_fontsize='small')

    if saveplot:
        savePath = (rmd.plotDir + f'/{shotnum}_{rmd.scan_name(simulation_directory)}_radial_and_synthetic'
                    f'_sim{timeToPlotSim*1e3:.2f}ms_exp{timeToPlotExp*1e3:.2f}ms{cvd.drop_suffix(detectorsToDrop)}.png')
        fig.savefig(savePath, dpi=600)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, ax1, ax2
