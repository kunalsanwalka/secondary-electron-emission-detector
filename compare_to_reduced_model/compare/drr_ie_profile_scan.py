"""
This script compares the reduced mirror model scan of a radial profile of the ion-electron radial diffusion
multiplier, D_ie, to the SEE array.

The scan is in reduced_mirror_model/drr_ie_profile_scan/: the D_ie multiplier is 100 inside the midplane radius
Drr_ie_r_rise = 0.10 m and rises linearly in R to Drr_ie_coeff_edge = 100 ... 5000 at the limiter radius a0 (the SOL
bins take the edge value). Every other setting is that of impurity_check/reference (= Drr_ie_coeff_100);
Drr_ie_coeff_edge = 100 is the reference itself.

Two comparisons:
    1. In int n dl (parameter_scans.plot_parameter_scan()), as for the other 1D scans.
    2. In shine-through fraction, against the mean of the 27 plasma shots of 2026-07-09 at 6.45 ms, with the forward
       model of helpers/shinethru_model.py (ADAS stopping, three energy components, the Z_eff of the
       simulation as carbon): the profile
       of every run at one simulated time, with its midplane density, and the steady state comparison of each run
       (reduced_model_vs_data.fraction_scan_comparisons()).
"""

import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, model_output as mo, plotting, shinethru_model as stm
import comparison_metrics as cm
from experiment import see_data
from compare import parameter_scans, reduced_model_vs_data as rmd

simulation_directory = paths.scan_dir('drr_ie_profile_scan')
parameter = 'Drr_ie_coeff_edge'
parameterLabel = r'$D_{ie}$ multiplier at $a_0$ (100 inside $r$ = 0.10 m)'


def parameter_value(simulationName):
    """Scanned value from a case name <parameter>_<value>."""
    return float(simulationName.split('_')[-1])


def plot_d_ie(ax, simulationName, timeIdx, color, simulation_directory=simulation_directory):
    """Plot the D_ie profile of a run at one output time on both sides of the axis (log scale)."""

    R, Die = mo.load_d_ie(simulationName, simulation_directory)
    ax.plot(R, Die[timeIdx], color=color, linewidth=2)
    ax.plot(-R, Die[timeIdx], color=color, linewidth=2)
    ax.set_yscale('log')


def plot_fraction_scan(measuredData, timeToPlotSim, simulation_directory=simulation_directory, metric=cm.normalized_mean_abs_error,
                       detectorsToDrop=None, saveplot=False, showPlot=True):
    """
    Measured shine-through fraction against that predicted from every run of the scan at one simulated time (top), with
    the midplane density (middle) and the D_ie profile (bottom, load_d_ie()) of each run, colored by the scanned parameter on a log scale. Prints the steady
    state comparison of each run (metric of -ln f, see reduced_model_vs_data.fraction_comparison_data()).

    Returns
    -------
    fig : matplotlib.figure.Figure
    comparisonDict : dict
        Output of reduced_model_vs_data.fraction_scan_comparisons().
    """

    md = measuredData
    names = sorted(mo.find_simulation_names(simulation_directory), key=parameter_value)
    values = np.array([parameter_value(n) for n in names])

    comparisonDict = rmd.fraction_scan_comparisons(md, metric=metric, simulation_directory=simulation_directory,
                                                   simNameList=names)

    norm = mpl.colors.LogNorm(vmin=values.min(), vmax=values.max())
    cmap = mpl.colormaps['viridis']

    fig, (axF, axN, axD) = plt.subplots(3, 1, figsize=(14, 17), sharex=True, layout='constrained',
                                        height_ratios=(1.4, 1, 1))

    b = md['impactParams']
    inner = np.abs(b) < 0.1
    metricName = cm.metric_name(metric)
    print(f"\n{'run':28s} {'t [ms]':>7} {'12.2cm':>7} {'10.7cm':>7} {'inner':>7}  A ratio in/out   steady {metricName}")
    print(f"{'measured':28s} {'':>7} {md['measured'][np.argmax(b)]:7.3f} {md['measured'][np.argmin(np.abs(b - 0.107))]:7.3f} "
          f"{md['measured'][inner].mean():7.3f}")

    for name, value in zip(names, values):
        data = comparisonDict[name]
        k = int(np.argmin(np.abs(data['simTimeArr'] - timeToPlotSim)))
        f = data['predicted'][k]
        color = cmap(norm(value))
        axF.plot(b, f, color=color, linewidth=2, marker='s', ms=6)

        sim = stm.load_plasma_profiles(name, simulation_directory)
        axN.plot(sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=2)
        axN.plot(-sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=2)
        plot_d_ie(axD, name, k, color, simulation_directory)

        ratio = np.log(f) / np.log(md['measured'])
        print(f"{name:28s} {data['simTimeArr'][k]*1e3:7.2f} {f[np.argmax(b)]:7.3f} {f[np.argmin(np.abs(b - 0.107))]:7.3f} "
              f"{f[inner].mean():7.3f}  {ratio[inner].mean():5.2f} {ratio[~inner].mean():5.2f}      {data['steadyMean']:.3f}"
              f" (steady from {data['tSimSteady']*1e3:.2f} ms)")

    plotting.plot_measured_fraction(axF, md)
    axF.set_ylabel('Shine-thru fraction')
    axF.set_ylim(0, 1)
    axF.legend(loc='upper center', fontsize=14)
    axF.set_title(f'ADAS stopping, E, E/2, E/3, {mo.zeff_label(names[0], simulation_directory)}; simulation {timeToPlotSim*1e3:.2f} ms', loc='right')

    a0 = stm.load_plasma_profiles(names[0], simulation_directory)['a0']
    for ax in (axF, axN, axD):
        plotting.plot_limiter_radius(ax, a0)
    axN.set_ylabel(r'Midplane n$_i$ [m$^{-3}$]')
    axN.set_ylim(0, None)
    axD.set_ylabel(r'D$_{ie}$ [m$^2$/s]')
    axD.set_xlabel('Radius / impact parameter [m]')

    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[axF, axN, axD], label=parameterLabel)

    if saveplot:
        saveName = (f"{md['saveStem']}_{mo.scan_name(simulation_directory)}_shinethru_fraction"
                    f"_sim{timeToPlotSim*1e3:.2f}ms_exp{md['tExp']*1e3:.2f}ms.png")
        plotting.save_figure(fig, saveName, dpi=300)

    if showPlot:
        plt.show()

    return fig, comparisonDict


if __name__ == "__main__":

    plt.rcParams.update({'font.size': 20})

    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    #### 1. int n dl against shot 260709060

    parameter_scans.plot_parameter_scan(shotnum, timeToPlotSim, timeToPlotExp, simulation_directory,
                        parameter=parameter, parameterLabel=parameterLabel,
                        logScale=True, markLimiter=True, saveplot=True, detectorsToDrop=detectorsToDrop)

    #### 2. Shine-through fraction against the 27-shot mean

    measuredMean = see_data.mean_27_shots()

    plot_fraction_scan(measuredMean, timeToPlotSim, detectorsToDrop=detectorsToDrop, saveplot=True)
