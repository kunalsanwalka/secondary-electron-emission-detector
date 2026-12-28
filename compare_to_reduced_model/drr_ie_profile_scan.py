"""
This script compares the reduced mirror model scan of a radial profile of the ion-electron radial diffusion
multiplier, D_ie, to the SEE array.

The scan is in reduced_mirror_model/drr_ie_profile_scan/: the D_ie multiplier is 100 inside the midplane radius
Drr_ie_r_rise = 0.10 m and rises linearly in R to Drr_ie_coeff_edge = 100 ... 5000 at the limiter radius a0 (the SOL
bins take the edge value). Every other setting is that of impurity_check/reference (= Drr_ie_coeff_100);
Drr_ie_coeff_edge = 100 is the reference itself.

Two comparisons:
    1. In int n dl (parameter_scan_plot.plot_parameter_scan()), as for the other 1D scans.
    2. In shine-through fraction, against the mean of the 27 plasma shots of 2026-07-09 at 6.45 ms, with the forward
       model of reduced_model_shinethru_fraction.py (ADAS stopping, three energy components, the Z_eff of the
       simulation as carbon): the profile
       of every run at one simulated time, with its midplane density, and the steady state comparison of each run
       (reduced_model_vs_data.fraction_scan_comparisons()).
"""

import os

import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from parameter_scan_plot import plot_parameter_scan
import reduced_model_vs_data as rmd
import reduced_model_shinethru_fraction as rsf
import comparison_metrics as cm

simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/drr_ie_profile_scan/'
parameter = 'Drr_ie_coeff_edge'
parameterLabel = r'$D_{ie}$ multiplier at $a_0$ (100 inside $r$ = 0.10 m)'


def parameter_value(simulationName):
    """Scanned value from a case name <parameter>_<value>."""
    return float(simulationName.split('_')[-1])


def load_d_ie(simulationName, simulation_directory=simulation_directory):
    """
    Ion-electron radial diffusion coefficient of a run: the density-weighted mean over the ion speeds of the D_ie
    actually used (classical D_ie times the multiplier of each bin), from the 'D_ie' dataset of the output.

    Returns
    -------
    R : np.array
        Midplane radius of the radial bins (core, then SOL). [m]
    D_ie : np.array
        [time x R]. [m^2/s]
    """

    with h5py.File(rmd.simulation_output_path(simulationName, simulation_directory), 'r') as f:
        return f['R'][:], f['D_ie'][:]


def plot_d_ie(ax, simulationName, timeIdx, color, simulation_directory=simulation_directory):
    """Plot the D_ie profile of a run at one output time on both sides of the axis (log scale)."""

    R, Die = load_d_ie(simulationName, simulation_directory)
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
    names = sorted(rmd.find_simulation_names(simulation_directory), key=parameter_value)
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

        sim = rsf.load_plasma_profiles(name, simulation_directory)
        axN.plot(sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=2)
        axN.plot(-sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=2)
        plot_d_ie(axD, name, k, color, simulation_directory)

        ratio = np.log(f) / np.log(md['measured'])
        print(f"{name:28s} {data['simTimeArr'][k]*1e3:7.2f} {f[np.argmax(b)]:7.3f} {f[np.argmin(np.abs(b - 0.107))]:7.3f} "
              f"{f[inner].mean():7.3f}  {ratio[inner].mean():5.2f} {ratio[~inner].mean():5.2f}      {data['steadyMean']:.3f}"
              f" (steady from {data['tSimSteady']*1e3:.2f} ms)")

    axF.plot(b, md['measured'], color='k', linewidth=3, linestyle='dashed')
    axF.errorbar(b, md['measured'], yerr=md['sigmaThick'], color='k', fmt='o', ms=10, elinewidth=7)
    axF.errorbar(b, md['measured'], yerr=md['sigmaThin'], color='k', fmt='o', ms=10, elinewidth=3, label=md['label'])
    axF.set_ylabel('Shine-thru fraction')
    axF.set_ylim(0, 1)
    axF.legend(loc='upper center', fontsize=14)
    axF.set_title(f'ADAS stopping, E, E/2, E/3, {rmd.zeff_label(names[0], simulation_directory)}; simulation {timeToPlotSim*1e3:.2f} ms', loc='right')

    a0 = rsf.load_plasma_profiles(names[0], simulation_directory)['a0']
    for ax in (axF, axN, axD):
        ax.axvline(a0, color='grey', linestyle='dashed')
        ax.axvline(-a0, color='grey', linestyle='dashed')
    axN.set_ylabel(r'Midplane n$_i$ [m$^{-3}$]')
    axN.set_ylim(0, None)
    axD.set_ylabel(r'D$_{ie}$ [m$^2$/s]')
    axD.set_xlabel('Radius / impact parameter [m]')

    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[axF, axN, axD], label=parameterLabel)

    if saveplot:
        os.makedirs(rmd.plotDir, exist_ok=True)
        savePath = (f"{rmd.plotDir}/{md['saveStem']}_{rmd.scan_name(simulation_directory)}_shinethru_fraction"
                    f"_sim{timeToPlotSim*1e3:.2f}ms_exp{md['tExp']*1e3:.2f}ms.png")
        fig.savefig(savePath, dpi=300)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, comparisonDict


if __name__ == "__main__":

    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    #### 1. int n dl against shot 260709060

    plot_parameter_scan(shotnum, timeToPlotSim, timeToPlotExp, simulation_directory,
                        parameter=parameter, parameterLabel=parameterLabel,
                        logScale=True, markLimiter=True, saveplot=True, detectorsToDrop=detectorsToDrop)

    #### 2. Shine-through fraction against the 27-shot mean

    shotList = (list(range(260709060, 260709069)) + list(range(260709070, 260709079))
                + list(range(260709080, 260709089)))
    measuredMean = rsf.average_measured_at_time(shotList, timeToPlotExp, detectorsToDrop=detectorsToDrop,
                                                checkDetectors=(16, 17, 18, 19, 20))

    plot_fraction_scan(measuredMean, timeToPlotSim, detectorsToDrop=detectorsToDrop, saveplot=True)
