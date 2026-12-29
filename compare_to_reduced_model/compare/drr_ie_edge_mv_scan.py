"""
This script compares the reduced mirror model 2D scan of the edge D_ie multiplier and the main vessel neutral density
to the SEE array, in shine-through fraction.

The scan is in reduced_mirror_model/drr_ie_edge_mv_scan/: the D_ie multiplier is 100 inside the midplane radius
0.10 m and rises linearly in R to Drr_ie_coeff_edge = 1000, 2000, 5000 at the limiter radius a0 (as in
drr_ie_profile_scan), crossed with the main vessel neutral density nH_at_wall = 1e18, 2e18, 3e18 m^-3. Every other
setting is that of impurity_check/reference (= Drr_ie_coeff_100, nH_at_wall = 5e18, nH_at_wall_GB = 1e16).

The comparison is against the mean of the 27 plasma shots of 2026-07-09 at 6.45 ms, with the forward model of
helpers/shinethru_model.py (ADAS stopping, three energy components, the Z_eff of the simulation as carbon). One column per main vessel
density: the shine-through fraction of each run at one simulated time against the measurement (top), its midplane
density (middle) and its D_ie profile (bottom), colored by the edge multiplier. The steady state comparison of each run (metric of -ln f,
reduced_model_vs_data.fraction_comparison_data()) is printed, and the best run is named.
"""

import os
import re
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, model_output as mo, plotting, shinethru_model as stm
import comparison_metrics as cm
from experiment import ela_data, see_data, thomson_data
from compare import drr_ie_profile_scan, reduced_model_ela as rme, reduced_model_vs_data as rmd

simulation_directory = paths.scan_dir('drr_ie_edge_mv_scan')


def parse_name(simulationName):
    """edge_<edge>_mainVessel_<nH> -> (edge multiplier, main vessel neutral density [m^-3])"""
    m = re.fullmatch(r'edge_([0-9.e+-]+)_mainVessel_([0-9.e+-]+)', simulationName)
    return float(m.group(1)), float(m.group(2))


def plot_edge_mv_scan(measuredData, timeToPlotSim, simulation_directory=simulation_directory,
                      metric=cm.normalized_mean_abs_error, saveplot=False, showPlot=True):
    """
    Shine-through fraction, midplane density and D_ie profile of every run of the scan, one column per main vessel density, and
    the steady state comparison of each run. The Thomson (260710) and ELA (260709)
    densities and T_e are on the density and T_e rows, at R = |x|.

    Returns
    -------
    fig : matplotlib.figure.Figure
    comparisonDict : dict
        Output of reduced_model_vs_data.fraction_scan_comparisons().
    best : str
        Run with the lowest steady state comparison.
    """

    md = measuredData
    names = sorted(mo.find_simulation_names(simulation_directory), key=parse_name)
    edges = sorted(set(parse_name(n)[0] for n in names))
    mvs = sorted(set(parse_name(n)[1] for n in names))

    comparisonDict = rmd.fraction_scan_comparisons(md, metric=metric, simulation_directory=simulation_directory,
                                                   simNameList=names)

    norm = mpl.colors.LogNorm(vmin=min(edges), vmax=max(edges))
    cmap = mpl.colormaps['viridis']

    fig, axs = plt.subplots(4, len(mvs), figsize=(8 * len(mvs), 22.5), sharex=True, sharey='row', layout='constrained',
                            height_ratios=(1.4, 1, 1, 1))
    axs = np.atleast_2d(axs).reshape(4, len(mvs))
    ts, ela = thomson_data.load_thomson(), ela_data.load_ela(md['tExp'])

    b = md['impactParams']
    inner = np.abs(b) < 0.1
    metricName = cm.metric_name(metric)
    print(f"\n{'run':28s} {'t [ms]':>7} {'12.2cm':>7} {'10.7cm':>7} {'inner':>7}  A ratio in/out   steady {metricName}   {rme.metricsHeader}")
    print(f"{'measured':28s} {'':>7} {md['measured'][np.argmax(b)]:7.3f} {md['measured'][np.argmin(np.abs(b - 0.107))]:7.3f} "
          f"{md['measured'][inner].mean():7.3f}")

    for name in names:
        edge, mv = parse_name(name)
        col = mvs.index(mv)
        data = comparisonDict[name]
        k = int(np.argmin(np.abs(data['simTimeArr'] - timeToPlotSim)))
        f = data['predicted'][k]
        color = cmap(norm(edge))
        axs[0, col].plot(b, f, color=color, linewidth=2, marker='s', ms=6)

        sim = stm.load_plasma_profiles(name, simulation_directory)
        axs[1, col].plot(sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=2)
        axs[1, col].plot(-sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=2)
        drr_ie_profile_scan.plot_d_ie(axs[3, col], name, k, color, simulation_directory)
        simEla = rme.simulated_ela(name, simulation_directory, data['simTimeArr'][k])
        for sign in (1, -1):
            axs[2, col].plot(sign * simEla['R'], simEla['Te'], color=color, linewidth=2)

        ratio = np.log(f) / np.log(md['measured'])
        steady = data['steadyMean'] if data['tSimSteady'] < data['simTimeArr'][-1] else np.nan
        print(f"{name:28s} {data['simTimeArr'][k]*1e3:7.2f} {f[np.argmax(b)]:7.3f} {f[np.argmin(np.abs(b - 0.107))]:7.3f} "
              f"{f[inner].mean():7.3f}  {ratio[inner].mean():5.2f} {ratio[~inner].mean():5.2f}      {steady:.3f}"
              f" (steady from {data['tSimSteady']*1e3:.2f} ms)   " + rme.metrics_text(simEla, ela))

    steadyMeans = {n: d['steadyMean'] for n, d in comparisonDict.items()
                   if d['tSimSteady'] < d['simTimeArr'][-1] and np.isfinite(d['steadyMean'])}
    best = min(steadyMeans, key=steadyMeans.get) if steadyMeans else None
    print(f'Best steady state match ({metricName}): {best}')

    a0 = stm.load_plasma_profiles(names[0], simulation_directory)['a0']
    for col, mv in enumerate(mvs):
        ax = axs[0, col]
        plotting.plot_measured_fraction(ax, md)
        ax.set_ylim(0, 1)
        ax.set_title(r'n$_{H,wall}$ = ' + f'{mv:.0e}'.replace('e+', 'e') + r' m$^{-3}$')
        axs[-1, col].set_xlabel('Radius / impact parameter [m]')
        plotting.plot_measured_density(axs[1, col], ts, ela)
        plotting.plot_measured_temperature(axs[2, col], ts, ela)
        axs[1, col].set_ylim(0, None)
        for a in axs[:, col]:
            plotting.plot_limiter_radius(a, a0)
    axs[0, 0].set_ylabel('Shine-thru fraction')
    axs[1, 0].set_ylabel(r'Midplane n$_i$ [m$^{-3}$]')
    axs[1, 0].legend(loc='upper left', fontsize=12)
    axs[2, 0].set_ylabel(r'Midplane T$_e$ [eV]')
    axs[2, 0].legend(loc='upper left', fontsize=12)
    axs[3, 0].set_ylabel(r'D$_{ie}$ [m$^2$/s]')
    axs[0, 0].legend(loc='upper center', fontsize=12)
    fig.suptitle(f'ADAS stopping, E, E/2, E/3, {mo.zeff_label(names[0], simulation_directory)}; simulation {timeToPlotSim*1e3:.2f} ms')

    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs.ravel().tolist(),
                 label=r'$D_{ie}$ multiplier at $a_0$ (100 inside $r$ = 0.10 m)')

    if saveplot:
        saveName = (f"{md['saveStem']}_{mo.scan_name(simulation_directory)}_shinethru_fraction"
                    f"_sim{timeToPlotSim*1e3:.2f}ms_exp{md['tExp']*1e3:.2f}ms.png")
        plotting.save_figure(fig, saveName, dpi=200)

    if showPlot:
        plt.show()

    return fig, comparisonDict, best


if __name__ == "__main__":

    plt.rcParams.update({'font.size': 28})

    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    measuredMean = see_data.mean_27_shots()

    plot_edge_mv_scan(measuredMean, timeToPlotSim, saveplot=True)
