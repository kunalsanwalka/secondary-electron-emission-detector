"""
This script compares the reduced mirror model 2D scan of the edge D_ie multiplier and the main vessel neutral density
to the SEE array, in shine-through fraction.

The scan is in reduced_mirror_model/drr_ie_edge_mv_scan/: the D_ie multiplier is 100 inside the midplane radius
0.10 m and rises linearly in R to Drr_ie_coeff_edge = 1000, 2000, 5000 at the limiter radius a0 (as in
drr_ie_profile_scan), crossed with the main vessel neutral density nH_at_wall = 1e18, 2e18, 3e18 m^-3. Every other
setting is that of impurity_check/reference (= Drr_ie_coeff_100, nH_at_wall = 5e18, nH_at_wall_GB = 1e16).

The comparison is against the mean of the 27 plasma shots of 2026-07-09 at 6.45 ms, with the forward model of
reduced_model_shinethru_fraction.py (ADAS stopping, three energy components, the Z_eff of the simulation as carbon). One column per main vessel
density: the shine-through fraction of each run at one simulated time against the measurement (top), its midplane
density (middle) and its D_ie profile (bottom), colored by the edge multiplier. The steady state comparison of each run (metric of -ln f,
reduced_model_vs_data.fraction_comparison_data()) is printed, and the best run is named.
"""

import os
import re

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

import reduced_model_vs_data as rmd
import reduced_model_shinethru_fraction as rsf
import reduced_model_halpha as rmh
import reduced_model_thomson as rmt
import comparison_metrics as cm
from drr_ie_profile_scan import plot_d_ie

simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/drr_ie_edge_mv_scan/'


def parse_name(simulationName):
    """edge_<edge>_mainVessel_<nH> -> (edge multiplier, main vessel neutral density [m^-3])"""
    m = re.fullmatch(r'edge_([0-9.e+-]+)_mainVessel_([0-9.e+-]+)', simulationName)
    return float(m.group(1)), float(m.group(2))


def plot_edge_mv_scan(measuredData, timeToPlotSim, simulation_directory=simulation_directory,
                      metric=cm.normalized_mean_abs_error, saveplot=False, showPlot=True, dalphaMeas=None):
    """
    Shine-through fraction, midplane density and D_ie profile of every run of the scan, one column per main vessel density, and
    the steady state comparison of each run. The Thomson n_e (260710, at R = |x|) is on the density row; dalphaMeas
    (reduced_model_halpha.measured_dalpha()) adds a row with the D-alpha of the midplane fibers and of the AXUV array.

    Returns
    -------
    fig : matplotlib.figure.Figure
    comparisonDict : dict
        Output of reduced_model_vs_data.fraction_scan_comparisons().
    best : str
        Run with the lowest steady state comparison.
    """

    md = measuredData
    names = sorted(rmd.find_simulation_names(simulation_directory), key=parse_name)
    edges = sorted(set(parse_name(n)[0] for n in names))
    mvs = sorted(set(parse_name(n)[1] for n in names))

    comparisonDict = rmd.fraction_scan_comparisons(md, metric=metric, simulation_directory=simulation_directory,
                                                   simNameList=names)

    norm = mpl.colors.LogNorm(vmin=min(edges), vmax=max(edges))
    cmap = mpl.colormaps['viridis']

    nRows = 3 if dalphaMeas is None else 4
    fig, axs = plt.subplots(nRows, len(mvs), figsize=(8 * len(mvs), 17 if nRows == 3 else 22.5), sharex=True,
                            sharey='row', layout='constrained', height_ratios=(1.4, 1, 1, 1.2)[:nRows])
    axs = np.atleast_2d(axs).reshape(nRows, len(mvs))
    ts = rmt.load_thomson()

    b = md['impactParams']
    inner = np.abs(b) < 0.1
    metricName = cm.metric_name(metric)
    print(f"\n{'run':28s} {'t [ms]':>7} {'12.2cm':>7} {'10.7cm':>7} {'inner':>7}  A ratio in/out   steady {metricName}")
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

        sim = rsf.load_plasma_profiles(name, simulation_directory)
        axs[1, col].plot(sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=2)
        axs[1, col].plot(-sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=2)
        plot_d_ie(axs[2, col], name, k, color, simulation_directory)
        errText = ''
        if dalphaMeas is not None:
            errs = rmh.plot_dalpha_run(axs[3, col], dalphaMeas, name, simulation_directory,
                                       data['simTimeArr'][k], color=color, linewidth=2)
            errText = f"   D-alpha err fibers, fibers + AXUV {errs[0]:.3f} {errs[1]:.3f}"

        ratio = np.log(f) / np.log(md['measured'])
        steady = data['steadyMean'] if data['tSimSteady'] < data['simTimeArr'][-1] else np.nan
        print(f"{name:28s} {data['simTimeArr'][k]*1e3:7.2f} {f[np.argmax(b)]:7.3f} {f[np.argmin(np.abs(b - 0.107))]:7.3f} "
              f"{f[inner].mean():7.3f}  {ratio[inner].mean():5.2f} {ratio[~inner].mean():5.2f}      {steady:.3f}"
              f" (steady from {data['tSimSteady']*1e3:.2f} ms)" + errText)

    steadyMeans = {n: d['steadyMean'] for n, d in comparisonDict.items()
                   if d['tSimSteady'] < d['simTimeArr'][-1] and np.isfinite(d['steadyMean'])}
    best = min(steadyMeans, key=steadyMeans.get) if steadyMeans else None
    print(f'Best steady state match ({metricName}): {best}')

    a0 = rsf.load_plasma_profiles(names[0], simulation_directory)['a0']
    for col, mv in enumerate(mvs):
        ax = axs[0, col]
        ax.plot(b, md['measured'], color='k', linewidth=3, linestyle='dashed')
        ax.errorbar(b, md['measured'], yerr=md['sigmaThick'], color='k', fmt='o', ms=10, elinewidth=7)
        ax.errorbar(b, md['measured'], yerr=md['sigmaThin'], color='k', fmt='o', ms=10, elinewidth=3, label=md['label'])
        ax.set_ylim(0, 1)
        ax.set_title(r'n$_{H,wall}$ = ' + f'{mv:.0e}'.replace('e+', 'e') + r' m$^{-3}$')
        axs[-1, col].set_xlabel('Radius / impact parameter [m]')
        tsR, tsN, tsSig = ts['ne']
        axs[1, col].errorbar(tsR, tsN, yerr=tsSig, color='k', fmt='o', ms=11, elinewidth=3,
                             label=f"Thomson n$_e$ (260710, 37 shots, {ts['t']*1e3:.2f} ms)")
        if dalphaMeas is not None:
            rmh.plot_dalpha_measured(axs[3, col], dalphaMeas, legend=col == 0)
        axs[1, col].set_ylim(0, None)
        for a in axs[:, col]:
            a.axvline(a0, color='grey', linestyle='dashed')
            a.axvline(-a0, color='grey', linestyle='dashed')
    axs[0, 0].set_ylabel('Shine-thru fraction')
    axs[1, 0].set_ylabel(r'Midplane n$_i$ [m$^{-3}$]')
    axs[1, 0].legend(loc='upper center', fontsize=14)
    if dalphaMeas is not None:
        axs[3, 0].set_ylabel(r'Line-integrated D$_\alpha$ [norm.]')
    axs[2, 0].set_ylabel(r'D$_{ie}$ [m$^2$/s]')
    axs[0, 0].legend(loc='upper center', fontsize=12)
    fig.suptitle(f'ADAS stopping, E, E/2, E/3, {rmd.zeff_label(names[0], simulation_directory)}; simulation {timeToPlotSim*1e3:.2f} ms')

    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs.ravel().tolist(),
                 label=r'$D_{ie}$ multiplier at $a_0$ (100 inside $r$ = 0.10 m)')

    if saveplot:
        os.makedirs(rmd.plotDir, exist_ok=True)
        savePath = (f"{rmd.plotDir}/{md['saveStem']}_{rmd.scan_name(simulation_directory)}_shinethru_fraction"
                    f"_sim{timeToPlotSim*1e3:.2f}ms_exp{md['tExp']*1e3:.2f}ms.png")
        fig.savefig(savePath, dpi=300 if dalphaMeas is None else 200)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, comparisonDict, best


if __name__ == "__main__":

    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    # Mean of the 27 plasma shots of 2026-07-09 (references 059, 069, 079)
    shotList = (list(range(260709060, 260709069)) + list(range(260709070, 260709079))
                + list(range(260709080, 260709089)))
    measuredMean = rsf.average_measured_at_time(shotList, timeToPlotExp, detectorsToDrop=detectorsToDrop,
                                                checkDetectors=(16, 17, 18, 19, 20))

    plot_edge_mv_scan(measuredMean, timeToPlotSim, saveplot=True, dalphaMeas=rmh.measured_dalpha(timeToPlotExp))
