"""
This script compares the reduced mirror model scan of anomalous radial transport models to the SEE array, in
shine-through fraction.

The scan is in reduced_mirror_model/anomalous_transport_scan/. An anomalous diffusion coefficient D_anom, the same for
every ion speed, is added to D_ie on every radial bin; its radial shape is set by the plasma, not by an input profile:
    Bohm     : D_anom = C T_e / (16 e B0), with the classical D_ie under it (Drr_ie_coeff = 1).
    CritGrad : D_anom = C T_e / (16 e B0) max(0, a0 |dn/dr| / n - g_c), with the reference D_ie under it
               (Drr_ie_coeff = 100).
each at the main vessel neutral density nH_at_wall = 3e18 and 5e18 m^-3. Every other setting is that of
impurity_check/reference. The Bohm runs are extended in reduced_mirror_model/bohm_mv_scan/ to C = 2, 4, 8 at
nH_at_wall = 1e18-3e18, which is plotted the same way, and reduced_mirror_model/gyrobohm_scan/ has gyro-Bohm,
    GyroBohm : D_anom = C T_e / (16 e B0) rho_s / a0, rho_s = sqrt(m_i T_e) / (e B0), on the classical D_ie,
at C = 150-600 and nH_at_wall = 2e18-3e18. reduced_mirror_model/interchange_scan/ has an interchange threshold model,
    Interchange : D_anom = C T_e / (16 e B0) max(0, G - G_c), G = -d ln p / d ln r with p = (2/3) W_i + n T_e the
                  total midplane pressure (fast ions included), on the classical D_ie,
at C = 10-100, G_c = 0.25-1 and nH_at_wall = 2e18, 3e18 (the flute drive kappa . grad p, with the paraxial bad
curvature proportional to r).

The comparison is against the mean of the 27 plasma shots of 2026-07-09 at 6.45 ms, with the forward model of
helpers/shinethru_model.py (ADAS stopping, three energy components, the Z_eff of the simulation as carbon).
One figure per model, one column per main vessel density: the shine-through fraction of each run at one simulated time
against the measurement (top), its midplane density (middle) and its diffusion coefficients (bottom: D_ie dashed, D_anom
dotted, their sum solid; decompose_d()), colored by C (and, for CritGrad, thin lines for the higher g_c). The steady state comparison of each run (metric of -ln f,
reduced_model_vs_data.fraction_comparison_data()) is printed, and the best run of each model is named.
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
from compare import reduced_model_ela as rme, reduced_model_thomson as rmt, reduced_model_vs_data as rmd

simulation_directory = paths.scan_dir('anomalous_transport_scan')


def parse_name(simulationName):
    """
    bohm_<C>_mainVessel_<nH>, gyrobohm_<C>_mainVessel_<nH>, critgrad_<C>_crit_<g_c>_mainVessel_<nH> or
    interchange_<C>_crit_<G_c>_mainVessel_<nH>
    -> (model, C, g_c (nan for Bohm and gyro-Bohm), main vessel neutral density [m^-3])
    """
    m = re.fullmatch(r'(bohm|gyrobohm)_([0-9.e+-]+)_mainVessel_([0-9.e+-]+)', simulationName)
    if m:
        return m.group(1), float(m.group(2)), np.nan, float(m.group(3))
    m = re.fullmatch(r'(critgrad|interchange)_([0-9.e+-]+)_crit_([0-9.e+-]+)_mainVessel_([0-9.e+-]+)', simulationName)
    return m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4))


def plot_model_scan(measuredData, timeToPlotSim, model, simulation_directory=simulation_directory,
                    metric=cm.normalized_mean_abs_error, saveplot=False, showPlot=True, thomson=False,
                    referenceRuns=(), modelLabel='', nHList=None):
    """
    Shine-through fraction, midplane density and D_ie profile of every run of one model ('bohm', 'gyrobohm',
    'critgrad' or 'interchange'), one
    column per main vessel density, and the steady state comparison of each run.
    thomson: also draw the Thomson and ELA densities (thomson_data.load_thomson(), 260710; ela_data.load_ela(),
    260709; both at R = |x|) on the density row, add a T_e row with both, and print the comparison of each run with them.
    referenceRuns: (simulationName, simulation_directory, label) of runs of other scans whose midplane density is
    drawn on the density row of every column, in black (line styles dashed, dash-dot, dotted).
    modelLabel: added to the title and to the file name (e.g. to tell scans of the same model apart).
    nHList: main vessel densities [m^-3] to plot (columns); default every one in the scan. A subset adds _nH<list> to the
    file name.

    Returns
    -------
    fig : matplotlib.figure.Figure
    comparisonDict : dict
        Output of reduced_model_vs_data.fraction_scan_comparisons().
    best : str
        Run with the lowest steady state comparison.
    """

    md = measuredData
    names = sorted([n for n in mo.find_simulation_names(simulation_directory) if parse_name(n)[0] == model],
                   key=lambda n: parse_name(n)[1:][::-1])
    if nHList is not None:
        names = [n for n in names if any(np.isclose(parse_name(n)[3], v, rtol=1e-3) for v in nHList)]
    if not names:
        raise RuntimeError(f'no finished {model} runs in {simulation_directory}')
    coeffs = sorted(set(parse_name(n)[1] for n in names))
    grads = sorted(set(parse_name(n)[2] for n in names if np.isfinite(parse_name(n)[2])))
    mvs = sorted(set(parse_name(n)[3] for n in names))

    comparisonDict = rmd.fraction_scan_comparisons(md, metric=metric, simulation_directory=simulation_directory,
                                                   simNameList=names)

    norm = mpl.colors.LogNorm(vmin=min(coeffs), vmax=max(coeffs))
    cmap = mpl.colormaps['viridis']
    # CritGrad, Interchange: g_c by line width (the bottom row uses the line style for the parts of D)
    linewidths = {g: lw for g, lw in zip(grads, [3, 1.2, 0.6])}

    nRows = 4 if thomson else 3
    with plt.rc_context({'font.size': 20}):     # the axis labels and titles
        fig, axs = plt.subplots(nRows, len(mvs), figsize=(8 * len(mvs) + 2, 17 if nRows == 3 else 22.5), sharex=True,
                                sharey='row', layout='constrained', height_ratios=(1.4,) + (1,) * (nRows - 1))
    axs = np.atleast_2d(axs).reshape(nRows, len(mvs))
    rowD = nRows - 1     # rows: SEE, density, (T_e), D

    b = md['impactParams']
    inner = np.abs(b) < 0.1
    metricName = cm.metric_name(metric)
    if thomson:
        ts, ela = thomson_data.load_thomson(), ela_data.load_ela(md['tExp'])
    print(f"\n{'run':38s} {'t [ms]':>7} {'12.2cm':>7} {'10.7cm':>7} {'inner':>7}  A ratio in/out   steady {metricName}"
          + (f"   Thomson n_e s, chi2_shape, T_e s | {rme.metricsHeader}" if thomson else ''))
    print(f"{'measured':38s} {'':>7} {md['measured'][np.argmax(b)]:7.3f} {md['measured'][np.argmin(np.abs(b - 0.107))]:7.3f} "
          f"{md['measured'][inner].mean():7.3f}")

    for name in names:
        _, coeff, grad, mv = parse_name(name)
        col = mvs.index(mv)
        data = comparisonDict[name]
        k = int(np.argmin(np.abs(data['simTimeArr'] - timeToPlotSim)))
        f = data['predicted'][k]
        color = cmap(norm(coeff))
        lw = linewidths.get(grad, 2)
        axs[0, col].plot(b, f, color=color, linewidth=lw, marker='s', ms=6)

        sim = stm.load_plasma_profiles(name, simulation_directory)
        axs[1, col].plot(sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=lw)
        axs[1, col].plot(-sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=lw)
        R, dTot, dAnom, dIe = mo.decompose_d(name, simulation_directory, k)
        for sign in (1, -1):
            axs[rowD, col].plot(sign * R, dTot, color=color, linewidth=lw, linestyle='solid')
            axs[rowD, col].plot(sign * R, dIe, color=color, linewidth=lw, linestyle='dashed')
            # D_anom is zero where the critical gradient is not exceeded: not drawn there (log scale)
            axs[rowD, col].plot(sign * R, np.where(dAnom > 0, dAnom, np.nan), color=color, linewidth=lw,
                             linestyle='dotted')
        axs[rowD, col].set_yscale('log')

        ratio = np.log(f) / np.log(md['measured'])
        steady = data['steadyMean'] if data['tSimSteady'] < data['simTimeArr'][-1] else np.nan
        tsText = ''
        if thomson:
            tm = rmt.thomson_metrics(mo.simulated_profiles(name, simulation_directory, data['simTimeArr'][k]), ts)
            tsText = f"   {tm['ne']['scale']:5.2f} {tm['ne']['chi2Shape']:5.2f} {tm['Te']['scale']:5.2f}"
            simEla = rme.simulated_ela(name, simulation_directory, data['simTimeArr'][k])
            tsText += ' | ' + rme.metrics_text(simEla, ela)
            for sign in (1, -1):
                axs[2, col].plot(sign * simEla['R'], simEla['Te'], color=color, linewidth=lw)
        print(f"{name:38s} {data['simTimeArr'][k]*1e3:7.2f} {f[np.argmax(b)]:7.3f} {f[np.argmin(np.abs(b - 0.107))]:7.3f} "
              f"{f[inner].mean():7.3f}  {ratio[inner].mean():5.2f} {ratio[~inner].mean():5.2f}      {steady:.3f}"
              f" (steady from {data['tSimSteady']*1e3:.2f} ms)" + tsText)

    steadyMeans = {n: d['steadyMean'] for n, d in comparisonDict.items()
                   if d['tSimSteady'] < d['simTimeArr'][-1] and np.isfinite(d['steadyMean'])}
    best = min(steadyMeans, key=steadyMeans.get) if steadyMeans else None
    print(f'Best steady state match of {model} ({metricName}): {best}')

    a0 = stm.load_plasma_profiles(names[0], simulation_directory)['a0']
    refStyles = ('dashed', 'dashdot', 'dotted')
    for col, mv in enumerate(mvs):
        for (refName, refDir, refLabel), ls in zip(referenceRuns, refStyles):
            ref = stm.load_plasma_profiles(refName, refDir)
            kRef = int(np.argmin(np.abs(np.asarray(ref['t']) - timeToPlotSim)))
            for sign in (1, -1):
                axs[1, col].plot(sign * ref['R'], ref['ni_z'][kRef][:, 0], color='k', linewidth=3, linestyle=ls,
                                 label=refLabel if sign == 1 else None)
                if thomson:
                    refSim = mo.simulated_profiles(refName, refDir, timeToPlotSim)
                    axs[2, col].plot(sign * refSim['R'], refSim['Te'], color='k', linewidth=3, linestyle=ls)
        if thomson:
            plotting.plot_measured_density(axs[1, col], ts, ela)
            plotting.plot_measured_temperature(axs[2, col], ts, ela)
            axs[2, col].legend(loc='upper left', fontsize=12)
        if thomson or referenceRuns:
            axs[1, col].legend(loc='upper center', fontsize=12)
        ax = axs[0, col]
        plotting.plot_measured_fraction(ax, md)
        ax.set_ylim(0, 1)
        ax.set_title(r'n$_{H,wall}$ = ' + f'{mv:.3g}'.replace('e+', 'e') + r' m$^{-3}$')
        axs[1, col].set_ylim(0, None)
        axs[-1, col].set_xlabel('Radius / impact parameter [m]')
        for a in axs[:, col]:
            plotting.plot_limiter_radius(a, a0)
    axs[0, 0].set_ylabel('Shine-thru fraction')
    axs[1, 0].set_ylabel(r'Midplane n$_i$ [m$^{-3}$]')
    if thomson:
        axs[2, 0].set_ylabel(r'Midplane T$_e$ [eV]')
    anomLabel = {'bohm': r'D$_{Bohm}$', 'gyrobohm': r'D$_{gyro-Bohm}$', 'critgrad': r'D$_{crit}$',
                 'interchange': r'D$_{int}$'}[model]
    axs[rowD, 0].set_ylabel(r'D$_{ie}$ + ' + anomLabel + r' [m$^2$/s]')
    axs[0, 0].legend(loc='upper center', fontsize=12)
    dHandles = [mpl.lines.Line2D([], [], color='grey', linestyle=ls, linewidth=2, label=lab)
                for ls, lab in (('solid', r'D$_{ie}$ + ' + anomLabel), ('dashed', r'D$_{ie}$'), ('dotted', anomLabel))]
    axs[rowD, -1].legend(handles=dHandles, loc='lower center', fontsize=12)
    if model == 'critgrad':
        handles = [mpl.lines.Line2D([], [], color='grey', linewidth=lw, label=f'$a_0/L_n$ critical = {g:g}')
                   for g, lw in linewidths.items()]
        axs[0, -1].legend(handles=handles, loc='upper center', fontsize=14)
        modelTitle = (r'Critical gradient: D$_{anom}$ = C T$_e$/(16 e B$_0$) max(0, $a_0/L_n$ - crit.), '
                      r'on D$_{ie}$ $\times$ 100')
    elif model == 'interchange':
        handles = [mpl.lines.Line2D([], [], color='grey', linewidth=lw, label=f'$G_c$ = {g:g}')
                   for g, lw in linewidths.items()]
        axs[0, -1].legend(handles=handles, loc='upper center', fontsize=14)
        modelTitle = (r'Interchange: D$_{anom}$ = C T$_e$/(16 e B$_0$) max(0, G - G$_c$), '
                      r'G = -d ln p/d ln r, p = n(T$_i$ + T$_e$); on classical D$_{ie}$')
    elif model == 'gyrobohm':
        modelTitle = (r'Gyro-Bohm: D$_{anom}$ = C T$_e$/(16 e B$_0$) $\rho_s/a_0$, $\rho_s = \sqrt{m_i T_e}/(e B_0)$, '
                      r'on classical D$_{ie}$')
    else:
        modelTitle = r'Bohm: D$_{anom}$ = C T$_e$/(16 e B$_0$), on classical D$_{ie}$'
    if modelLabel:
        modelTitle = f'{modelTitle}\n{modelLabel}'
    fig.suptitle(f'{modelTitle}\nADAS stopping, E, E/2, E/3, {mo.zeff_label(names[0], simulation_directory)}; '
                 f'simulation {timeToPlotSim*1e3:.2f} ms')

    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs.ravel().tolist(), label='C')

    if saveplot:
        tag = '_' + re.sub(r'[^A-Za-z0-9.]+', '_', modelLabel).strip('_') if modelLabel else ''
        if nHList is not None:
            tag += '_nH' + '_'.join(f'{v:.3g}'.replace('e+', 'e') for v in nHList)
        saveName = (f"{md['saveStem']}_{mo.scan_name(simulation_directory)}_{model}{tag}_shinethru_fraction"
                    f"_sim{timeToPlotSim*1e3:.2f}ms_exp{md['tExp']*1e3:.2f}ms.png")
        plotting.save_figure(fig, saveName, dpi=200 if thomson else 300)

    if showPlot:
        plt.show()

    return fig, comparisonDict, best


def plot_bohm_gyrobohm(measuredData, timeToPlotSim, nH=2.5e18, bohmDirectory=None, gyroBohmDirectory=None,
                       metric=cm.normalized_mean_abs_error, saveplot=False, showPlot=True):
    """
    Bohm (left) and gyro-Bohm (right) at one main vessel neutral density, coloured on one log scale by the
    Bohm-equivalent coefficient (bohm_equivalent_coefficient(): C for Bohm, C rho_s/a0 on axis for gyro-Bohm), so that
    the same colour is the same D on axis. Rows as plot_model_scan() with thomson=True.

    Returns
    -------
    fig : matplotlib.figure.Figure
    rows : list of dict
        Per run: 'model', 'name', 'C', 'Ceff', 'Ain', 'Aout', 'steady', 'Daxis', 'Da0'.
    """

    md = measuredData
    base = simulation_directory.replace('anomalous_transport_scan/', '')
    dirs = {'bohm': bohmDirectory or base + 'bohm_mv_scan/', 'gyrobohm': gyroBohmDirectory or base + 'gyrobohm_scan/'}
    titles = {'bohm': r'Bohm: D$_{Bohm}$ = C T$_e$/(16 e B$_0$)',
              'gyrobohm': r'Gyro-Bohm: D$_{gyro-Bohm}$ = C T$_e$/(16 e B$_0$) $\rho_s/a_0$'}
    anomLabel = {'bohm': r'D$_{Bohm}$', 'gyrobohm': r'D$_{gyro-Bohm}$'}

    b = md['impactParams']
    inner = np.abs(b) < 0.1
    runs = []
    for model, d in dirs.items():
        names = [n for n in mo.find_simulation_names(d)
                 if parse_name(n)[0] == model and np.isclose(parse_name(n)[3], nH)]
        comp = rmd.fraction_scan_comparisons(md, metric=metric, simulation_directory=d, simNameList=names)
        for n in names:
            data = comp[n]
            k = int(np.argmin(np.abs(data['simTimeArr'] - timeToPlotSim)))
            runs.append({'model': model, 'name': n, 'dir': d, 'k': k, 'data': data, 'C': parse_name(n)[1],
                         'Ceff': mo.bohm_equivalent_coefficient(n, d, k)})

    ceff = [r['Ceff'] for r in runs]
    norm = mpl.colors.LogNorm(vmin=min(ceff), vmax=max(ceff))
    cmap = mpl.colormaps['viridis']
    fig, axs = plt.subplots(4, 2, figsize=(20, 25), sharex=True, sharey='row', layout='constrained',
                            height_ratios=(1.4, 1, 1, 1))
    ts, ela = thomson_data.load_thomson(), ela_data.load_ela(md['tExp'])
    lw = 4      # profile lines (density and D rows)

    print(f"\n{'run':34s} {'C':>6} {'C_eff':>6} {'A in':>5} {'A out':>5} {'steady':>7} {'D axis':>7} {'D a0':>6}   {rme.metricsHeader}")
    rows = []
    for r in sorted(runs, key=lambda r: (r['model'], r['Ceff'])):
        col = 0 if r['model'] == 'bohm' else 1
        data, k, color = r['data'], r['k'], cmap(norm(r['Ceff']))
        f = data['predicted'][k]
        axs[0, col].plot(b, f, color=color, linewidth=2, marker='s', ms=6)
        sim = stm.load_plasma_profiles(r['name'], r['dir'])
        R, dTot, dAnom, dIe = mo.decompose_d(r['name'], r['dir'], k)
        simEla = rme.simulated_ela(r['name'], r['dir'], data['simTimeArr'][k])
        for sign in (1, -1):
            axs[1, col].plot(sign * sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=lw)
            axs[2, col].plot(sign * simEla['R'], simEla['Te'], color=color, linewidth=lw)
            axs[3, col].plot(sign * R, dTot, color=color, linewidth=lw, linestyle='solid')
            axs[3, col].plot(sign * R, dIe, color=color, linewidth=lw, linestyle='dashed')
            axs[3, col].plot(sign * R, dAnom, color=color, linewidth=lw, linestyle='dotted')
        ratio = np.log(f) / np.log(md['measured'])
        steady = data['steadyMean'] if data['tSimSteady'] < data['simTimeArr'][-1] else np.nan
        a0 = sim['a0']
        row = {'model': r['model'], 'name': r['name'], 'C': r['C'], 'Ceff': r['Ceff'], 'Ain': ratio[inner].mean(),
               'Aout': ratio[~inner].mean(), 'steady': steady, 'Daxis': dTot[0], 'Da0': np.interp(a0, R, dTot)}
        rows.append(row)
        print(f"{r['name']:34s} {r['C']:6g} {r['Ceff']:6.2f} {row['Ain']:5.2f} {row['Aout']:5.2f} {steady:7.3f} "
              f"{row['Daxis']:7.1f} {row['Da0']:6.1f}   {rme.metrics_text(simEla, ela)}")

    a0 = stm.load_plasma_profiles(runs[0]['name'], runs[0]['dir'])['a0']
    for col, model in enumerate(dirs):
        plotting.plot_measured_density(axs[1, col], ts, ela)
        plotting.plot_measured_temperature(axs[2, col], ts, ela)
        ax = axs[0, col]
        plotting.plot_measured_fraction(ax, md)
        ax.set_ylim(0, 1)
        ax.set_title(titles[model])
        axs[1, col].set_ylim(0, None)
        axs[3, col].set_yscale('log')
        axs[-1, col].set_xlabel('Radius / impact parameter [m]')
        axs[3, col].set_ylabel(r'D$_{ie}$ + ' + anomLabel[model] + r' [m$^2$/s]')
        axs[3, col].legend(handles=[mpl.lines.Line2D([], [], color='grey', linestyle=ls, linewidth=lw, label=lab)
                                    for ls, lab in (('solid', r'D$_{ie}$ + ' + anomLabel[model]),
                                                    ('dashed', r'D$_{ie}$'), ('dotted', anomLabel[model]))],
                           loc='center', fontsize=20, handlelength=3)
        for a in axs[:, col]:
            plotting.plot_limiter_radius(a, a0)
    axs[3, 1].yaxis.set_tick_params(labelleft=True)
    axs[0, 0].set_ylabel('Shine-thru fraction')
    axs[1, 0].set_ylabel(r'Midplane density [m$^{-3}$]')
    axs[2, 0].set_ylabel(r'Midplane T$_e$ [eV]')
    axs[2, 0].legend(loc='upper left', fontsize=12)
    axs[1, 0].plot([], [], color='grey', linewidth=lw, label=r'Model n$_e$ = n$_i$')
    axs[1, 0].legend(loc='upper left', fontsize=14)
    axs[0, 0].legend(loc='lower center', fontsize=15)
    for ax in axs.flat:
        ax.tick_params(labelsize=24)
        ax.xaxis.label.set_size(28)
        ax.yaxis.label.set_size(28)
        ax.title.set_size(28)
        ax.yaxis.get_offset_text().set_size(24)
    fig.suptitle(r'Bohm vs gyro-Bohm at the same Bohm-equivalent coefficient, n$_{H,wall}$ = '
                 + f'{nH:.2g}'.replace('e+', 'e') + r' m$^{-3}$, on classical D$_{ie}$' + '\nADAS stopping, E, E/2, E/3, '
                 f'{mo.zeff_label(runs[0]["name"], runs[0]["dir"])}; simulation {timeToPlotSim*1e3:.2f} ms',
                 fontsize=26)
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs.ravel().tolist(),
                        label=r'Bohm-equivalent C on axis (Bohm: C; gyro-Bohm: C $\rho_s/a_0$)')
    ticks = [t for t in (1, 2, 4, 8, 16) if norm.vmin <= t <= norm.vmax]
    cbar.set_ticks(ticks, labels=[f'{t:g}' for t in ticks])
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(labelsize=24)
    cbar.ax.yaxis.label.set_size(26)

    if saveplot:
        saveName = (f"{md['saveStem']}_bohm_vs_gyrobohm_mainVessel_{nH:.2g}".replace('e+', 'e')
                    + f"_shinethru_fraction_sim{timeToPlotSim*1e3:.2f}ms_exp{md['tExp']*1e3:.2f}ms.png")
        plotting.save_figure(fig, saveName, dpi=200)

    if showPlot:
        plt.show()

    return fig, rows


if __name__ == "__main__":

    plt.rcParams.update({'font.size': 18})

    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    measuredMean = see_data.mean_27_shots()

    # Figures of the notes: with the Thomson and ELA densities and T_e
    base = simulation_directory.replace('anomalous_transport_scan/', '')
    extra = {'saveplot': True, 'thomson': True}
    refs = [('bohm_4_mainVessel_2.5e18', base + 'bohm_mv_scan/', 'Bohm C = 4, 2.5e18 (SEE best Bohm)')]

    figures = {
        'critgrad': lambda: plot_model_scan(measuredMean, timeToPlotSim, 'critgrad', **extra),
        # Bohm at lower nH_at_wall and higher C
        'bohm': lambda: plot_model_scan(measuredMean, timeToPlotSim, 'bohm', simulation_directory=base + 'bohm_mv_scan/',
                                        **extra),
        'gyrobohm': lambda: plot_model_scan(measuredMean, timeToPlotSim, 'gyrobohm',
                                            simulation_directory=base + 'gyrobohm_scan/', **extra),
        # Bohm against gyro-Bohm at the same Bohm-equivalent coefficient
        'bohm_vs_gyrobohm': lambda: plot_bohm_gyrobohm(measuredMean, timeToPlotSim, nH=2.5e18, saveplot=True),
        # Interchange threshold model: everywhere with the local G, and in the core only with the averaged G
        'interchange': lambda: plot_model_scan(measuredMean, timeToPlotSim, 'interchange', modelLabel='local G',
                                               simulation_directory=base + 'interchange_scan/', referenceRuns=refs,
                                               **extra),
        'interchange_core': lambda: plot_model_scan(measuredMean, 2.4e-3, 'interchange',
                                                    modelLabel='G averaged over w = 4 cm, none outside a0',
                                                    simulation_directory=base + 'interchange_core_scan/',
                                                    referenceRuns=refs, nHList=[1.75e18, 2.5e18], **extra),
    }
    # All of them, or those named on the command line
    for name in sys.argv[1:] or figures:
        figures[name]()
