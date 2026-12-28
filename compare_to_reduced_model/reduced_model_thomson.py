"""
This script compares the midplane electron density and temperature of reduced mirror model simulations with Thomson
scattering, as an independent check on the runs that match the SEE shine-through.

Thomson data: the shot-series average of integrated_data_analysis (config.thomsonDataPath, loaded by
integrated_data_analysis/thomson.py): 37 shots 260710019-260710058, laser at 7.83 ms, points at R = |x| along the
midplane chord. It is from the day after the SEE ensemble (2026-07-09, 27 shots, 6.45 ms) at the same nominal
conditions; the Thomson average of 2026-07-09 is not used (the experimental team flagged it as bad). The per-point
bars are the shot-to-shot standard error; the absolute n_e calibration (Rayleigh) has a further correlated 6.7 % scale
error that is not in them.

Per run, at one simulated time, the simulated n_e and T_e are interpolated to the Thomson radii and compared by
    level  s   = sum(m d / sigma^2) / sum(m^2 / sigma^2)     best-fit scale of the model onto the data (data ~ s m)
    shape  chi2_shape = mean(((s m - d) / sigma)^2)           reduced chi^2 after that scale
    chi2       = mean(((m - d) / sigma)^2)                     reduced chi^2 as simulated
so that, as for the SEE (-ln f), the level and the shape of the profile are judged separately.

Two outputs:
    1. plot_thomson_comparison(): the profiles of a few runs against the Thomson points.
    2. scan_table(): the Thomson metrics of every run of the scans that were fitted to the SEE, next to the SEE steady
       state comparison (reduced_model_vs_data.fraction_scan_comparisons(), NMAE of -ln f), and a plot of one
       against the other.
"""

import os
import sys

import numpy as np
import h5py
import matplotlib.pyplot as plt

import reduced_model_vs_data as rmd
import reduced_model_shinethru_fraction as rsf

integratedDataAnalysisDir = '/home/sanwalka/integrated_data_analysis'
if integratedDataAnalysisDir not in sys.path:
    sys.path.append(integratedDataAnalysisDir)
from thomson import load_thomson_density, load_thomson_temperature  # noqa: E402

plt.rcParams.update({'font.size': 18})

scansDir = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/'


def load_thomson():
    """
    Thomson n_e and T_e of config.thomsonDataPath (module docstring).

    Returns
    -------
    ts : dict
        'ne': (R [m], n_e [m^-3], sigma [m^-3]), 'Te': (R [m], T_e [eV], sigma [eV]), 't' [s].
    """

    rN, ne, neSig, t = load_thomson_density()
    rT, te, teSig, _ = load_thomson_temperature()
    return {'ne': (rN, ne, neSig), 'Te': (rT, te, teSig), 't': t}


def simulated_profiles(simulationName, simulation_directory, timeToPlot):
    """
    Midplane n_e [m^-3] and T_e [eV] of a run at the time closest to timeToPlot.

    Returns
    -------
    sim : dict
        'R' [m], 'ne', 'Te', 'a0' [m], 'a_edge' [m], 't' [s].
    """

    with h5py.File(rmd.simulation_output_path(simulationName, simulation_directory), 'r') as f:
        t = f['t'][:]
        k = int(np.argmin(np.abs(t - timeToPlot)))
        return {'R': f['R'][:], 'ne': f['ne'][k], 'Te': f['Te'][k] * 1e3, 'a0': float(f.attrs['a0']),
                'a_edge': float(f.attrs['a_edge']), 't': t[k]}


def profile_metrics(rModel, model, rData, data, sigma):
    """
    Level, shape and as-simulated comparison of a model profile with data (module docstring).

    Returns
    -------
    metrics : dict
        'scale' (s, data ~ s model), 'chi2Shape', 'chi2'.
    """

    m = np.interp(rData, rModel, model)
    w = 1 / sigma**2
    scale = np.sum(w * m * data) / np.sum(w * m**2)
    return {'scale': scale, 'chi2Shape': np.mean(((scale * m - data) / sigma)**2),
            'chi2': np.mean(((m - data) / sigma)**2)}


def thomson_metrics(sim, ts):
    """profile_metrics() of n_e and T_e of simulated_profiles() against load_thomson(), keyed 'ne' and 'Te'."""

    return {key: profile_metrics(sim['R'], sim[key], *ts[key]) for key in ('ne', 'Te')}


def plot_thomson_comparison(cases, ts=None, saveName=None, showPlot=True):
    """
    Midplane n_e and T_e of each case against the Thomson points, with the metrics of each printed.

    Parameters
    ----------
    cases : list of dict
        'label', 'simulationName', 'simulation_directory', 'timeToPlot' [s].
    ts : dict
        From load_thomson(). Default is None, which loads it.
    saveName : str
        File name in rmd.plotDir. Default is None, which does not save.
    showPlot : bool
        Show the plot.

    Returns
    -------
    fig : matplotlib.figure.Figure
    results : list of dict
        Per case: 'label', 'sim', 'metrics'.
    """

    if ts is None:
        ts = load_thomson()

    fig, (axN, axT) = plt.subplots(1, 2, figsize=(22, 8.5), layout='constrained')

    print(f"\n{'case':50s} {'n_e level':>9} {'shape chi2':>10} {'chi2':>8}   {'T_e level':>9} {'shape chi2':>10} "
          f"{'chi2':>8}")
    results = []
    for i, case in enumerate(cases):
        sim = simulated_profiles(case['simulationName'], case['simulation_directory'], case['timeToPlot'])
        met = thomson_metrics(sim, ts)
        results.append({'label': case['label'], 'sim': sim, 'metrics': met})
        print(f"{case['label']:50s} {met['ne']['scale']:9.2f} {met['ne']['chi2Shape']:10.2f} {met['ne']['chi2']:8.2f}"
              f"   {met['Te']['scale']:9.2f} {met['Te']['chi2Shape']:10.2f} {met['Te']['chi2']:8.2f}")

        label = f"{case['label']} ({sim['t']*1e3:.2f} ms)"
        axN.plot(sim['R'], sim['ne'], color=f'C{i}', linewidth=3, label=label)
        axT.plot(sim['R'], sim['Te'], color=f'C{i}', linewidth=3, label=label)

    tsLabel = f"Thomson, mean of 37 shots 260710019-058, {ts['t']*1e3:.2f} ms"
    for ax, key in ((axN, 'ne'), (axT, 'Te')):
        r, y, s = ts[key]
        ax.errorbar(r, y, yerr=s, color='k', fmt='o', ms=10, elinewidth=3, label=tsLabel)
        sim = results[0]['sim']
        ax.axvline(sim['a0'], color='grey', linestyle='dashed')
        ax.set_xlim(0, 1.02 * sim['a_edge'])
        ax.set_ylim(0, None)
        ax.set_xlabel('Midplane radius [m]')
    axN.set_ylabel(r'n$_e$ [m$^{-3}$]')
    axT.set_ylabel(r'T$_e$ [eV]')
    axN.legend(fontsize=12, loc='upper left')
    axT.set_title('Dashed: limiter surface a$_0$', loc='right', fontsize=14)

    if saveName is not None:
        os.makedirs(rmd.plotDir, exist_ok=True)
        savePath = os.path.join(rmd.plotDir, saveName)
        fig.savefig(savePath, dpi=300)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, results


def scan_table(measuredData, scans, timeToPlot=0.6e-3, ts=None, saveName=None, showPlot=True):
    """
    Thomson metrics of every finished run of the given scans, next to its SEE steady state comparison, printed in
    order of the SEE comparison, and the Thomson n_e level and shape against the SEE comparison.

    Parameters
    ----------
    measuredData : dict
        Measured SEE ensemble, from rsf.average_measured_at_time().
    scans : list of str
        Scan directory names under scansDir.
    timeToPlot : float
        Simulated time of the Thomson comparison. [s]
    ts : dict
        From load_thomson(). Default is None, which loads it.
    saveName : str
        File name in rmd.plotDir. Default is None, which does not save.
    showPlot : bool
        Show the plot.

    Returns
    -------
    rows : list of dict
        One per run name (the first scan that has it): 'scan', 'name', 'see' (steady SEE NMAE, nan if not steady), 'metrics' (thomson_metrics()).
    """

    if ts is None:
        ts = load_thomson()

    rows = []
    for scan in scans:
        simDir = scansDir + scan + '/'
        comp = rmd.fraction_scan_comparisons(measuredData, simulation_directory=simDir)
        for name, data in comp.items():
            # a run linked into a later scan (bohm_mv_scan/bohm_2_mainVessel_3e18) is counted once
            if any(r['name'] == name for r in rows):
                continue
            steady = data['steadyMean'] if data['tSimSteady'] < data['simTimeArr'][-1] else np.nan
            sim = simulated_profiles(name, simDir, timeToPlot)
            rows.append({'scan': scan, 'name': name, 'see': steady, 'metrics': thomson_metrics(sim, ts)})

    rows.sort(key=lambda r: (np.isnan(r['see']), r['see']))
    print(f"\n{'scan':26s} {'run':38s} {'SEE NMAE':>8}  {'n_e level':>9} {'shape chi2':>10} {'chi2':>7}  "
          f"{'T_e level':>9} {'shape chi2':>10}")
    for r in rows:
        mN, mT = r['metrics']['ne'], r['metrics']['Te']
        print(f"{r['scan']:26s} {r['name']:38s} {r['see']:8.3f}  {mN['scale']:9.2f} {mN['chi2Shape']:10.2f} "
              f"{mN['chi2']:7.2f}  {mT['scale']:9.2f} {mT['chi2Shape']:10.2f}")

    fig, (axL, axS) = plt.subplots(1, 2, figsize=(20, 8), layout='constrained')
    markers = ['o', 's', '^', 'D', 'v']
    for j, scan in enumerate(scans):
        sel = [r for r in rows if r['scan'] == scan]
        see = [r['see'] for r in sel]
        axL.plot(see, [r['metrics']['ne']['scale'] for r in sel], markers[j % len(markers)], color=f'C{j}', ms=12,
                 label=scan)
        axS.plot(see, [r['metrics']['ne']['chi2Shape'] for r in sel], markers[j % len(markers)], color=f'C{j}',
                 ms=12, label=scan)
    axL.axhline(1, color='grey', linestyle='dashed')
    axL.set_ylabel(r'Thomson n$_e$ / model n$_e$ (best-fit scale)')
    axS.set_ylabel(r'Thomson n$_e$ shape $\chi^2_{red}$ (after scaling)')
    for ax in (axL, axS):
        ax.set_xlabel('SEE steady state NMAE of -ln f')
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
    axL.legend(fontsize=14)
    fig.suptitle(f'Thomson (37 shots 260710019-058, {ts["t"]*1e3:.2f} ms) against the SEE fit; simulation '
                 f'{timeToPlot*1e3:.2f} ms')

    if saveName is not None:
        os.makedirs(rmd.plotDir, exist_ok=True)
        savePath = os.path.join(rmd.plotDir, saveName)
        fig.savefig(savePath, dpi=300)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return rows


if __name__ == "__main__":

    ts = load_thomson()

    cases = [{'label': 'Drr_ie_coeff_100 (reference)', 'simulationName': 'Drr_ie_coeff_100',
              'simulation_directory': scansDir + 'radial_transport_scan_drr_none/', 'timeToPlot': 0.6e-3},
             {'label': 'coarse mainVessel_2e18_gasBox_1e15', 'simulationName': 'mainVessel_2e18_gasBox_1e15',
              'simulation_directory': scansDir + 'coarse_dens_scan/', 'timeToPlot': 0.8e-3},
             {'label': 'D_ie edge 1000, main vessel 3e18', 'simulationName': 'edge_1000_mainVessel_3e18',
              'simulation_directory': scansDir + 'drr_ie_edge_mv_scan/', 'timeToPlot': 0.6e-3},
             {'label': 'Critical gradient C = 30, 0.5, main vessel 3e18',
              'simulationName': 'critgrad_30_crit_0.5_mainVessel_3e18',
              'simulation_directory': scansDir + 'anomalous_transport_scan/', 'timeToPlot': 0.6e-3},
             {'label': 'Bohm C = 4, main vessel 2.5e18', 'simulationName': 'bohm_4_mainVessel_2.5e18',
              'simulation_directory': scansDir + 'bohm_mv_scan/', 'timeToPlot': 0.6e-3}]

    plot_thomson_comparison(cases, ts=ts, saveName='thomson_260710_vs_reduced_model.png')

    # The scans fitted to the SEE mean of the 27 plasma shots of 2026-07-09 at 6.45 ms
    shotList = (list(range(260709060, 260709069)) + list(range(260709070, 260709079))
                + list(range(260709080, 260709089)))
    measuredMean = rsf.average_measured_at_time(shotList, 6.45e-3, detectorsToDrop=[9, 13, 15],
                                                checkDetectors=(16, 17, 18, 19, 20))
    scan_table(measuredMean, ['drr_ie_edge_mv_scan', 'anomalous_transport_scan', 'bohm_mv_scan'], ts=ts,
               saveName='thomson_260710_vs_see_fit_scans.png')
