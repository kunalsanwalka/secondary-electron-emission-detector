"""
This script compares the reduced mirror model scan of the energy of the wall neutrals with the SEE shine-through, the
H-alpha profile and Thomson scattering.

The scan is in reduced_mirror_model/kn1dc_energy_scan/: the temperature of the Maxwellian neutral flux from the wall of
the KN1DC runs, TH_at_wall = 1.75 (reference), 3, 5, 10, 20 eV, against the main vessel neutral density nH_at_wall =
1e18-5e18 m^-3, with the transport of the reference (uniform D_ie multiplier 100). Faster neutrals get further in before
they are ionized, so this tests how much of the model's hollow edge density peak is fueling rather than transport.

One figure, one column per main vessel density: the shine-through fraction of each run at one simulated time against
the mean of the 27 plasma shots of 2026-07-09 at 6.45 ms (top; forward model of helpers/shinethru_model.py, the
Z_eff of the run as carbon), its midplane ion density (middle) and its atomic neutral density (bottom), colored by
TH_at_wall. Printed per run: the SEE comparison (A ratio inner/outer, steady state NMAE of -ln f), the Thomson n_e level
and shape (reduced_model_thomson.py) and the H-alpha shape error (reduced_model_halpha.py, cos^3 etendue included).
"""

import os
import re
import sys

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, model_output as mo, plotting, shinethru_model as stm
from experiment import ela_data, see_data, thomson_data
from compare import reduced_model_ela as rme, reduced_model_halpha as rmh, reduced_model_thomson as rmt, reduced_model_vs_data as rmd

simulation_directory = paths.scan_dir('kn1dc_energy_scan')


def parse_name(simulationName):
    """TH_<T>eV_mainVessel_<nH> -> (TH_at_wall [eV], main vessel neutral density [m^-3])"""
    m = re.fullmatch(r'TH_([0-9.]+)eV_mainVessel_([0-9.e+-]+)', simulationName)
    return float(m.group(1)), float(m.group(2))


def plot_scan(measuredData, timeToPlotSim, halphaMeas=None, ts=None, simulation_directory=simulation_directory,
              saveplot=False, showPlot=True):
    """
    Shine-through fraction, midplane ion density and atomic neutral density of every run, one column per main vessel
    density, with the SEE, Thomson and H-alpha comparison of each run printed.

    Parameters
    ----------
    measuredData : dict
        SEE ensemble, from see_data.average_measured_at_time().
    timeToPlotSim : float
        Simulated time. [s]
    halphaMeas : dict
        Measured H-alpha profile, from rmh.measured_profile(). Default is None, which skips the H-alpha.
    ts : dict
        Thomson data (n_e drawn on the density and T_e rows at R = |x|, with the ELA data), from rmt.load_thomson(). Default is None, which loads it.

    Returns
    -------
    fig : matplotlib.figure.Figure
    rows : list of dict
        Per run: 'name', 'TH', 'nH', 'Ain', 'Aout' (A ratios), 'see' (steady NMAE), 'thomson' (rmt.thomson_metrics()),
        'halpha' (shape error, nan without halphaMeas).
    """

    md = measuredData
    if ts is None:
        ts = thomson_data.load_thomson()
    ela = ela_data.load_ela(md['tExp'])
    names = sorted(mo.find_simulation_names(simulation_directory), key=lambda n: parse_name(n)[::-1])
    ths = sorted(set(parse_name(n)[0] for n in names))
    mvs = sorted(set(parse_name(n)[1] for n in names))

    comparisonDict = rmd.fraction_scan_comparisons(md, simulation_directory=simulation_directory, simNameList=names)

    norm = mpl.colors.LogNorm(vmin=min(ths), vmax=max(ths))
    cmap = mpl.colormaps['viridis']

    fig, axs = plt.subplots(4, len(mvs), figsize=(8 * len(mvs) + 2, 22.5), sharex=True, sharey='row', layout='constrained',
                            height_ratios=(1.4, 1, 1, 1))
    axs = np.atleast_2d(axs).reshape(4, len(mvs))

    b = md['impactParams']
    inner = np.abs(b) < 0.1
    rows = []
    for name in names:
        th, mv = parse_name(name)
        col = mvs.index(mv)
        data = comparisonDict[name]
        k = int(np.argmin(np.abs(data['simTimeArr'] - timeToPlotSim)))
        f = data['predicted'][k]
        color = cmap(norm(th))
        axs[0, col].plot(b, f, color=color, linewidth=2, marker='s', ms=6)

        sim = stm.load_plasma_profiles(name, simulation_directory)
        with h5py.File(mo.simulation_output_path(name, simulation_directory), 'r') as h:
            nH = h['nH'][k]
        simEla = rme.simulated_ela(name, simulation_directory, data['simTimeArr'][k])
        for sign in (1, -1):
            axs[1, col].plot(sign * sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=2)
            axs[2, col].plot(sign * simEla['R'], simEla['Te'], color=color, linewidth=2)
            axs[3, col].plot(sign * sim['R'], nH, color=color, linewidth=2)

        ratio = np.log(f) / np.log(md['measured'])
        steady = data['steadyMean'] if data['tSimSteady'] < data['simTimeArr'][-1] else np.nan
        profiles = mo.simulated_profiles(name, simulation_directory, data['simTimeArr'][k])
        halphaErr = np.nan
        if halphaMeas is not None:
            em = rmh.simulated_emissivity(name, simulation_directory, data['simTimeArr'][k])
            halphaErr = rmh.shape_error(halphaMeas, rmh.synthetic_signal(em, halphaMeas['impactParams']))
        rows.append({'name': name, 'TH': th, 'nH': mv, 'Ain': ratio[inner].mean(), 'Aout': ratio[~inner].mean(),
                     'see': steady, 'thomson': rmt.thomson_metrics(profiles, ts), 'halpha': halphaErr,
                     'tSteady': data['tSimSteady'], 'ela': rme.metrics_text(simEla, ela)})

    print(f"\n{'run':28s} {'A in':>5} {'A out':>5} {'out/in':>6} {'SEE NMAE':>8}  {'TS n_e s':>8} {'shape':>6}  "
          f"{'TS T_e s':>8}  {'H-alpha':>7}   {rme.metricsHeader}")
    for r in rows:
        tN, tT = r['thomson']['ne'], r['thomson']['Te']
        print(f"{r['name']:28s} {r['Ain']:5.2f} {r['Aout']:5.2f} {r['Aout'] / r['Ain']:6.2f} {r['see']:8.3f}  "
              f"{tN['scale']:8.2f} {tN['chi2Shape']:6.2f}  {tT['scale']:8.2f}  {r['halpha']:7.3f}"
              f"   (steady from {r['tSteady']*1e3:.2f} ms)   {r['ela']}")
    finite = [r for r in rows if np.isfinite(r['see'])]
    if finite:
        print(f"Best steady state SEE match: {min(finite, key=lambda r: r['see'])['name']}")

    a0 = stm.load_plasma_profiles(names[0], simulation_directory)['a0']
    for col, mv in enumerate(mvs):
        ax = axs[0, col]
        plotting.plot_measured_fraction(ax, md)
        ax.set_ylim(0, 1)
        ax.set_title(r'n$_{H,wall}$ = ' + f'{mv:.2g}'.replace('e+', 'e') + r' m$^{-3}$')
        axs[1, col].set_ylim(0, None)
        axs[3, col].set_yscale('log')
        axs[-1, col].set_xlabel('Radius / impact parameter [m]')
        plotting.plot_measured_density(axs[1, col], ts, ela)
        plotting.plot_measured_temperature(axs[2, col], ts, ela)
        for a in axs[:, col]:
            plotting.plot_limiter_radius(a, a0)
    axs[0, 0].set_ylabel('Shine-thru fraction')
    axs[1, 0].set_ylabel(r'Midplane n$_i$ [m$^{-3}$]')
    axs[1, 0].legend(loc='upper left', fontsize=12)
    axs[2, 0].set_ylabel(r'Midplane T$_e$ [eV]')
    axs[2, 0].legend(loc='upper left', fontsize=12)
    axs[3, 0].set_ylabel(r'Atomic neutral density n$_H$ [m$^{-3}$]')
    axs[0, 0].legend(loc='upper center', fontsize=12)
    fig.suptitle(r'Wall neutral temperature TH$_{wall}$, on D$_{ie}$ $\times$ 100' + '\nADAS stopping, E, E/2, E/3, '
                 f'{mo.zeff_label(names[0], simulation_directory)}; simulation {timeToPlotSim*1e3:.2f} ms')
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs.ravel().tolist(), label=r'TH$_{wall}$ [eV]')

    if saveplot:
        saveName = (f"{md['saveStem']}_{mo.scan_name(simulation_directory)}_shinethru_fraction"
                    f"_sim{timeToPlotSim*1e3:.2f}ms_exp{md['tExp']*1e3:.2f}ms.png")
        plotting.save_figure(fig, saveName, dpi=200)

    if showPlot:
        plt.show()

    return fig, rows


if __name__ == "__main__":

    plt.rcParams.update({'font.size': 18})

    measuredMean = see_data.mean_27_shots()
    plot_scan(measuredMean, 0.6e-3, saveplot=True)
