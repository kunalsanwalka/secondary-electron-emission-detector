"""
This script compares the reduced mirror model scan of the energy of the wall neutrals with the SEE shine-through, the
H-alpha profile and Thomson scattering.

The scan is in reduced_mirror_model/kn1dc_energy_scan/: the temperature of the Maxwellian neutral flux from the wall of
the KN1DC runs, TH_at_wall = 1.75 (reference), 3, 5, 10, 20 eV, against the main vessel neutral density nH_at_wall =
1e18-5e18 m^-3, with the transport of the reference (uniform D_ie multiplier 100). Faster neutrals get further in before
they are ionized, so this tests how much of the model's hollow edge density peak is fueling rather than transport.

One figure, one column per main vessel density: the shine-through fraction of each run at one simulated time against
the mean of the 27 plasma shots of 2026-07-09 at 6.45 ms (top; forward model of reduced_model_shinethru_fraction.py, the
Z_eff of the run as carbon), its midplane ion density (middle) and its atomic neutral density (bottom), colored by
TH_at_wall. Printed per run: the SEE comparison (A ratio inner/outer, steady state NMAE of -ln f), the Thomson n_e level
and shape (reduced_model_thomson.py) and the H-alpha shape error (reduced_model_halpha.py, cos^3 etendue included).
"""

import os
import re

import numpy as np
import h5py
import matplotlib.pyplot as plt
import matplotlib as mpl

import reduced_model_vs_data as rmd
import reduced_model_shinethru_fraction as rsf
import reduced_model_halpha as rmh
import reduced_model_thomson as rmt

simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/kn1dc_energy_scan/'


def parse_name(simulationName):
    """TH_<T>eV_mainVessel_<nH> -> (TH_at_wall [eV], main vessel neutral density [m^-3])"""
    m = re.fullmatch(r'TH_([0-9.]+)eV_mainVessel_([0-9.e+-]+)', simulationName)
    return float(m.group(1)), float(m.group(2))


def plot_scan(measuredData, timeToPlotSim, halphaMeas=None, ts=None, simulation_directory=simulation_directory,
              saveplot=False, showPlot=True, dalphaMeas=None):
    """
    Shine-through fraction, midplane ion density and atomic neutral density of every run, one column per main vessel
    density, with the SEE, Thomson and H-alpha comparison of each run printed.

    Parameters
    ----------
    measuredData : dict
        SEE ensemble, from rsf.average_measured_at_time().
    timeToPlotSim : float
        Simulated time. [s]
    halphaMeas : dict
        Measured H-alpha profile, from rmh.measured_profile(). Default is None, which skips the H-alpha.
    dalphaMeas : dict
        From rmh.measured_dalpha(). Adds a row with the D-alpha of the midplane fibers and of the AXUV array. Default
        is None (not drawn).
    ts : dict
        Thomson data (n_e drawn on the density row at R = |x|), from rmt.load_thomson(). Default is None, which loads it.

    Returns
    -------
    fig : matplotlib.figure.Figure
    rows : list of dict
        Per run: 'name', 'TH', 'nH', 'Ain', 'Aout' (A ratios), 'see' (steady NMAE), 'thomson' (rmt.thomson_metrics()),
        'halpha' (shape error, nan without halphaMeas).
    """

    md = measuredData
    if ts is None:
        ts = rmt.load_thomson()
    names = sorted(rmd.find_simulation_names(simulation_directory), key=lambda n: parse_name(n)[::-1])
    ths = sorted(set(parse_name(n)[0] for n in names))
    mvs = sorted(set(parse_name(n)[1] for n in names))

    comparisonDict = rmd.fraction_scan_comparisons(md, simulation_directory=simulation_directory, simNameList=names)

    norm = mpl.colors.LogNorm(vmin=min(ths), vmax=max(ths))
    cmap = mpl.colormaps['viridis']

    nRows = 3 if dalphaMeas is None else 4
    fig, axs = plt.subplots(nRows, len(mvs), figsize=(8 * len(mvs) + 2, 17 if nRows == 3 else 22.5), sharex=True,
                            sharey='row', layout='constrained', height_ratios=(1.4, 1, 1, 1.2)[:nRows])
    axs = np.atleast_2d(axs).reshape(nRows, len(mvs))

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

        sim = rsf.load_plasma_profiles(name, simulation_directory)
        with h5py.File(rmd.simulation_output_path(name, simulation_directory), 'r') as h:
            nH = h['nH'][k]
        for sign in (1, -1):
            axs[1, col].plot(sign * sim['R'], sim['ni_z'][k][:, 0], color=color, linewidth=2)
            axs[2, col].plot(sign * sim['R'], nH, color=color, linewidth=2)

        ratio = np.log(f) / np.log(md['measured'])
        steady = data['steadyMean'] if data['tSimSteady'] < data['simTimeArr'][-1] else np.nan
        profiles = rmt.simulated_profiles(name, simulation_directory, data['simTimeArr'][k])
        errs = (np.nan, np.nan)
        if dalphaMeas is not None:
            errs = rmh.plot_dalpha_run(axs[3, col], dalphaMeas, name, simulation_directory,
                                       data['simTimeArr'][k], color=color, linewidth=2)
        halphaErr = np.nan
        if halphaMeas is not None:
            em = rmh.simulated_emissivity(name, simulation_directory, data['simTimeArr'][k])
            halphaErr = rmh.shape_error(halphaMeas, rmh.synthetic_signal(em, halphaMeas['impactParams']))
        rows.append({'name': name, 'TH': th, 'nH': mv, 'Ain': ratio[inner].mean(), 'Aout': ratio[~inner].mean(),
                     'see': steady, 'thomson': rmt.thomson_metrics(profiles, ts), 'halpha': halphaErr,
                     'tSteady': data['tSimSteady'], 'fiber': errs[0], 'fiberAxuv': errs[1]})

    print(f"\n{'run':28s} {'A in':>5} {'A out':>5} {'out/in':>6} {'SEE NMAE':>8}  {'TS n_e s':>8} {'shape':>6}  "
          f"{'TS T_e s':>8}  {'H-alpha':>7}")
    for r in rows:
        tN, tT = r['thomson']['ne'], r['thomson']['Te']
        print(f"{r['name']:28s} {r['Ain']:5.2f} {r['Aout']:5.2f} {r['Aout'] / r['Ain']:6.2f} {r['see']:8.3f}  "
              f"{tN['scale']:8.2f} {tN['chi2Shape']:6.2f}  {tT['scale']:8.2f}  {r['halpha']:7.3f}"
              f"   (steady from {r['tSteady']*1e3:.2f} ms)   D-alpha err fibers, fibers + AXUV {r['fiber']:.3f} {r['fiberAxuv']:.3f}")
    finite = [r for r in rows if np.isfinite(r['see'])]
    if finite:
        print(f"Best steady state SEE match: {min(finite, key=lambda r: r['see'])['name']}")

    a0 = rsf.load_plasma_profiles(names[0], simulation_directory)['a0']
    for col, mv in enumerate(mvs):
        ax = axs[0, col]
        ax.plot(b, md['measured'], color='k', linewidth=3, linestyle='dashed')
        ax.errorbar(b, md['measured'], yerr=md['sigmaThick'], color='k', fmt='o', ms=10, elinewidth=7)
        ax.errorbar(b, md['measured'], yerr=md['sigmaThin'], color='k', fmt='o', ms=10, elinewidth=3, label=md['label'])
        ax.set_ylim(0, 1)
        ax.set_title(r'n$_{H,wall}$ = ' + f'{mv:.2g}'.replace('e+', 'e') + r' m$^{-3}$')
        axs[1, col].set_ylim(0, None)
        axs[2, col].set_yscale('log')
        axs[-1, col].set_xlabel('Radius / impact parameter [m]')
        tsR, tsN, tsSig = ts['ne']
        axs[1, col].errorbar(tsR, tsN, yerr=tsSig, color='k', fmt='o', ms=11, elinewidth=3,
                             label=f"Thomson n$_e$ (260710, 37 shots, {ts['t']*1e3:.2f} ms)")
        if dalphaMeas is not None:
            rmh.plot_dalpha_measured(axs[3, col], dalphaMeas, legend=col == 0)
        for a in axs[:, col]:
            a.axvline(a0, color='grey', linestyle='dashed')
            a.axvline(-a0, color='grey', linestyle='dashed')
    axs[0, 0].set_ylabel('Shine-thru fraction')
    axs[1, 0].set_ylabel(r'Midplane n$_i$ [m$^{-3}$]')
    axs[1, 0].legend(loc='upper center', fontsize=14)
    if dalphaMeas is not None:
        axs[3, 0].set_ylabel(r'Line-integrated D$_\alpha$ [norm.]')
    axs[2, 0].set_ylabel(r'Atomic neutral density n$_H$ [m$^{-3}$]')
    axs[0, 0].legend(loc='upper center', fontsize=12)
    fig.suptitle(r'Wall neutral temperature TH$_{wall}$, on D$_{ie}$ $\times$ 100' + '\nADAS stopping, E, E/2, E/3, '
                 f'{rmd.zeff_label(names[0], simulation_directory)}; simulation {timeToPlotSim*1e3:.2f} ms')
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs.ravel().tolist(), label=r'TH$_{wall}$ [eV]')

    if saveplot:
        os.makedirs(rmd.plotDir, exist_ok=True)
        savePath = (f"{rmd.plotDir}/{md['saveStem']}_{rmd.scan_name(simulation_directory)}_shinethru_fraction"
                    f"_sim{timeToPlotSim*1e3:.2f}ms_exp{md['tExp']*1e3:.2f}ms.png")
        fig.savefig(savePath, dpi=300 if dalphaMeas is None else 200)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, rows


if __name__ == "__main__":

    # Mean of the 27 plasma shots of 2026-07-09 at 6.45 ms (references 059, 069, 079)
    measuredMean = rsf.average_measured_at_time(rmh.shotList27, 6.45e-3, detectorsToDrop=[9, 13, 15],
                                                checkDetectors=(16, 17, 18, 19, 20))
    plot_scan(measuredMean, 0.6e-3, dalphaMeas=rmh.measured_dalpha(6.45e-3), saveplot=True)
