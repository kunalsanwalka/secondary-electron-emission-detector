"""
The end loss analyzers (ELA) and the Thomson T_e against reduced mirror model simulations.

ELA data: experiment/ela_data.py. V* and the flux, which are what is measured, have direct counterparts in the model:
    V*    <-> phi, the potential drop from the midplane to the wall
    flux  <-> axial ion loss rate of a flux tube / (2 ends x midplane area) x mirror ratio

Not compared: the ELA T_i. It is the parallel temperature of the ions that escape; the slow-ion temperature of the model
includes the tail of the beam ions.
"""

import os
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import model_output as mo, plotting
from experiment import ela_data, thomson_data
from compare import reduced_model_thomson as rmt


def simulated_ela(simulationName, simulation_directory, t):
    """-> dict with 'R' [m], 'ne' [m^-3], 'Te' [eV], 'Vstar' (phi) [V] and 'flux' (throat, per end) [m^-2 s^-1] at the time closest to t"""

    with h5py.File(mo.simulation_output_path(simulationName, simulation_directory), 'r') as f:
        k = int(np.argmin(np.abs(f['t'][:] - t)))
        R = f['R'][:]
        edges = np.zeros(len(R) + 1)
        for i, r in enumerate(R):       # R are the bin centres
            edges[i + 1] = 2 * r - edges[i]
        area = np.pi * np.diff(edges**2)
        return {'R': R, 'ne': f['ne'][k], 'Te': 1e3 * f['Te'][k], 'Vstar': 1e3 * f['phi'][k],
                'flux': f['Ndot_ax'][k] * f['dvol_nbi'][:] / (2 * area) * float(f.attrs['R_m'])}


def ela_metrics(sim, ela):
    """
    Per quantity 'level' (mean of data / model over the analyzers) and 'fall' (outermost / innermost analyzer), for the model;
    'fallData' is the measured one.
    """

    out = {}
    for key in ('ne', 'Te', 'Vstar', 'flux'):
        r, y, _ = ela[key]
        m = np.interp(r, sim['R'], sim[key])
        out[key] = {'level': np.mean(y / m), 'fall': m[-1] / m[0], 'fallData': y[-1] / y[0]}
    return out


def metrics_text(sim, ela):
    """One line with the ELA comparison of simulated_ela(), for the tables of the scan scripts (headed by metricsHeader)"""

    m = ela_metrics(sim, ela)
    return (f"{m['Te']['level']:5.2f} {m['Vstar']['level']:5.2f} {m['Vstar']['fall']:5.2f} {m['ne']['level']:5.2f} "
            f"{m['ne']['fall']:5.2f} {m['flux']['level']:5.2f}")


def plot_ela_comparison(cases, ela, ts, saveName=None):
    """
    T_e and V* (top), density and ion flux at the throat (bottom) of each case against the ELA (red) and Thomson (black).
    cases: (label, simulationName, simulation_directory, time [s]).
    """

    plt.rcParams.update({'font.size': 24})
    fig, axs = plt.subplots(2, 2, figsize=(24, 19), layout='constrained')
    for i, (label, name, directory, t) in enumerate(cases):
        sim = simulated_ela(name, directory, t)
        for ax, key in zip(axs.flat, ('Te', 'Vstar', 'ne', 'flux')):
            ax.plot(1e2 * sim['R'], sim[key], color=f'C{[0, 1, 2, 4, 5, 6, 8, 9][i]}', linewidth=4, linestyle='dashed' if i > 3 else 'solid', label=label)
    plotting.plot_measured_temperature(axs[0, 0], ts, ela, scaleR=100)
    plotting.plot_measured_density(axs[1, 0], ts, ela, scaleR=100)
    for ax, key, label in ((axs[0, 1], 'Vstar', 'ELA cut-off voltage V*'), (axs[1, 1], 'flux', 'ELA ion flux')):
        r, y, s = ela[key]
        ax.errorbar(1e2 * r, y, yerr=s, color=plotting.elaColor, fmt='s', ms=13, elinewidth=4, label=label)
        ax.set_ylim(0, None)
    axs[1, 0].set_ylim(0, 4e19)
    axs[1, 1].set_ylim(0, 1.2e24)
    for ax, label in zip(axs.flat, ('Midplane T$_e$ [eV]', 'Potential drop, midplane to wall [V]', 'Midplane density [m$^{-3}$]',
                                    'Ion flux at the throat, per end [m$^{-2}$ s$^{-1}$]')):
        ax.set(xlim=(0, 16), xlabel='Midplane radius [cm]', ylabel=label)
    for ax in (axs[0, 0], axs[1, 0]):   # the model curves are named once, in the V* panel
        h, lab = ax.get_legend_handles_labels()
        ax.legend(h[-2:], lab[-2:], fontsize=19, loc='upper right' if ax is axs[0, 0] else 'lower right')
    axs[0, 1].legend(fontsize=19, loc='lower left', ncols=2)
    if saveName is not None:
        plotting.save_figure(fig, saveName, dpi=150)
    return fig


metricsHeader = 'ELA data/model T_e, V*; V* fall; data/model n; n fall; data/model flux'


if __name__ == '__main__':

    # Every run named in the table of the notes, at the time it is compared at, and the four times of the ELA
    base = rmt.scansDir
    cases = [('Reference', 'Drr_ie_coeff_100', 'radial_transport_scan_drr_none/', 0.6e-3),
             ('Edge D$_{ie}$ 1000, 3e18', 'edge_1000_mainVessel_3e18', 'drr_ie_edge_mv_scan/', 0.6e-3),
             ('Critical gradient, 3e18', 'critgrad_30_crit_0.5_mainVessel_3e18', 'anomalous_transport_scan/', 0.6e-3),
             ('Bohm, 2.5e18', 'bohm_4_mainVessel_2.5e18', 'bohm_mv_scan/', 0.6e-3),
             ('Gyro-Bohm, 2.5e18', 'gyrobohm_600_mainVessel_2.5e18', 'gyrobohm_scan/', 0.6e-3),
             ('Hot wall neutrals 20 eV, 1e18', 'TH_20eV_mainVessel_1e18', 'kn1dc_energy_scan/', 0.6e-3),
             ('Interchange core, 1.75e18', 'interchange_100_crit_0.25_mainVessel_1.75e18', 'interchange_core_scan/', 2.4e-3),
             ('Bohm core, 1.75e18', 'bohm_4_DSOL_0_mainVessel_1.75e18', 'limiter_heat_scan/', 2.4e-3)]
    assert len(cases) <= 8      # colors of plot_ela_comparison()
    ela, ts = ela_data.load_ela(), thomson_data.load_thomson()
    print('Measured fall outermost / innermost:', {k: round(ela[k][1][-1] / ela[k][1][0], 3) for k in ('ne', 'Te', 'Vstar', 'flux')})
    for t in (4e-3, 5e-3, 6e-3, 7e-3, 8e-3):
        e = ela_data.load_ela(t)
        print(f"  {t*1e3:g} ms: V* {np.round(e['Vstar'][1])}, fall {e['Vstar'][1][-1] / e['Vstar'][1][0]:.2f}")
    print(f"{'run':32s} {metricsHeader} | Thomson data/model T_e, chi2 shape")
    for label, name, directory, t in cases:
        if not os.path.exists(mo.simulation_output_path(name, base + directory)):
            print(f'{label:32s} no output: {name}')
            continue
        th = rmt.thomson_metrics(mo.simulated_profiles(name, base + directory, t), ts)['Te']
        print(f"{label:32s} {metrics_text(simulated_ela(name, base + directory, t), ela)} | {th['scale']:.2f} {th['chi2Shape']:.2f}")
    plot_ela_comparison([(c[0], c[1], base + c[2], c[3]) for c in cases], ela, ts, saveName='260709_ela_vs_reduced_model.png')
