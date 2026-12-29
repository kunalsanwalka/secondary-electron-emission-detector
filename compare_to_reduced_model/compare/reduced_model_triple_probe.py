"""
The triple Langmuir probe against reduced mirror model simulations.

The data, and what is done to them, are in experiment/triple_probe_data.py: 13-18 cm only, and only the shape of the density is used.

The model is taken AT THE PROBE (simulated_probe), not at the midplane, and the probe is not mapped to the midplane; the midplane radius
only labels the flux surface. The probe is just outside the turning point of the 45 degree beam ions (vacuum field: B / B0 = 2 at
0.62 m, 2.39 at the probe). ni_z of the model is the density of all its ions, fast ones included, at that z: 0.7-0.9 of the midplane one.
The interferometer is compared with the model separately: 2 x the integral of the midplane density against the measured line density.

The plasma is not that of the SEE: the beam and the limiter are the same, but the flux loop signal is 0.10 mWb against 0.14 mWb on
260709 and 0.13 mWb on 260710.
    ~/anaconda3/bin/python reduced_model_triple_probe.py
-> plots/reduced_model/260622_triple_probe_vs_reduced_model.png and a table
"""

import os
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import model_output as mo, plotting
from experiment import triple_probe_data
from compare import limiter_position

zProbe = 0.64135                                                # [m]
rRef = (0.13, 0.14)                                             # [m] the density is relative to its mean here


def simulated_probe(simulationName, simulation_directory, t):
    """-> dict of a run at the time closest to t [s], at the position of the probe on each flux surface: 'R' (midplane radius) [m],
    'ne' [m^-3], 'Te' [eV], 'Vp' [V] (potential above the wall), and the line density of a chord through the axis at the midplane 'nl' [m^-2]"""

    with h5py.File(mo.simulation_output_path(simulationName, simulation_directory), 'r') as f:
        k = int(np.argmin(np.abs(f['t'][:] - t)))
        Z = f['Z_map'][:]
        at = lambda name: np.array([np.interp(zProbe, Z, y) for y in f[name][k]])
        R, neMid = f['R'][:], f['ne'][k]
        nl = 2 * (neMid[0] * R[0] + np.trapezoid(neMid, R))
        return {'R': R, 'ne': at('ni_z'), 'nl': nl, 'Te': 1e3 * f['Te'][k], 'Vp': 1e3 * (f['phi'][k] + at('phi_z')),
                'a0': float(f.attrs['a0'])}


def relative_density(r, ne):
    """ne over its mean at rRef"""

    return ne / np.interp(rRef, r, ne).mean()


def edge_numbers(r, ne, Te, nl):
    """n at 15, 16 and 18 cm over the mean of 13-14 cm; T_e at 14 and 18 cm [eV]; line density [1e18 m^-2]"""

    return [*np.interp((0.15, 0.16, 0.18), r, relative_density(r, ne)), *np.interp((0.14, 0.18), r, Te), 1e-18 * nl]


numbersHeader = ' n15/ref  n16/ref  n18/ref   Te14   Te18  line density'


def numbers_text(x):
    return f'{x[0]:8.2f} {x[1]:8.2f} {x[2]:8.2f} {x[3]:6.1f} {x[4]:6.1f} {x[5]:10.2f}'


def plot_probe_comparison(cases, probe, saveName='260622_triple_probe_vs_reduced_model.png'):
    """
    Density at the probe over its mean at 13-14 cm, T_e and plasma potential. cases: {column title: [(label, simulationName,
    simulation_directory, time [s], plot style)]}.
    """

    plt.rcParams.update({'font.size': 22})
    fig, axs = plt.subplots(3, len(cases), figsize=(10 * len(cases), 25), layout='constrained', sharex=True, sharey='row', squeeze=False)
    r, ne, sNe = probe['ne']
    nRef = np.interp(rRef, r, ne).mean()
    for col, (title, runs) in enumerate(cases.items()):
        for label, name, directory, t, style in runs:
            sim = simulated_probe(name, directory, t)
            for ax, y in zip(axs[:, col], (relative_density(sim['R'], sim['ne']), sim['Te'], sim['Vp'])):
                ax.plot(1e2 * sim['R'], y, linewidth=3.5, label=label, **style)
        kw = dict(color='k', fmt='^', ms=12, elinewidth=3, label='Triple probe, 260622, 6.45 ms')
        axs[0, col].errorbar(1e2 * r, ne / nRef, yerr=sNe / nRef, **kw)
        for ax, key in ((axs[1, col], 'Te'), (axs[2, col], 'Vp')):
            ax.errorbar(1e2 * r, probe[key][1], yerr=probe[key][2], **kw)
        for ax in axs[:, col]:
            ax.axvline(1e2 * sim['a0'], color='grey', linestyle='dotted', linewidth=2)
        axs[0, col].set_title(title)
        axs[0, col].legend(fontsize=17, loc='upper left')
        axs[2, col].set(xlabel='Midplane radius [cm]', xlim=(-0.4, 20))
    for ax, label in zip(axs[:, 0], ('n at the probe / mean of 13-14 cm', 'T$_e$ [eV]', 'Plasma potential at the probe [V]')):
        ax.set_ylabel(label)
        ax.set_ylim(0, None)
    plotting.save_figure(fig, saveName, dpi=130)
    return fig


if __name__ == '__main__':


    probe = triple_probe_data.load_triple_probe()
    print(f"interferometer, shots with the probe at 13-18 cm: {probe['nl'].mean():.3g} m^-2")
    print('  r     n file    sigma      T_e       V_float     V_p')
    for i, r in enumerate(probe['ne'][0]):
        print(f"{100 * r:4.0f} {probe['ne'][1][i]:10.3g} {probe['ne'][2][i]:8.2g} "
              + '  '.join(f"{probe[k][1][i]:5.1f}+-{probe[k][2][i]:3.1f}" for k in ('Te', 'Vfloat', 'Vp')))

    # Every run at both limiter positions, at 2.4 ms
    runs = {(z, f'{c} core, D_SOL {d:g}, {mv}'): limiter_position.run(c, d, mv, new) for z, new in (('0.67', False), ('0.775', True)) for c in limiter_position.cores
            for d in limiter_position.dList for mv in ('1.5e18', '1.75e18', '2e18')}
    for label, (new, old, directory) in limiter_position.everywhere.items():
        runs[('0.67', label)], runs[('0.775', label)] = (old, directory), (new, limiter_position.newDir)
    print(f"\n{'limiter':7s} {'run':40s} {numbersHeader}")
    print(f"{'':7s} {'measured':40s} {numbers_text(edge_numbers(*probe['ne'][:2], probe['Te'][1], probe['nl'].mean()))}")
    for (z, label), (name, directory) in sorted(runs.items(), key=lambda x: x[0]):
        if os.path.exists(mo.simulation_output_path(name, directory)):
            sim = simulated_probe(name, directory, 2.4e-3)
            print(f"{z:7s} {label:40s} {numbers_text(edge_numbers(sim['R'], sim['ne'], sim['Te'], sim['nl']))}")

    style = lambda i, old: dict(color=f'C{i}', linestyle='dashed' if old else 'solid')
    cases = {f'{c} core': [(f"Limiter {'0.67' if old else '0.775'} m, D$_{{SOL}}$ {d:g}, 1.75e18", *limiter_position.run(c, d, '1.75e18', not old), 2.4e-3, style(i, old))
                           for i, (old, d) in enumerate(((True, 0.3), (False, 0.1), (False, 0.3)))] for c in limiter_position.cores}
    cases['Transport everywhere'] = [(f"Limiter {'0.67' if old else '0.775'} m, {k}", *(limiter_position.everywhere[k][1:] if old else (limiter_position.everywhere[k][0], limiter_position.newDir)),
                                      2.4e-3, style(i, old)) for i, k in enumerate(('Bohm everywhere, 2e18', 'Edge D_ie everywhere, 3e18')) for old in (True, False)]
    plot_probe_comparison(cases, probe)
