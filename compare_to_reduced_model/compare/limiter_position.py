"""The best runs with the limiter at 0.67 m (every scan up to 2026-12-28) against the same runs with it at its real position,
0.775 m (integrated_data_analysis/reduced_mirror_model/limiter_position_scan, gas box moved from 0.775 to 0.80 m).

Scored as in limiter_heat.py: heat on the calorimeter rings, SEE attenuation (27-shot mean) and Thomson n_e; also
on the ELA (reduced_model_ela.py). The T_e profiles are drawn with the triple probe too (13-18 cm; T_e of the model is constant along the
field line). Its density is not at the midplane: see reduced_model_triple_probe.py for the comparison at the probe.
    ~/anaconda3/bin/python limiter_position.py
-> plots/reduced_model/260709_limiter_position_{heat,profiles}.png and a table
"""

import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import model_output as mo, plotting
from experiment import ela_data, limiter_calorimeter_data as cal, see_data, thomson_data, triple_probe_data
from compare import limiter_heat as lh, reduced_model_ela as rme, reduced_model_vs_data as rmd

newDir = lh.base + 'limiter_position_scan/'
cores = {'Bohm': 'bohm_4', 'Interchange': 'interchange_100_crit_0.25'}
everywhere = {   # label: (new run, old run, old directory)
    f'{label} everywhere, {mv}': (f'{new}_everywhere_mainVessel_{mv}', f'{old}_mainVessel_{mv}', lh.base + directory)
    for label, new, old, directory, mvs in (
        ('Bohm', 'bohm_4', 'bohm_4', 'bohm_mv_scan/', ('2e18', '2.5e18')),
        ('Crit. gradient', 'critgrad_30_crit_0.5', 'critgrad_30_crit_0.5', 'anomalous_transport_scan/', ('2.5e18', '3e18')),
        ('Edge D_ie', 'edge_1000', 'edge_1000', 'drr_ie_edge_mv_scan/', ('2.5e18', '3e18')),
        ('Gyro-Bohm', 'gyrobohm_600', 'gyrobohm_600', 'gyrobohm_scan/', ('2.5e18',))) for mv in mvs}
dList = [0, 0.1, 0.3, 1, 3]
mvList = ['1.5e18', '1.75e18', '2e18', '2.5e18']


def run(core, d, mv, new):
    """-> (name, directory) of a core run with constant D_SOL"""
    if not new and core == 'Interchange' and d == 0:
        return f'{cores[core]}_mainVessel_{mv}', lh.base + 'interchange_core_scan/'
    return f'{cores[core]}_DSOL_{d:g}_mainVessel_{mv}', newDir if new else lh.base + 'limiter_heat_scan/'


def load(meas, see, ts, t=lh.timeToPlot):
    """{(position, core or label, D_SOL or None, nH): score}, for the runs that exist"""
    todo = {(p, c, d, mv): run(c, d, mv, p == 'new') for p in ('old', 'new') for c in cores for d in dList for mv in mvList}
    for label, (new, old, directory) in everywhere.items():
        todo[('old', label, None, None)], todo[('new', label, None, None)] = (old, directory), (new, newDir)
    todo[('gas box only', 'Bohm', 0.3, '1.75e18')] = ('control_gasbox_only_bohm_4_DSOL_0.3_mainVessel_1.75e18', newDir)
    todo = {k: v for k, v in todo.items() if os.path.exists(mo.simulation_output_path(*v))}
    with ProcessPoolExecutor(6) as pool:
        res = dict(zip(todo, pool.map(score, *zip(*[(*v, meas, see, ts, t) for v in todo.values()]))))
    ela = ela_data.load_ela()
    for key, v in todo.items():
        res[key]['ela'] = rme.simulated_ela(*v, t)
        res[key]['elaText'] = rme.metrics_text(res[key]['ela'], ela)
    return res


def score(name, directory, meas, see, ts, t):
    """limiter_heat.score() plus the attenuation per chord and the power on the rings; cached per output file and time"""
    path = mo.simulation_output_path(name, directory)
    os.makedirs(os.path.join(newDir, 'score_cache'), exist_ok=True)
    cache = os.path.join(newDir, 'score_cache', f"{os.path.basename(os.path.dirname(directory))}_{name}_{t * 1e3:g}ms_{os.path.getmtime(path):.0f}.pkl")
    if os.path.exists(cache):
        with open(cache, 'rb') as f:
            return pickle.load(f)
    r = lh.score(name, directory, meas, see, ts, t)
    data = rmd.fraction_comparison_data(name, see, simulation_directory=directory)
    k = int(np.argmin(np.abs(data['simTimeArr'] - t)))
    r['see'] = (np.array(data['impactParams']), -np.log(data['predicted'][k]), -np.log(data['measured']))
    r['ringPower'] = lh.ring_power(meas, r)[0]
    with open(cache, 'wb') as f:
        pickle.dump(r, f)
    return r


def table(res):
    print(f"{'limiter':12s} {'run':32s} {'D_SOL':>5s} {'nH':>7s} | {'D1/C1':>5s} {'E1/C1':>5s} {'lnerr':>5s} {'kW C1-E1':>8s} {'P SOL':>5s} "
          f"{'I [A]':>5s} | {'A in':>5s} {'A out':>5s} {'NMAE':>5s} | {'TS s':>5s} {'chi2':>5s} | n(0,8,15,17,19 cm) [1e19]     | {rme.metricsHeader}")
    for (p, c, d, mv), r in res.items():
        n = [np.interp(x, r['R'], r['ne']) / 1e19 for x in (0.007, 0.08, 0.15, 0.17, 0.19)]
        print(f"{p:12s} {c:32s} {'' if d is None else f'{d:g}':>5s} {mv or '':>7s} | {r['shape'][1]:5.2f} {r['shape'][2]:5.2f} "
              f"{r['heatErr']:5.2f} {r['ringPower'].sum() / 1e3:8.0f} {r['P'] / 1e3:5.0f} {r['I']:5.0f} | {r['inner']:5.2f} {r['outer']:5.2f} "
              f"{r['nmae']:5.3f} | {r['s']:5.2f} {r['chi2']:5.2f} | " + ' '.join(f'{x:5.2f}' for x in n) + ' | ' + r['elaText'])


def plot_heat(meas, res, mv='1.75e18', saveName='260709_limiter_position_heat.png'):
    """Heat on D1 and E1 relative to C1 against D in the SOL, limiter at 0.67 m (dashed) and 0.775 m (solid)."""
    plt.rcParams.update({'font.size': 22})
    fig, axs = plt.subplots(1, 2, figsize=(20, 11), layout='constrained')
    for ax, i, name in zip(axs, (1, 2), ('D1', 'E1')):
        for core, color, mk in (('Bohm', 'C0', 'o'), ('Interchange', 'C1', '^')):
            for p, ls, z in (('new', 'solid', '0.775'), ('old', 'dashed', '0.67')):
                rs = [res[(p, core, d, mv)] for d in dList if (p, core, d, mv) in res]
                if rs:
                    ax.semilogx([np.mean(r['D'][r['R'] > r['a0']][:4]) for r in rs], [r['shape'][i] for r in rs], color=color, marker=mk,
                                linestyle=ls, ms=13, linewidth=3, mfc=color if p == 'new' else 'w', label=f'{core} core, limiter at {z} m')
        for p, z in (('new', '0.775'), ('old', '0.67')):    # Bohm on every flux tube, at the density that fits SEE at 0.67 m
            for key, r in res.items():
                if key[:2] == (p, 'Bohm everywhere, 2.5e18'):
                    ax.semilogx(np.mean(r['D'][r['R'] > r['a0']][:4]), r['shape'][i], color='C2', marker='s', linestyle='none', ms=15,
                                mfc='C2' if p == 'new' else 'w', label=f'Bohm everywhere (2.5e18), limiter at {z} m')
        for side, ls in (('north', 'solid'), ('south', 'dotted')):
            ax.axhline(meas[side][0][i] / meas[side][0][0], color='k', linewidth=3, linestyle=ls, label=f'Measured, {side}')
        ax.set_ylim(0, None)
        ax.set_xlabel('D in the SOL [m$^2$/s]')
        ax.set_ylabel(f'Heat on {name} / heat on C1')
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=19, loc='outside lower center', ncols=2)
    plotting.save_figure(fig, saveName, dpi=150)


def plot_profiles(meas, res, ts, picks, saveName='260709_limiter_position_profiles.png'):
    """Density, T_e, SEE attenuation and limiter heat; one column per core. picks: {core: [(position, D_SOL, nH), ...]}"""
    plt.rcParams.update({'font.size': 22})
    ela, probe = ela_data.load_ela(), triple_probe_data.load_triple_probe()
    fig, axs = plt.subplots(4, 2, figsize=(20, 32), layout='constrained')
    for col, core in enumerate(cores):
        for j, (p, d, mv) in enumerate(picks[core]):
            r = res.get((p, core, d, mv))
            if r is None:
                continue
            style = dict(color=f'C{j}', linewidth=3.5, linestyle='dashed' if p == 'old' else 'solid',
                         label=f"Limiter {'0.67' if p == 'old' else '0.775'} m, D$_{{SOL}}$ {d:g}, {mv}")
            axs[0, col].plot(1e2 * r['R'], r['ne'], **style)
            axs[1, col].plot(1e2 * r['ela']['R'], r['ela']['Te'], **style)
            b, A, Am = r['see']
            o = np.argsort(b)
            axs[2, col].plot(1e2 * b[o], A[o], marker='o', ms=9, **style)
            axs[3, col].plot(1e3 * r['d'], r['q'] / lh.ring_power(meas, r)[1][0], **style)
        plotting.plot_measured_density(axs[0, col], ts, ela, scaleR=100)
        plotting.plot_measured_temperature(axs[1, col], ts, ela, scaleR=100)
        plotting.plot_probe_temperature(axs[1, col], probe, scaleR=100)
        axs[1, col].set(xlim=(-0.4, 20), ylim=(0, 115), xlabel='Midplane radius [cm]')
        for ax in axs[:2, col]:
            ax.axvline(1e2 * cal.a0Tree, color='grey', linestyle='dotted', linewidth=2)
        axs[2, col].plot(1e2 * b[o], Am[o], 'ks', ms=14, label='Measured SEE')
        for side, mk in (('north', 'o'), ('south', 's')):
            q, e = meas[side]
            axs[3, col].errorbar(1e3 * meas['d'], q / q[0], xerr=1e3 * (meas['rings'][:, 1] - meas['rings'][:, 0]) / 2, yerr=e / q[0], color='k',
                                 fmt=mk, ms=13, elinewidth=3, mfc='k' if side == 'north' else 'w', label=f'Calorimeters, {side}')
        axs[0, col].set(title=f'{core} core', xlim=(-0.4, 20), ylim=(0, 5e19), xlabel='Midplane radius [cm]')
        axs[2, col].set(xlabel='Chord impact parameter [cm]')
        axs[2, col].set_ylim(0, None)
        axs[3, col].set(xlim=(0, 45), ylim=(0, 4), xlabel='Distance outside a$_0$ at the midplane [mm]')
    axs[0, 0].set_ylabel('Midplane n$_e$ [m$^{-3}$]')
    axs[1, 0].set_ylabel('Midplane T$_e$ [eV]')
    axs[2, 0].set_ylabel('Beam attenuation, -ln(transmitted)')
    axs[3, 0].set_ylabel('Heat per midplane area / heat on C1')
    for ax in axs[2:].flat:
        ax.legend(fontsize=16)
    for row, nMeasured in ((0, 2), (1, 3)):     # measured points only: the runs are named in the lower rows
        for ax in axs[row]:
            h, lab = ax.get_legend_handles_labels()
            ax.legend(h[-nMeasured:], lab[-nMeasured:], fontsize=16, loc='upper left')
    plotting.save_figure(fig, saveName, dpi=150)


if __name__ == '__main__':
    meas = cal.measured_heat()
    see, ts = see_data.mean_27_shots(), thomson_data.load_thomson()
    res = load(meas, see, ts)
    table(res)
    plot_heat(meas, res)
    plot_profiles(meas, res, ts, {c: [('old', 0.3, '1.75e18'), ('new', 0.1, '1.75e18'), ('new', 0.3, '1.75e18')] for c in cores})
