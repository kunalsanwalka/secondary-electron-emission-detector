"""
The heat on the limiter against the reduced model: does it test the radial transport of the core, or only of the SOL?

Measurement: the limiter calorimeters, experiment/limiter_calorimeter_data.py.

Model: the power that leaves the SOL bins along the field (electrons and ions, P_par_e + P_par_i), averaged over the same
rings. Not in the model: beam ions that hit the limiter on their gyro-orbits, charge-exchange neutrals and radiation.

Arguments: any of geometry, error, bohm (no anomalous transport outside a0 against everywhere) and scan; default all.

Each run is also scored on SEE (attenuation, 27-shot mean) and Thomson (260710).
"""

import os
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, model_output as mo, plotting
from experiment import limiter_calorimeter_data as cal, see_data, thomson_data
from compare import reduced_model_thomson as rmt, reduced_model_vs_data as rmd

base = paths.scansDir
dSolList, mvList = (0, 0.3, 1, 3), (1.75e18, 2e18, 2.5e18)
timeToPlot = 2.4e-3                                         # [s] steady state of the runs without SOL interchange


def simulated_heat(name, directory, t=timeToPlot):
    """-> dict: 'd' [m], 'q' power per midplane area of the SOL bins [W/m^2], 'P' their total [W], 'ne', 'R', 'D', 'I' [A]."""

    with h5py.File(mo.simulation_output_path(name, directory), 'r') as f:
        k = int(np.argmin(np.abs(f['t'][:] - t)))
        R, a0, dvol = f['R'][:], float(f.attrs['a0']), f['dvol_nbi'][:]
        sol = R > a0
        P = -(f['P_par_e'][k] + f['P_par_i'][k]) * dvol
        n = int(f.attrs['NR_CORE'])
        faces = np.linspace(a0, float(f.attrs['a_edge']), sol.sum() + 1)
        assert np.allclose(0.5 * (faces[1:] + faces[:-1]), R[n:], atol=2e-5)
        return {'faces': faces, 'd': R[sol] - a0, 'q': P[sol] / (np.pi * np.diff(faces**2)), 'P': P[sol].sum(), 'R': R, 'a0': a0,
                'ne': f['ne'][k], 'Te': f['Te'][k] * 1e3, 'D': f['D_ie'][k], 't': f['t'][k],
                'I': (f['Ndot_ax'][k] * dvol)[sol].sum() * 1.602e-19}


def ring_power(meas, sim):
    """Model power [W] on the first three rings (E2 lies mostly outside the modelled SOL), and per midplane area [W/m^2]."""

    rings = meas['rings'][:3]
    offset = sim['a0'] - cal.a0Tree
    cumulative = np.concatenate([[0], np.cumsum(sim['q'] * np.pi * np.diff(sim['faces']**2))])
    power = np.diff(np.interp((rings + offset)**2, sim['faces']**2, cumulative), axis=1)[:, 0]
    return power, power / (np.pi * (rings[:, 1]**2 - rings[:, 0]**2))


def heat_shape(meas, sim):
    """Heat on the first three rings, relative to C1; and the rms error of its natural log against the mean of north and
    south, over the second and third."""

    q = ring_power(meas, sim)[1]
    m = 0.5 * sum(meas[s][0][:3] / meas[s][0][0] for s in ('north', 'south'))
    return q / q[0], float(np.sqrt(np.mean(np.log(q[1:] / q[0] / m[1:])**2)))


def cases():
    """(core model, D_SOL, nH_at_wall) -> (run name, directory)"""

    out = {}
    for mv in mvList:
        s = f'mainVessel_{mv:.3g}'.replace('e+', 'e')
        for d in dSolList:
            out[('Bohm', d, mv)] = (f'bohm_4_DSOL_{d:g}_{s}', base + 'limiter_heat_scan/')
            out[('Interchange', d, mv)] = ((f'interchange_100_crit_0.25_DSOL_{d:g}_{s}', base + 'limiter_heat_scan/') if d
                                           else (f'interchange_100_crit_0.25_{s}', base + 'interchange_core_scan/'))
    return out


def score(name, directory, meas, see, ts, t=timeToPlot):
    """-> dict with the heat of simulated_heat(), its shape and error, the SEE attenuation ratios and the Thomson metrics."""

    sim = simulated_heat(name, directory, t)
    shape, err = heat_shape(meas, sim)
    data = rmd.fraction_comparison_data(name, see, simulation_directory=directory)
    k = int(np.argmin(np.abs(data['simTimeArr'] - t)))
    A, Am = -np.log(data['predicted'][k]), -np.log(data['measured'])
    b = np.abs(data['impactParams'])
    th = rmt.thomson_metrics(mo.simulated_profiles(name, directory, t), ts)['ne']
    return {**sim, 'shape': shape, 'heatErr': err, 'inner': np.mean(A[b < 0.1] / Am[b < 0.1]),
            'outer': np.mean(A[b > 0.1] / Am[b > 0.1]), 'nmae': np.mean(np.abs(A - Am)) / np.mean(Am), 's': th['scale'],
            'chi2': th['chi2Shape']}


def table(results):
    print(f"{'core':12s} {'D_SOL':>5s} {'nH':>8s} | {'D1/C1':>7s} {'E1/C1':>7s} {'ln err':>6s} {'P [kW]':>6s} {'I [A]':>5s} | "
          f"{'A in':>5s} {'A out':>5s} {'NMAE':>5s} | {'TS s':>5s} {'chi2':>5s} | n(8)/n(2 cm)")
    for (core, d, mv), r in results.items():
        ratio = np.interp(0.0813, r['R'], r['ne']) / np.interp(0.018, r['R'], r['ne'])
        print(f"{core:12s} {d!s:>5s} {mv:8.3g} | {r['shape'][1]:7.2f} {r['shape'][2]:7.3f} {r['heatErr']:6.2f} {r['P'] / 1e3:6.0f} "
              f"{r['I']:5.0f} | {r['inner']:5.2f} {r['outer']:5.2f} {r['nmae']:5.3f} | {r['s']:5.2f} {r['chi2']:5.2f} | {ratio:.2f}")


def plot_heat(meas, results, ts, mv, saveName):
    """Top: heat against the distance outside a0, one panel per core model, coloured by D_SOL. Bottom: the density."""

    plt.rcParams.update({'font.size': 20})
    fig, axs = plt.subplots(2, 2, figsize=(20, 17), layout='constrained')
    for col, core in enumerate(('Bohm', 'Interchange')):
        ax = axs[0, col]
        for i, d in enumerate(dSolList):
            r = results.get((core, d, mv))
            if r is None:
                continue
            q0 = ring_power(meas, r)[1][0]
            lab = r'D$_{SOL}$ = ' + (f'{d:g} m$^2$/s' if d else 'classical')
            ax.plot(1e3 * r['d'], r['q'] / q0, color=f'C{i}', linewidth=3, label=lab)
            axs[1, col].plot(1e2 * r['R'], r['ne'], color=f'C{i}', linewidth=3, label=lab)
        if core == 'Bohm' and ('Bohm everywhere', '-', 2.5e18) in results:
            r = results[('Bohm everywhere', '-', 2.5e18)]
            ax.plot(1e3 * r['d'], r['q'] / ring_power(meas, r)[1][0], color='grey', linewidth=3,
                    linestyle='dashed', label='Bohm in the SOL too (2.5e18)')
            axs[1, col].plot(1e2 * r['R'], r['ne'], color='grey', linewidth=3, linestyle='dashed')
        for side, mk in (('north', 'o'), ('south', 's')):
            q, e = meas[side]
            width = 1e3 * (meas['rings'][:, 1] - meas['rings'][:, 0]) / 2
            ax.errorbar(1e3 * meas['d'], q / q[0], xerr=width, yerr=e / q[0], color='k', fmt=mk, ms=13, elinewidth=3,
                        mfc='k' if side == 'north' else 'w', label=f'Calorimeters, {side}')
        ax.set_xlim(0, 57)
        ax.set_ylim(0, 1.8)
        ax.set_xlabel('Distance outside a$_0$ at the midplane [mm]')
        ax.set_title(('Bohm core, C = 4' if core == 'Bohm' else 'Interchange core, C = 100, G$_c$ = 0.25'))
        ax = axs[1, col]
        ax.errorbar(1e2 * ts['ne'][0], ts['ne'][1], yerr=ts['ne'][2], color='k', fmt='o', ms=10, elinewidth=3, label='Thomson n$_e$')
        ax.axvline(1e2 * cal.a0Tree, color='grey', linestyle='dotted')
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 3.2e19)
        ax.set_xlabel('Midplane radius [cm]')
    axs[0, 0].set_ylabel('Heat per midplane area / heat on C1')
    axs[1, 0].set_ylabel('Midplane n$_e$ [m$^{-3}$]')
    axs[0, 0].legend(fontsize=16)
    axs[0, 1].legend(fontsize=16)
    axs[1, 1].legend(fontsize=16, loc='lower left')
    fig.suptitle(r'Same SOL, different core: n$_{H,wall}$ = ' + f'{mv:.3g}'.replace('e+', 'e') + r' m$^{-3}$, ' + f'{timeToPlot * 1e3:.1f} ms')
    plotting.save_figure(fig, saveName, dpi=200)
    return fig


def plot_geometry(meas, saveName='260709_limiter_sensor_geometry.png'):
    """The rings and the field lines through their edges at the limiter, where those lie at the midplane, and the heat."""

    plt.rcParams.update({'font.size': 20})
    flux = cal.equilibrium_flux()
    edges, colors = cal.ring_edges(), ['C0', 'C1', 'C2', 'C3']
    fig, axs = plt.subplots(1, 3, figsize=(27, 9), layout='constrained')
    z = np.linspace(0, 0.80, 81)
    for (name, (r, zs, A)), (r1, r2), color, (m1, m2) in zip(cal.sensors.items(), edges, colors, meas['rings']):
        zl = np.linspace(0, zs, 81)
        lines = [np.array([cal.radius_at(flux, float(flux(x, zs)), zz) for zz in zl]) for x in (r1, r2)]
        for ax in axs[:2]:
            ax.fill_between(1e2 * zl, 1e2 * lines[0], 1e2 * lines[1], color=color, alpha=0.35, linewidth=0)
            ax.plot([1e2 * zs] * 2, [1e2 * r1, 1e2 * r2], color=color, linewidth=9, solid_capstyle='butt', label=name)
    edge = np.array([cal.radius_at(flux, float(flux(cal.RLimiter, 0.775)), zz) for zz in z])
    for ax in axs[:2]:
        ax.plot(1e2 * z, 1e2 * edge, color='k', linestyle='dashed', linewidth=3, label='Limiter edge (a$_0$)')
        ax.set_xlabel('z [cm]')
    axs[0].set_xlim(0, 80)
    axs[0].set_ylim(0, 23)
    axs[0].set_ylabel('r [cm]')
    axs[0].set_title('Field lines from the midplane to the sensors')
    axs[0].legend(fontsize=17, loc='lower left')
    axs[1].set_xlim(72, 78.5)
    axs[1].set_ylim(5, 10)
    axs[1].set_ylabel('r [cm]')
    axs[1].set_title('Close-up of the limiter')
    ax = axs[2]
    for i, (name, (r1, r2)) in enumerate(zip(cal.sensors, meas['rings'])):
        ax.axvspan(1e2 * r1, 1e2 * r2, color=colors[i], alpha=0.35, linewidth=0)
    width = 1e2 * (meas['rings'][:, 1] - meas['rings'][:, 0]) / 2
    treeDensity = meas['E'] / np.array([A for _, _, A in cal.sensors.values()])
    for k, (side, mk) in enumerate((('north', 'o'), ('south', 's'))):
        q, e = meas[side]
        ax.errorbar(1e2 * (cal.a0Tree + meas['d']), q / q[0], xerr=width, yerr=e / q[0], color='k', fmt=mk, ms=14, elinewidth=3,
                    mfc='k' if side == 'north' else 'w', label=f'{side}, per midplane area')
        ax.plot(1e2 * (cal.a0Tree + meas['d']), treeDensity[k] / treeDensity[k][0], mk, color='grey', ms=14,
                mfc='grey' if side == 'north' else 'w', label=f'{side}, per area at the ring (tree)')
    ax.axvline(1e2 * cal.a0Tree, color='k', linestyle='dashed', linewidth=3)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel('Midplane radius [cm]')
    ax.set_ylabel('Heat / heat on C1')
    ax.set_title('The rings at the midplane')
    ax.legend(fontsize=17)
    plotting.save_figure(fig, saveName, dpi=130)


def plot_error(meas, saveName='260709_limiter_heat_error_vs_d_sol.png'):
    """D1/C1 and E1/C1 against D_SOL for both cores, with the measured values."""

    plt.rcParams.update({'font.size': 20})
    fig, axs = plt.subplots(1, 2, figsize=(20, 8.5), layout='constrained')
    allCases = cases()
    for ax, i, name in zip(axs, (1, 2), ('D1', 'E1')):
        for core, mk, ls in (('Bohm', 'o', 'solid'), ('Interchange', '^', 'dashed')):
            for k, mv in enumerate(mvList):
                x, y = [], []
                for d in dSolList:
                    sim = simulated_heat(*allCases[(core, d, mv)])
                    sol = sim['R'] > sim['a0']
                    x.append(np.mean(sim['D'][sol][:4]))                      # the classical part included, next to a0
                    y.append(heat_shape(meas, sim)[0][i])
                ax.semilogx(x, y, color=f'C{k}', marker=mk, linestyle=ls, ms=12, linewidth=3,
                            label=f'{core} core, ' + f'{mv:.3g}'.replace('e+', 'e'))
        for side, ls in (('north', 'solid'), ('south', 'dotted')):
            ax.axhline(meas[side][0][i] / meas[side][0][0], color='k', linewidth=3, linestyle=ls, label=f'Measured, {side}')
        ax.set_ylim(0, 0.8)
        ax.set_xlabel('D in the SOL [m$^2$/s]')
        ax.set_ylabel(f'Heat on {name} / heat on C1')
    axs[1].legend(fontsize=16, loc='upper left')
    plotting.save_figure(fig, saveName, dpi=150)


def plot_bohm_core_only(meas, see, ts, t=timeToPlot, saveName='260709_bohm_core_only_vs_everywhere.png'):
    """Bohm C = 4 with no anomalous transport outside a0 against Bohm on every flux tube: SEE, density, D and limiter heat."""

    plt.rcParams.update({'font.size': 20})
    runs = [(f'Core only, {s}', f'bohm_4_DSOL_0_mainVessel_{s}', base + 'limiter_heat_scan/', f'C{i}', 'solid')
            for i, s in enumerate(('1.75e18', '2e18', '2.5e18'))]
    runs += [(f'Everywhere, {s}', f'bohm_4_mainVessel_{s}', base + 'bohm_mv_scan/', f'C{i + 1}', 'dashed')
             for i, s in enumerate(('2e18', '2.5e18'))]
    fig, axs = plt.subplots(2, 2, figsize=(20, 17), layout='constrained')
    for label, name, directory, color, ls in runs:
        data = rmd.fraction_comparison_data(name, see, simulation_directory=directory)
        k = int(np.argmin(np.abs(data['simTimeArr'] - t)))
        o = np.argsort(data['impactParams'])
        kw = dict(color=color, linestyle=ls, linewidth=3, label=label)
        axs[0, 0].plot(1e2 * np.array(data['impactParams'])[o], np.array(data['predicted'][k])[o], **kw)
        sim = simulated_heat(name, directory, t)
        axs[0, 1].plot(1e2 * sim['R'], sim['ne'], **kw)
        axs[1, 0].semilogy(1e2 * sim['R'], sim['D'], **kw)
        axs[1, 1].plot(1e3 * sim['d'], sim['q'] / ring_power(meas, sim)[1][0], **kw)
    axs[0, 0].plot(1e2 * np.array(data['impactParams']), data['measured'], 'ko', ms=11, label='Measured, 27 shots')
    axs[0, 0].set_ylim(0, 1)
    axs[0, 0].set_xlabel('Impact parameter [cm]')
    axs[0, 0].set_ylabel('Shine-through fraction')
    axs[0, 0].legend(fontsize=16)
    axs[0, 1].errorbar(1e2 * ts['ne'][0], ts['ne'][1], yerr=ts['ne'][2], color='k', fmt='o', ms=10, elinewidth=3, label='Thomson')
    axs[0, 1].set_ylim(0, 3.5e19)
    axs[0, 1].set_ylabel('Midplane n$_e$ [m$^{-3}$]')
    axs[1, 0].set_ylabel('D [m$^2$/s]')
    for ax in (axs[0, 1], axs[1, 0]):
        ax.axvline(1e2 * cal.a0Tree, color='grey', linestyle='dotted')
        ax.set_xlim(0, 20)
        ax.set_xlabel('Midplane radius [cm]')
    width = 1e3 * (meas['rings'][:, 1] - meas['rings'][:, 0]) / 2
    for side, mk in (('north', 'o'), ('south', 's')):
        q, e = meas[side]
        axs[1, 1].errorbar(1e3 * meas['d'], q / q[0], xerr=width, yerr=e / q[0], color='k', fmt=mk, ms=13, elinewidth=3,
                           mfc='k' if side == 'north' else 'w', label=f'Calorimeters, {side}')
    axs[1, 1].set_xlim(0, 57)
    axs[1, 1].set_ylim(0, 1.8)
    axs[1, 1].set_xlabel('Distance outside a$_0$ at the midplane [mm]')
    axs[1, 1].set_ylabel('Heat per midplane area / heat on C1')
    plotting.save_figure(fig, saveName, dpi=130)


def bohm_core_only_table(meas, see, ts):
    """The runs of plot_bohm_core_only() at three times."""

    for label, name, directory in [(f'core only {s}', f'bohm_4_DSOL_0_mainVessel_{s}', base + 'limiter_heat_scan/')
                                   for s in ('1.75e18', '2e18', '2.5e18')] + \
                                  [(f'everywhere {s}', f'bohm_4_mainVessel_{s}', base + 'bohm_mv_scan/') for s in ('2e18', '2.5e18')]:
        for t in (0.6e-3, 2.4e-3, 4e-3):
            r = score(name, directory, meas, see, ts, t)
            n = lambda x: np.interp(x, r['R'], r['ne'])
            D = lambda x: np.interp(x, r['R'], r['D'])
            print(f"{label:20s} {1e3 * r['t']:.2f} ms | A {r['inner']:.2f} / {r['outer']:.2f} ratio {r['outer'] / r['inner']:.2f} NMAE "
                  f"{r['nmae']:.3f} | Thomson s {r['s']:.2f} chi2 {r['chi2']:.2f} | heat {r['shape'][1]:.2f} {r['shape'][2]:.2f} P {r['P'] / 1e3:.0f} kW "
                  f"I {r['I']:.0f} A | n(0,8,15,17,19 cm) {np.round([n(x) / 1e19 for x in (0.007, 0.08, 0.15, 0.17, 0.19)], 2)} | "
                  f"D(0,8,15,17) {np.round([D(x) for x in (0.007, 0.08, 0.15, 0.17)], 2)}")


if __name__ == "__main__":
    what = sys.argv[1:] or ['geometry', 'error', 'bohm', 'scan']
    meas = cal.measured_heat()
    if 'geometry' in what:
        plot_geometry(meas)
    if 'error' in what:
        plot_error(meas)
    if 'bohm' in what or 'scan' in what:
        see, ts = see_data.mean_27_shots(), thomson_data.load_thomson()
    if 'bohm' in what:
        plot_bohm_core_only(meas, see, ts)
        bohm_core_only_table(meas, see, ts)
    if 'scan' not in what:
        sys.exit()
    print('rings', np.round(1e3 * (meas['rings'] - cal.a0Tree), 1).tolist(), 'mm outside a0; north', np.round(meas['north'][0] / meas['north'][0][0], 3), 'south',
          np.round(meas['south'][0] / meas['south'][0][0], 3), '; total N, S', np.round(meas['total'], 1), 'J')
    results = {('Bohm everywhere', '-', 2.5e18): score('bohm_4_mainVessel_2.5e18', base + 'bohm_mv_scan/', meas, see, ts)}
    for key, (name, directory) in cases().items():
        if os.path.exists(mo.simulation_output_path(name, directory)):
            results[key] = score(name, directory, meas, see, ts)
        else:
            print('no output yet:', name)
    table(results)
    for mv in mvList:
        if any(k[2] == mv and k[0] in ('Bohm', 'Interchange') and k[1] for k in results):
            plot_heat(meas, results, ts, mv, f'260709_limiter_heat_same_sol_mainVessel_{mv:.3g}.png'.replace('e+', 'e'))
