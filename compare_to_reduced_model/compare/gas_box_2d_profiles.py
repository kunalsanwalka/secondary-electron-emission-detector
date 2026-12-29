"""
2D (r, z) ion density and electrostatic potential of the reduced model runs of a gas box neutral density scan at a
fixed main vessel neutral density (a row of coarse_dens_scan), to show how much the gas box changes the plasma.

The density ni_z and the axial potential phi_z are recorded along each flux surface (midplane radius R) from the
midplane to the mirror throat (0 <= Z <= L_p). The point (r, z) lies on the flux surface R = r sqrt(b(z)) (as in
model_output.density_interpolator()). The potential is given relative to the wall: the ambipolar potential
of the midplane, phi(R), plus the axial drop phi_z(R, Z) = e[Phi(Z) - Phi(0)].

Two figures are saved in paths.plotDir:
    <scan>_mainVessel_<n>_gas_box_scan_2d_t<t>ms.png        density and potential in (r, z), one row per run
    <scan>_mainVessel_<n>_gas_box_scan_profiles_t<t>ms.png  midplane radial and on-axis axial profiles
"""

import os
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, model_output as mo, plotting

scanDir = paths.scan_dir('coarse_dens_scan')


def load_run(simulationName, simulation_directory, timeToPlot=None):
    """
    Density and potential of one run at one time (the last one by default).

    Returns
    -------
    run : dict
        sim (model_output.load_simulation()), 't' [s], 'ni_z' and 'pot_z' [R x Z] in m^-3 and V (relative to the wall),
        'ne_mid' [R] and 'phi_mid' [R] in m^-3 and V, 'Z_GB' [m].
    """

    sim = mo.load_simulation(simulationName, simulation_directory)
    k = len(sim['t']) - 1 if timeToPlot is None else int(np.argmin(np.abs(sim['t'] - timeToPlot)))

    with h5py.File(mo.simulation_output_path(simulationName, simulation_directory), 'r') as f:
        phiMid = f['phi'][k] * 1e3          # keV -> V
        phiZ = f['phi_z'][k] * 1e3          # [R x Z]
        zGB = float(f.attrs['Z_GB'])

    return {'sim': sim, 't': sim['t'][k], 'ni_z': sim['ni_z'][k], 'pot_z': phiMid[:, None] + phiZ,
            'ne_mid': sim['ni_z'][k][:, 0], 'phi_mid': phiMid, 'Z_GB': zGB}


def rz_map(run, quantity, r, z):
    """
    quantity ('ni_z' or 'pot_z') on the (r, z) grid [len(r) x len(z)], NaN outside the modelled plasma.
    """

    sim = run['sim']
    data = run[quantity]

    # Innermost value held down to the axis, outermost out to the plasma edge
    rGrid = np.concatenate([[0.0], sim['R'], [sim['a_edge']]])
    data = np.concatenate([data[:1], data, data[-1:]], axis=0)

    interp = RegularGridInterpolator((rGrid, sim['Z']), data, bounds_error=False, fill_value=np.nan)

    rr, zz = np.meshgrid(r, z, indexing='ij')
    rMid = rr * np.sqrt(mo.mirror_ratio(zz, sim))

    return interp(np.column_stack((rMid.ravel(), zz.ravel()))).reshape(rr.shape)


def plot_gas_box_scan(mainVessel='2e18', gasBoxList=('1e15', '1e16', '1e17', '1e18', '1e19', '1e20', '1e21'),
                      simulation_directory=scanDir, timeToPlot=None, saveplot=True, showPlot=True):
    """
    Plot the (r, z) density and potential, and the midplane and on-axis profiles, of every gas box density of one
    main vessel density row of the scan, at one time (the last one by default).
    """

    names = [f'mainVessel_{mainVessel}_gasBox_{g}' for g in gasBoxList]
    runs = [load_run(n, simulation_directory, timeToPlot) for n in names]
    tPlot = runs[0]['t']

    sim0 = runs[0]['sim']
    r = np.linspace(0, sim0['a_edge'], 200)
    z = np.linspace(0, sim0['Lp'], 300)

    dens = [rz_map(run, 'ni_z', r, z) for run in runs]
    pot = [rz_map(run, 'pot_z', r, z) for run in runs]

    densMax = max(np.nanmax(d) for d in dens)
    potMax = max(np.nanmax(p) for p in pot)

    #### (r, z) maps, one row per gas box density, with a shared color scale per column

    fig, axs = plt.subplots(len(runs), 2, figsize=(16, 2.6 * len(runs)), sharex=True, sharey=True,
                            layout='constrained')

    for i, (run, g) in enumerate(zip(runs, gasBoxList)):
        meshD = axs[i, 0].pcolormesh(z, r, dens[i], vmin=0, vmax=densMax, shading='auto')
        meshP = axs[i, 1].pcolormesh(z, r, pot[i], vmin=0, vmax=potMax, cmap='plasma', shading='auto')
        for ax in axs[i]:
            ax.axvline(run['Z_GB'], color='w', linestyle='dashed', linewidth=1.5)
        axs[i, 0].set_ylabel(f'GB {g}\nr [m]')

    axs[0, 0].set_title(r'Ion density [m$^{-3}$]')
    axs[0, 1].set_title('Potential relative to the wall [V]')
    for ax in axs[-1]:
        ax.set_xlabel('z [m]')

    fig.colorbar(meshD, ax=axs[:, 0], label=r'n$_i$ [m$^{-3}$]', shrink=0.6)
    fig.colorbar(meshP, ax=axs[:, 1], label=r'e$\Phi$ [V]', shrink=0.6)
    fig.suptitle(f'{mo.scan_name(simulation_directory)}, main vessel {mainVessel} m$^{{-3}}$, '
                 f'gas box (GB) density scan, t = {tPlot*1e3:.2f} ms (dashed: gas box)')

    #### Midplane radial and on-axis axial profiles

    fig2, axs2 = plt.subplots(2, 2, figsize=(16, 11), layout='constrained')

    for run, g in zip(runs, gasBoxList):
        sim = run['sim']
        label = f'Gas box {g}'
        axs2[0, 0].plot(sim['R'], run['ne_mid'], linewidth=2, label=label)
        axs2[0, 1].plot(sim['R'], run['phi_mid'], linewidth=2, label=label)
        axs2[1, 0].plot(sim['Z'], run['ni_z'][0], linewidth=2, label=label)
        axs2[1, 1].plot(sim['Z'], run['pot_z'][0], linewidth=2, label=label)

    for ax in axs2[0]:
        ax.axvline(sim0['a0'], color='grey', linestyle='dashed')
        ax.set_xlabel('Midplane radius [m]')
    for ax in axs2[1]:
        ax.axvline(runs[0]['Z_GB'], color='grey', linestyle='dashed')
        ax.set_xlabel('z [m], innermost flux surface')

    axs2[0, 0].set_ylabel(r'Midplane n$_i$ [m$^{-3}$]')
    axs2[0, 1].set_ylabel(r'Midplane e$\Phi$ [V]')
    axs2[1, 0].set_ylabel(r'n$_i$ on axis [m$^{-3}$]')
    axs2[1, 1].set_ylabel(r'e$\Phi$ on axis [V]')
    for ax in axs2.flat:
        ax.set_ylim(0, None)
    axs2[0, 0].legend(fontsize=14)
    fig2.suptitle(f'{mo.scan_name(simulation_directory)}, main vessel {mainVessel} m$^{{-3}}$, '
                  f't = {tPlot*1e3:.2f} ms (dashed: limiter surface a$_0$ / gas box)')

    if saveplot:
        stem = (f'{mo.scan_name(simulation_directory)}_mainVessel_{mainVessel}_gas_box_scan'
                f'_{{}}_t{tPlot*1e3:.2f}ms.png')
        plotting.save_figure(fig, stem.format('2d'), dpi=300)
        plotting.save_figure(fig2, stem.format('profiles'), dpi=300)

    if showPlot:
        plt.show()

    return fig, fig2


if __name__ == '__main__':

    plt.rcParams.update({'font.size': 18})

    # Row of the best match in shine-through fraction, at the last time (every run is in steady state by then)
    plot_gas_box_scan(mainVessel='2e18')
