"""
The interchange drive of the reduced model's field and plasma (for the interchange scans in
reduced_mirror_model/interchange_scan/ and interchange_core_scan/).

The flute drive is kappa . grad(p), with kappa the field-line curvature. Panel (a): the flux surface r(z) = r0 / sqrt(b(z))
through the limiter radius a0, and its curvature kappa = -r''/(1 + r'^2)^(3/2) (> 0: concave towards the axis, bad
curvature for an outward-falling pressure), with b(z) = B(z)/B0 the end-plug field of the model (endplug_helpers.get_b_at_z,
copied here so that this script runs in the base environment), and the limiter position Z_lim. Paraxially kappa is
proportional to r0, so the drive on a flux surface is r |dp/dr| / p = G = -d ln p / d ln r up to a constant.
Panel (b): midplane density, total pressure p = n (T_i + T_e) (T_i = Ti_tot, fast ions included) and electron pressure of
a run, each over its value on axis. Panel (c): G of that run and of chosen runs of the interchange scans (local G, and
the 2D-averaged G the driver used, attribute interchange_G_final).
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import h5py

import reduced_model_vs_data as rmd

scanBase = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/'


def b_of_z(z, Rm, Lp, w, k):
    """B(z)/B0 of the end-plug field (endplug_helpers.get_b_at_z at z/Lp)."""
    u = np.abs(np.asarray(z, dtype=float)) / Lp
    return 1 + (Rm - 1) * (np.exp(-(np.abs(u - 1) / w) ** k) - np.exp(-w ** (-k))) / (1 - np.exp(-w ** (-k)))


def field_line_curvature(attrs, r0=None, n=8801):
    """z [m], r(z) [m], kappa(z) [1/m] (> 0 bad) of the flux surface through r0 (default a0) at the midplane."""
    Rm, Lp, w, k = (float(attrs[key]) for key in ('R_m', 'Lp', 'w', 'k'))
    r0 = float(attrs['a0']) if r0 is None else r0
    z = np.linspace(0.0, Lp, n)
    r = r0 / np.sqrt(b_of_z(z, Rm, Lp, w, k))
    dr = np.gradient(r, z)
    return z, r, -np.gradient(dr, z) / (1 + dr ** 2) ** 1.5


def midplane_profiles(simulationName, simulation_directory, timeToPlot):
    """R [m], n [m^-3], p [J/m^3], p_e [J/m^3], local G, and the attributes of a run at the output time nearest timeToPlot."""
    with h5py.File(rmd.simulation_output_path(simulationName, simulation_directory), 'r') as f:
        k = int(np.argmin(np.abs(f['t'][:] - timeToPlot)))
        R, n, Te, Ti = f['R'][:], f['ne'][k], f['Te'][k], f['Ti_tot'][k]          # T [keV]
        attrs = dict(f.attrs)
    p = n * (Ti + Te) * 1.602176634e-16
    pe = n * Te * 1.602176634e-16
    return R, n, p, pe, -np.gradient(np.log(p), np.log(R)), attrs


def plot_interchange_drive(baseRun, scanRuns=(), timeToPlot=0.6e-3, saveName=None, showPlot=True):
    """
    Panels (a)-(c) of the module docstring. baseRun: (simulationName, simulation_directory, label); scanRuns: the same
    for interchange runs, with an optional 4th element, the time [s] to take their local G at (default timeToPlot);
    their averaged G at the end of the run (interchange_G_final) is drawn dashed next to it.
    """

    R, n, p, pe, G, attrs = midplane_profiles(*baseRun[:2], timeToPlot)
    a0, zLim = float(attrs['a0']), float(attrs['Z_lim'])
    z, r, kappa = field_line_curvature(attrs)

    fig, axs = plt.subplots(1, 3, figsize=(24, 7.5), layout='constrained')
    ax = axs[0]
    ax.plot(z, kappa, color='C0', linewidth=3, label=r'$\kappa$ of the flux surface through $a_0$')
    ax.axhline(0, color='k', linewidth=1)
    ax.axvline(zLim, color='grey', linestyle='dashed', linewidth=2, label=f'limiter, Z = {zLim:.2f} m')
    ax.set_ylim(-3, 3)
    ax.set_xlabel('z [m]')
    ax.set_ylabel(r'Curvature $\kappa$ [1/m] (> 0: bad)')
    axr = ax.twinx()
    axr.plot(z, r, color='C1', linewidth=3)
    axr.set_ylim(0, None)
    axr.set_ylabel('Flux surface radius r [m]', color='C1')
    ax.legend(loc='lower left', fontsize=14)
    ax.set_title('(a) Field-line curvature')

    ax = axs[1]
    ax.plot(R, n / n[0], linewidth=3, label='n')
    ax.plot(R, p / p[0], linewidth=3, label=r'p = n (T$_i$ + T$_e$)')
    ax.plot(R, pe / pe[0], linewidth=3, label=r'p$_e$ = n T$_e$')
    ax.axvline(a0, color='grey', linestyle='dashed', linewidth=2)
    ax.set_ylim(0, None)
    ax.set_xlabel('Midplane radius [m]')
    ax.set_ylabel('Value / value on axis')
    ax.legend(fontsize=14)
    ax.set_title(f'(b) {baseRun[2]}, {timeToPlot*1e3:.1f} ms')

    ax = axs[2]
    ax.plot(R, G, color='k', linewidth=3, label=baseRun[2])
    for i, run in enumerate(scanRuns):
        name, directory, label = run[:3]
        Rs, _, _, _, Gs, att = midplane_profiles(name, directory, run[3] if len(run) > 3 else timeToPlot)
        ax.plot(Rs, Gs, color=f'C{i}', linewidth=3, label=f'{label} (local)')
        if 'interchange_G_final' in att and float(att.get('D_anom_width', 0.0)) > 0:
            ax.plot(Rs, np.asarray(att['interchange_G_final']), color=f'C{i}', linewidth=3, linestyle='dashed',
                    label=f"{label} (averaged, w = {float(att['D_anom_width'])*100:g} cm, end of run)")
    ax.axvline(a0, color='grey', linestyle='dashed', linewidth=2)
    ax.set_ylim(0, None)
    ax.set_xlabel('Midplane radius [m]')
    ax.set_ylabel(r'G = $-$d ln p / d ln r')
    ax.legend(fontsize=12)
    ax.set_title('(c) Interchange drive')

    if saveName:
        os.makedirs(rmd.plotDir, exist_ok=True)
        fig.savefig(os.path.join(rmd.plotDir, saveName), dpi=200)
        print(f'Saved plot to {os.path.join(rmd.plotDir, saveName)}')
    if showPlot:
        plt.show()

    zBad = z[kappa > 0]
    print(f'bad curvature for {zBad.min():.2f} < z < {zBad.max():.2f} m; int kappa dz / b: bad '
          f'{np.trapezoid(np.where(kappa > 0, kappa, 0) * (r / r[0]) ** 2, z):.3f}, good '
          f'{np.trapezoid(np.where(kappa < 0, kappa, 0) * (r / r[0]) ** 2, z):.3f} [1/m * m]; '
          f'up to the limiter: bad {np.trapezoid(np.where((kappa > 0) & (z <= zLim), kappa, 0) * (r / r[0]) ** 2, z):.3f}, '
          f'good {np.trapezoid(np.where((kappa < 0) & (z <= zLim), kappa, 0) * (r / r[0]) ** 2, z):.3f}')
    return fig


if __name__ == "__main__":

    base = ('Drr_ie_coeff_100', scanBase + 'radial_transport_scan_drr_none/', 'Reference (Drr_ie_coeff_100)')
    runs = [('interchange_10_crit_0.5_mainVessel_3e18', scanBase + 'interchange_scan/',
             r'C = 10, G$_c$ = 0.5, 3e18, everywhere, 0.6 ms'),
            ('interchange_100_crit_0.25_mainVessel_1.75e18', scanBase + 'interchange_core_scan/',
             r'C = 100, G$_c$ = 0.25, 1.75e18, core only, 2.4 ms', 2.4e-3)]
    runs = [r for r in runs if os.path.isfile(rmd.simulation_output_path(r[0], r[1]))]
    plot_interchange_drive(base, runs, saveName='interchange_drive.png')
