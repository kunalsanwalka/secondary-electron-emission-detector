"""
This script compares the radial shape of the H-alpha emission predicted by reduced mirror model simulations with that
measured by the H-alpha filtered AXUV array (DIODEARRAY2). The diodes are not absolutely calibrated, so only the
shape is compared: the measured and synthetic chord profiles are each normalized to their peak.

The H-alpha tells where the neutrals are excited and ionized, so it separates the two explanations of the model's
edge density peak: edge fueling that is stronger than in the experiment, or edge transport that is weaker.

Simulated emissivity, at each midplane radial bin of the simulation (as integrated_data_analysis/axuv_comparison.py
does for CQL3D)-
    eps = n_e n_H PEC_excit(n_e, T_e) + n_e n_i PEC_recom(n_e, T_e),   n_i = n_e
with n_e, T_e and the atomic neutral density n_H of the midplane KN1DC run (outputs ne, Te, nH), and the ADAS
n-resolved Balmer PECs (integrated_data_analysis/atomic_data.py). The emissivity is line-integrated along each AXUV
chord with axuv_comparison.line_integrate_emissivity(): it is held at its value of the outermost bin out to the edge
of the modelled plasma (a_edge) and is zero beyond it. The line integral of each chord is then weighted by the part of its
etendue that is not in the measured calibration, cos^3 of its angle from the camera axis (axuv.relative_etendue();
0.70 at the outermost chords). The measured signals are divided by S_eff (C_i0 in Shih et al., Rev. Sci. Instrum. 97,
073505 (2026)), the peak response of each diode to a laser through the full slit + filter + diode assembly: it holds the
diode responses and the projected slit area, cos(theta), but not the angular acceptance of the diode, cos^3(theta),
which the plasma fills. Not included: molecular neutrals (dissociative excitation), the beam and halo neutrals, and the
emission beyond a_edge.

The measured profiles, and why the outer AXUV chords do not see D-alpha, are in experiment/halpha_data.py.
"""

import os
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, model_output as mo, plotting
import axuv
from atomic_data import evaluate_pec, load_pec_table
from axuv_comparison import line_integrate_emissivity
from experiment import halpha_data, see_data


def simulated_emissivity(simulationName, simulation_directory, timeToPlot):
    """
    H-alpha emissivity at each midplane radial bin of a simulation, at the time closest to timeToPlot.

    Returns
    -------
    em : dict
        'R' [m], 'ne' [m^-3], 'Te' [eV], 'nH' [m^-3], 'excit', 'recom', 'total' [photons m^-3 s^-1], 'a_edge' [m],
        'a0' [m], 't' [s].
    """

    path = mo.simulation_output_path(simulationName, simulation_directory)
    with h5py.File(path, 'r') as f:
        t = f['t'][:]
        k = int(np.argmin(np.abs(t - timeToPlot)))
        R = f['R'][:]
        ne = f['ne'][k]
        Te = f['Te'][k] * 1e3
        nH = f['nH'][k]
        aEdge = float(f.attrs['a_edge'])
        a0 = float(f.attrs['a0'])

    pecTable = load_pec_table()
    excit = ne * nH * evaluate_pec(pecTable, 'excit', ne, Te)
    recom = ne * ne * evaluate_pec(pecTable, 'recom', ne, Te)

    return {'R': R, 'ne': ne, 'Te': Te, 'nH': nH, 'excit': excit, 'recom': recom, 'total': excit + recom,
            'a_edge': aEdge, 'a0': a0, 't': t[k]}


def synthetic_signal(em, impactParams):
    """
    Line-integrated H-alpha of each AXUV chord from simulated_emissivity(), weighted by the part of the etendue
    of the chord not in the calibration (module docstring). [photons m^-2 s^-1, times that relative etendue]
    """

    return (line_integrate_emissivity(em['R'], em['total'], em['a_edge'], impactParams,
                                      axuv.pinholePositions[halpha_data.diodeArrayNum])
            * axuv.relative_etendue(impactParams, halpha_data.diodeArrayNum))


def shape_error(meas, synth):
    """
    RMS relative difference between the measured profile and the synthetic one scaled to it (least squares over the
    kept chords), i.e. a shape-only comparison.
    """

    keep = meas['keep']
    m, s = meas['mean'][keep], synth[keep]
    scale = np.sum(m * s) / np.sum(s * s)
    return np.sqrt(np.mean(((scale * s - m) / m)**2))


def plot_halpha_comparison(meas, cases, saveName=None, showPlot=True):
    """
    Measured and synthetic H-alpha chord profiles (each normalized to its peak over the kept chords), with the
    simulated emissivity, neutral and electron density of each case.

    Parameters
    ----------
    meas : dict
        From measured_profile().
    cases : list of dict
        'label', 'simulationName', 'simulation_directory', 'timeToPlot' [s].
    saveName : str
        File name in paths.plotDir to save the figure to. Default is None (not saved).

    Returns
    -------
    fig : matplotlib.figure.Figure
    results : list of dict
        Per case: 'label', 'synthetic' (normalized), 'shapeError', 'em' (simulated_emissivity()).
    """

    b = meas['impactParams']
    keep = meas['keep']

    fig, axs = plt.subplots(2, 2, figsize=(22, 14), layout='constrained')
    axSig, axEm = axs[0]
    axNH, axNe = axs[1]

    axSig.errorbar(b[keep], meas['mean'][keep], yerr=meas['std'][keep], color='k', fmt='o', ms=10, elinewidth=3,
                   linestyle='dashed', linewidth=3,
                   label=f"AXUV DA2 H$_\\alpha$, mean of {len(meas['shots'])} shots, {meas['tExp']*1e3:.2f} ms "
                         f"(bars: shot-to-shot std)")
    axSig.plot(b[~keep], meas['mean'][~keep], 'o', color='k', markerfacecolor='none', ms=10,
               label='Chords left out (known bad)')

    results = []
    print(f"\n{'case':55s} shape error (rms rel., kept chords)")
    for i, case in enumerate(cases):
        em = simulated_emissivity(case['simulationName'], case['simulation_directory'], case['timeToPlot'])
        synth = synthetic_signal(em, b)
        synthNorm = synth / np.max(synth[keep])
        err = shape_error(meas, synth)
        results.append({'label': case['label'], 'synthetic': synthNorm, 'shapeError': err, 'em': em})
        print(f"{case['label']:55s} {err:.3f}")

        color = f'C{i}'
        label = f"{case['label']} ({em['t']*1e3:.2f} ms)"
        axSig.plot(b, synthNorm, color=color, linewidth=3, marker='s', ms=7, label=label)
        axEm.plot(em['R'], em['total'] / np.max(em['total']), color=color, linewidth=3, label=label)
        axNH.plot(em['R'], em['nH'], color=color, linewidth=3)
        axNe.plot(em['R'], em['ne'], color=color, linewidth=3)

    a0 = results[0]['em']['a0']
    aEdge = results[0]['em']['a_edge']
    for ax in (axEm, axNH, axNe):
        ax.axvline(a0, color='grey', linestyle='dashed')
        ax.axvline(aEdge, color='grey', linestyle='dotted')
        ax.set_xlabel('Midplane radius [m]')
        ax.set_xlim(0, 1.05 * aEdge)
    for x in (a0, -a0):
        axSig.axvline(x, color='grey', linestyle='dashed')

    axSig.set_ylabel(r'H$_\alpha$ chord signal / peak')
    axSig.set_xlabel('Impact parameter [m]')
    axSig.set_ylim(0, None)
    axSig.legend(fontsize=10, ncol=2, loc='center', bbox_to_anchor=(0.5, 0.43))
    axEm.set_ylabel(r'$\epsilon_{H_\alpha}$ / peak')
    axEm.set_ylim(0, None)
    axNH.set_ylabel(r'Atomic neutral density n$_H$ [m$^{-3}$]')
    axNH.set_yscale('log')
    axNe.set_ylabel(r'n$_e$ [m$^{-3}$]')
    axNe.set_ylim(0, None)
    axEm.set_title('Dashed: limiter surface a$_0$, dotted: edge of the modelled plasma', loc='right', fontsize=14)

    if saveName is not None:
        plotting.save_figure(fig, saveName, dpi=300)

    if showPlot:
        plt.show()

    return fig, results


midplaneDaFarPoint = np.array([-100.0, 0.0])   # a distant point on each chord, for line_integrate_emissivity() [m]


def synthetic_midplane_da(em, impactParams):
    """Line-integrated H-alpha along each (collimated, straight) midplane D-alpha chord. [photons m^-2 s^-1]"""

    return line_integrate_emissivity(em['R'], em['total'], em['a_edge'], impactParams, midplaneDaFarPoint)


def plot_midplane_da_comparison(meas, cases, saveName=None, showPlot=True):
    """
    Measured midplane D-alpha chord profile against the synthetic one of each case, both against |b|; the synthetic
    profile is scaled to the measured one by least squares over the kept chords (shape_error()).

    Returns
    -------
    fig, results (per case: 'label', 'synthetic' (scaled), 'shapeError', 'em')
    """

    b = meas['impactParams']
    keep = meas['keep']
    ab = np.abs(b)
    neg = b < 0

    fig, axs = plt.subplots(1, 2, figsize=(22, 9), layout='constrained')
    axSig, axEm = axs
    k = keep & ~neg
    axSig.errorbar(ab[k], meas['mean'][k], yerr=meas['std'][k], color='k', fmt='o', ms=11, elinewidth=3,
                   label=f"midplane D$_\\alpha$ fibers, mean of {len(meas['shots'])} shots, {meas['tExp']*1e3:.2f} ms "
                         f"(bars: shot-to-shot std)")
    k = keep & neg
    axSig.errorbar(ab[k], meas['mean'][k], yerr=meas['std'][k], color='k', fmt='D', ms=11, elinewidth=3,
                   label='same, chord on the other side ($b < 0$)')
    axSig.plot(ab[~keep], meas['mean'][~keep], 'o', color='k', markerfacecolor='none', ms=11,
               label='LOS_05/06 (one signal, stored twice) and LOS_07 (no signal): not fitted')

    results = []
    rr = np.linspace(0, 0.22, 221)
    print(f"\n{'case':55s} midplane D-alpha shape error (rms rel., kept chords)")
    for i, case in enumerate(cases):
        em = simulated_emissivity(case['simulationName'], case['simulation_directory'], case['timeToPlot'])
        synth = synthetic_midplane_da(em, b)
        m, s_ = meas['mean'][keep], synth[keep]
        scale = np.sum(m * s_) / np.sum(s_ * s_)
        err = shape_error(meas, synth)
        results.append({'label': case['label'], 'synthetic': scale * synth, 'shapeError': err, 'em': em})
        print(f"{case['label']:55s} {err:.3f}")
        color = f'C{i}'
        label = f"{case['label']} ({em['t']*1e3:.2f} ms), err {err:.3f}"
        curve = scale * synthetic_midplane_da(em, rr)
        axSig.plot(rr, curve, color=color, linewidth=3, label=label)
        axEm.plot(em['R'], em['total'] / np.max(em['total']), color=color, linewidth=3, label=label)

    a0 = results[0]['em']['a0']
    aEdge = results[0]['em']['a_edge']
    for ax in axs:
        ax.axvline(a0, color='grey', linestyle='dashed')
        ax.axvline(aEdge, color='grey', linestyle='dotted')
        ax.set_xlim(0, 1.05 * aEdge)
        ax.set_ylim(0, None)
    axSig.set_xlabel('|Impact parameter| [m]')
    axSig.set_ylabel(r'D$_\alpha$ chord signal / central chord')
    axSig.legend(fontsize=11, loc='lower left')
    axEm.set_xlabel('Midplane radius [m]')
    axEm.set_ylabel(r'$\epsilon_{H_\alpha}$ / peak')
    axEm.set_title('Dashed: limiter surface a$_0$, dotted: edge of the modelled plasma', loc='right', fontsize=14)

    if saveName is not None:
        plotting.save_figure(fig, saveName, dpi=300)
    if showPlot:
        plt.show()
    return fig, results


def plot_dalpha_run(axis, meas, simulationName, simulation_directory, timeToPlot, **lineStyle):
    """
    Draw the synthetic line-integrated D-alpha of one run against the impact parameter, scaled by least squares to the
    kept fiber and AXUV chords together.

    Returns
    -------
    (fibers, fibers + AXUV) : shape_error() against the kept fibers alone and against both.
    """

    em = simulated_emissivity(simulationName, simulation_directory, timeToPlot)
    both = meas['all']
    synth = synthetic_midplane_da(em, both['impactParams'])
    scale = np.sum(both['mean'] * synth) / np.sum(synth**2)
    rr = np.linspace(-em['a_edge'], em['a_edge'], 201)
    axis.plot(rr, scale * synthetic_midplane_da(em, rr), **lineStyle)

    return (shape_error(meas['fiber'], synthetic_midplane_da(em, meas['fiber']['impactParams'])),
            shape_error(both, synth))


def plot_dalpha_measured(axis, meas, legend=True, fontsize=14):
    """
    Draw the measured D-alpha: circles the fibers (open: the channels to be checked), diamonds the AXUV array (grey: the
    chords too steep for the filter; the three known bad channels are not drawn).
    """

    f, a = meas['fiber'], meas['axuv']
    style = {'elinewidth': 3, 'linestyle': 'none', 'zorder': 5}
    axis.errorbar(a['impactParams'][a['steep']], a['mean'][a['steep']], yerr=a['std'][a['steep']], color='0.7',
                  marker='D', ms=9, label='AXUV, too steep for the filter: ignore', **style)
    axis.errorbar(a['impactParams'][a['keep']], a['mean'][a['keep']], yerr=a['std'][a['keep']], color='k', marker='D',
                  ms=9, label='AXUV DA2', **style)
    axis.errorbar(f['impactParams'][f['keep']], f['mean'][f['keep']], yerr=f['std'][f['keep']], color='k', marker='o',
                  ms=11, label=f"Fibers (both: {len(f['shots'])} shots, {f['tExp']*1e3:.2f} ms)", **style)
    axis.plot(f['impactParams'][~f['keep']], f['mean'][~f['keep']], 'o', color='k', markerfacecolor='none', ms=11,
              zorder=5, label='Fibers to be checked, not fitted')
    axis.set_ylim(0, 2)
    if legend:
        axis.legend(loc='upper center', fontsize=fontsize)


if __name__ == "__main__":

    plt.rcParams.update({'font.size': 18})

    expTime = 6.45e-3
    scansDir = paths.scansDir

    meas = halpha_data.measured_profile(see_data.shotList27, expTime)

    cases = [{'label': 'Drr_ie_coeff_100 (reference)', 'simulationName': 'Drr_ie_coeff_100',
              'simulation_directory': scansDir + 'radial_transport_scan_drr_none/', 'timeToPlot': 0.6e-3},
             {'label': 'coarse mainVessel_2e18_gasBox_1e15', 'simulationName': 'mainVessel_2e18_gasBox_1e15',
              'simulation_directory': scansDir + 'coarse_dens_scan/', 'timeToPlot': 0.8e-3},
             {'label': 'D_ie edge 1000', 'simulationName': 'Drr_ie_coeff_edge_1000',
              'simulation_directory': scansDir + 'drr_ie_profile_scan/', 'timeToPlot': 0.6e-3},
             {'label': 'D_ie edge 2000, main vessel 3e18 (SEE best)', 'simulationName': 'edge_2000_mainVessel_3e18',
              'simulation_directory': scansDir + 'drr_ie_edge_mv_scan/', 'timeToPlot': 0.6e-3},
             {'label': 'D_ie edge 5000, main vessel 1e18', 'simulationName': 'edge_5000_mainVessel_1e18',
              'simulation_directory': scansDir + 'drr_ie_edge_mv_scan/', 'timeToPlot': 0.6e-3},
             {'label': 'Bohm C = 4, main vessel 2.5e18', 'simulationName': 'bohm_4_mainVessel_2.5e18',
              'simulation_directory': scansDir + 'bohm_mv_scan/', 'timeToPlot': 0.6e-3},
             {'label': 'Critical gradient C = 30, 0.5, main vessel 3e18',
              'simulationName': 'critgrad_30_crit_0.5_mainVessel_3e18',
              'simulation_directory': scansDir + 'anomalous_transport_scan/', 'timeToPlot': 0.6e-3}]

    plot_halpha_comparison(meas, cases, saveName=f'mean27_halpha_shape_exp{expTime*1e3:.2f}ms.png')

    # Midplane D-alpha fiber array: the best run of each explanation (notes, tab:fits) and the reference
    measDa = halpha_data.measured_midplane_da(see_data.shotList27, expTime)
    casesDa = [{'label': 'Reference (Drr_ie_coeff_100)', 'simulationName': 'Drr_ie_coeff_100',
                'simulation_directory': scansDir + 'radial_transport_scan_drr_none/', 'timeToPlot': 0.6e-3},
               {'label': 'Edge D_ie 1000, 3e18', 'simulationName': 'edge_1000_mainVessel_3e18',
                'simulation_directory': scansDir + 'drr_ie_edge_mv_scan/', 'timeToPlot': 0.6e-3},
               {'label': 'Critical gradient C 30, g_c 0.5, 3e18', 'simulationName': 'critgrad_30_crit_0.5_mainVessel_3e18',
                'simulation_directory': scansDir + 'anomalous_transport_scan/', 'timeToPlot': 0.6e-3},
               {'label': 'Bohm C 4, 2.5e18', 'simulationName': 'bohm_4_mainVessel_2.5e18',
                'simulation_directory': scansDir + 'bohm_mv_scan/', 'timeToPlot': 0.6e-3},
               {'label': 'Gyro-Bohm C 600, 2.5e18', 'simulationName': 'gyrobohm_600_mainVessel_2.5e18',
                'simulation_directory': scansDir + 'gyrobohm_scan/', 'timeToPlot': 0.6e-3},
               {'label': 'Interchange core only C 100, G_c 0.25, 1.75e18',
                'simulationName': 'interchange_100_crit_0.25_mainVessel_1.75e18',
                'simulation_directory': scansDir + 'interchange_core_scan/', 'timeToPlot': 2.4e-3},
               {'label': 'Interchange everywhere C 10, G_c 0.5, 3e18',
                'simulationName': 'interchange_10_crit_0.5_mainVessel_3e18',
                'simulation_directory': scansDir + 'interchange_scan/', 'timeToPlot': 0.6e-3},
               {'label': 'Hot wall neutrals 20 eV, 1e18', 'simulationName': 'TH_20eV_mainVessel_1e18',
                'simulation_directory': scansDir + 'kn1dc_energy_scan/', 'timeToPlot': 0.6e-3}]
    plot_midplane_da_comparison(measDa, casesDa, saveName=f'mean27_midplane_da_shape_exp{expTime*1e3:.2f}ms.png')
    halpha_data.plot_midplane_da_traces(see_data.shotList27, saveName='mean27_midplane_da_traces.png')
