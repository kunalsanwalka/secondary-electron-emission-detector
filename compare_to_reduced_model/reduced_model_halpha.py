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

CAVEAT (2026-12-21): the DA2 H-alpha filter (Baader 6.5 nm, CWL 656.3 nm) is an interference filter mounted in front of
the slit, parallel to the array, and was not in place for the bench calibration. Its passband moves to shorter
wavelength with the angle of incidence (= chord angle), so D-alpha reaches only the chords within ~10-12 deg of the
camera axis (halpha_filter.py); the outer chords record other light. The shape comparison here therefore does not test the models on the
outer chords; measured_dalpha() and plot_dalpha_run(), used by the scan figures, leave them out (see the notes, Sec. "The H-alpha filter and the angle of incidence"; axuv_calibration_figures.py).

Measured profile: the chord signals of each shot averaged over 1/rateKHz around the experimental time
(axuv.load_axuv_signal()), normalized to the peak of each shot, then averaged over the shots and normalized to the
peak again. By default the three central chords (file indices 8, 9, 10, b = -0.018, 0, +0.018 m) are left out of the
comparison: they are known bad channels (confirmed by the experimental team) and read 1.1-4x their neighbours in
every shot looked at. They are still plotted, as open circles.
"""

import os
import sys

import numpy as np
import h5py
import matplotlib.pyplot as plt

import reduced_model_vs_data as rmd
import halpha_filter as hf

# The AXUV data handling, chord geometry, line integral and PECs of integrated_data_analysis
integratedDataAnalysisDir = '/home/sanwalka/integrated_data_analysis'
if integratedDataAnalysisDir not in sys.path:
    sys.path.append(integratedDataAnalysisDir)

import axuv                                                     # noqa: E402
from axuv_comparison import line_integrate_emissivity           # noqa: E402
from atomic_data import load_pec_table, evaluate_pec            # noqa: E402

plt.rcParams.update({'font.size': 18})

# H-alpha filtered AXUV array
diodeArrayNum = 2

# Chords left out of the shape comparison (file order, see the module docstring)
defaultAxuvDetectorsToDrop = [8, 9, 10]

# The 27 plasma shots of 2026-07-09 used for the SEE mean
shotList27 = (list(range(260709060, 260709069)) + list(range(260709070, 260709079))
              + list(range(260709080, 260709089)))


def simulated_emissivity(simulationName, simulation_directory, timeToPlot):
    """
    H-alpha emissivity at each midplane radial bin of a simulation, at the time closest to timeToPlot.

    Returns
    -------
    em : dict
        'R' [m], 'ne' [m^-3], 'Te' [eV], 'nH' [m^-3], 'excit', 'recom', 'total' [photons m^-3 s^-1], 'a_edge' [m],
        'a0' [m], 't' [s].
    """

    path = rmd.simulation_output_path(simulationName, simulation_directory)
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
                                      axuv.pinholePositions[diodeArrayNum])
            * axuv.relative_etendue(impactParams, diodeArrayNum))


def measured_profile(shotList, expTime, rateKHz=10.0, axuvDetectorsToDrop=None):
    """
    Mean normalized H-alpha chord profile of several shots (module docstring). Every chord is kept here; the ones in
    axuvDetectorsToDrop are only flagged.

    Returns
    -------
    meas : dict
        'impactParams' [m], 'mean', 'std' (shot-to-shot), 'sem', each normalized to the peak of the kept chords;
        'keep' (False for the dropped chords), 'shots' (the shots used), 'tExp' [s].
    """

    if axuvDetectorsToDrop is None:
        axuvDetectorsToDrop = defaultAxuvDetectorsToDrop

    profiles, impactParams, shotsUsed = [], None, []
    for shotnum in shotList:
        axuv.generate_axuv_data(shotnum, diodeArrayNum)
        b, signal, _, _ = axuv.load_axuv_signal(shotnum, diodeArrayNum, expTime, rateKHz=rateKHz)
        if impactParams is None:
            impactParams = b
            # Kept chords, from the file order of the chords
            _, bFile, _, _ = axuv.load_axuv_raw_signal(shotnum, diodeArrayNum)
            dropped = np.isin(b, bFile[axuvDetectorsToDrop])
            keep = ~dropped
        elif not np.allclose(b, impactParams):
            print(f'Shot {shotnum}: different AXUV impact parameters, left out')
            continue
        profiles.append(signal / np.max(signal[keep]))
        shotsUsed.append(shotnum)

    profiles = np.array(profiles)
    mean = profiles.mean(axis=0)
    norm = np.max(mean[keep])

    return {'impactParams': impactParams, 'mean': mean / norm, 'std': profiles.std(axis=0) / norm,
            'sem': profiles.std(axis=0) / np.sqrt(len(profiles)) / norm, 'keep': keep, 'shots': shotsUsed,
            'tExp': expTime}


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
        File name in rmd.plotDir to save the figure to. Default is None (not saved).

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
        os.makedirs(rmd.plotDir, exist_ok=True)
        savePath = os.path.join(rmd.plotDir, saveName)
        fig.savefig(savePath, dpi=300)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, results


# ======================================================================================================================
# Midplane D-alpha fiber array (diag.midplane_da)
# ======================================================================================================================
# Eight collimated fibers, each onto its own diode behind an H-alpha filter at normal incidence: every chord is a single
# straight line of sight, with no etendue or filter-angle factor. The tree stores no relative calibration (units 'arb');
# equal gains are assumed (supported by the chords agreeing in the afterglow, 8-11 ms). Known problems (2026-12-21,
# shots 260709060-088): LOS_05 and LOS_06 are the same array (one signal stored twice, so which impact parameter it
# belongs to is unknown), and LOS_07 (b = 16 cm) is zero to within the noise.
midplaneDaDir = '/home/sanwalka/shinethru/data/midplane_da/'
midplaneDaBadChannels = [4, 5, 6]       # 0-indexed: LOS_05, LOS_06 (duplicate pair), LOS_07 (no signal)
midplaneDaFarPoint = np.array([-100.0, 0.0])   # a distant point on each chord, for line_integrate_emissivity() [m]


def load_midplane_da(shotnum, binWidth=1e-5):
    """
    Signals of the eight midplane D-alpha chords of one shot, averaged into bins of binWidth and with the pre-shot offset
    (-4.5 to -0.5 ms) removed. Cached in midplaneDaDir (the tree data are 80 MHz).

    Returns
    -------
    dict : 'b' impact parameters [m], 't' [s], 's' (8 x nt) [arb].
    """

    cache = os.path.join(midplaneDaDir, f'{shotnum}_midplane_da.npz')
    if os.path.exists(cache):
        f = np.load(cache)
        return {'b': f['b'], 't': f['t'], 's': f['s']}

    import MDSplus as mds
    tree = mds.Tree('wham', shotnum)
    b = np.asarray(tree.getNode('\\TOP.DIAG.MIDPLANE_DA:IMPACT_PARAM').data(), dtype=float) / 100.0
    sig = []
    for k in range(1, 9):
        node = tree.getNode(f'\\TOP.DIAG.MIDPLANE_DA:LOS_{k:02d}')
        y = np.asarray(node.data(), dtype=float)
        t = np.asarray(node.dim_of().data(), dtype=float)
        m = int(round(binWidth / (t[1] - t[0])))
        nb = len(t) // m
        sig.append(y[:nb * m].reshape(nb, m).mean(1))
    tb = t[:nb * m].reshape(nb, m).mean(1)
    sig = np.array(sig)
    pre = (tb > -4.5e-3) & (tb < -0.5e-3)
    sig = sig - sig[:, pre].mean(1)[:, None]

    os.makedirs(midplaneDaDir, exist_ok=True)
    np.savez(cache, b=b, t=tb, s=sig)
    return {'b': b, 't': tb, 's': sig}


def measured_midplane_da(shotList, expTime, window=1e-4, badChannels=None):
    """
    Mean midplane D-alpha chord profile of several shots: each shot averaged over window around expTime and normalized to
    its central chord (LOS_01, b = 1.3 cm), then averaged over the shots. The bad channels are kept but flagged.

    Returns
    -------
    dict : 'impactParams' [m], 'mean', 'std', 'keep', 'shots', 'tExp' (same keys as measured_profile()).
    """

    if badChannels is None:
        badChannels = midplaneDaBadChannels
    profiles, shots, b = [], [], None
    for shotnum in shotList:
        d = load_midplane_da(shotnum)
        w = np.abs(d['t'] - expTime) <= window / 2
        prof = d['s'][:, w].mean(1)
        profiles.append(prof / prof[0])
        shots.append(shotnum)
        b = d['b']
    profiles = np.array(profiles)
    keep = np.ones(len(b), dtype=bool)
    keep[badChannels] = False
    return {'impactParams': b, 'mean': profiles.mean(0), 'std': profiles.std(0), 'keep': keep, 'shots': shots,
            'tExp': expTime, 'profiles': profiles}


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
        os.makedirs(rmd.plotDir, exist_ok=True)
        savePath = os.path.join(rmd.plotDir, saveName)
        fig.savefig(savePath, dpi=300)
        print(f'Saved plot to {savePath}')
    if showPlot:
        plt.show()
    return fig, results


def plot_midplane_da_traces(shotList, saveName=None, showPlot=True, smooth=1e-4):
    """
    Mean over the shots of the midplane D-alpha chord signals against time (top) and their ratio to the central chord
    (bottom; where the central chord is above 10% of its flat-top value). Used to judge the relative gains: chords that
    agree in the afterglow (8-11 ms) have similar gains.
    """

    data = [load_midplane_da(sh) for sh in shotList]
    b = data[0]['b']
    t = data[0]['t']
    S = np.mean([d['s'] for d in data], axis=0)
    k = int(round(smooth / (t[1] - t[0])))
    n = len(t) // k
    tt = t[:n * k].reshape(n, k).mean(1)
    SS = S[:, :n * k].reshape(len(b), n, k).mean(2)

    fig, axs = plt.subplots(2, 1, figsize=(16, 13), sharex=True, layout='constrained')
    for i in range(len(b)):
        style = '--' if i in midplaneDaBadChannels else '-'
        axs[0].plot(tt * 1e3, SS[i], style, linewidth=2.5, label=f'LOS_{i+1:02d}, b = {b[i]*100:+.1f} cm')
    ref = SS[0]
    ok = ref > 0.1 * np.max(ref)
    for i in range(1, len(b)):
        if i == 6:
            continue
        style = '--' if i in midplaneDaBadChannels else '-'
        axs[1].plot(tt[ok] * 1e3, SS[i][ok] / ref[ok], style, color=f'C{i}', linewidth=2.5,
                    label=f'b = {b[i]*100:+.1f} cm')
    axs[0].set_ylabel('Signal, pre-shot offset removed [arb]')
    axs[0].legend(fontsize=13, ncol=2)
    axs[0].set_title(f'Midplane D$_\\alpha$ fibers, mean of {len(shotList)} shots '
                     '(dashed: LOS_05 = LOS_06, LOS_07)', fontsize=16)
    axs[1].set_ylabel('Ratio to the central chord (b = 1.3 cm)')
    axs[1].set_xlabel('Time [ms]')
    axs[1].set_ylim(0, 1.5)
    axs[1].set_xlim(0, 13)
    axs[1].legend(fontsize=13, ncol=2)
    for ax in axs:
        ax.axvline(6.45, color='grey', linestyle='dotted')

    if saveName is not None:
        os.makedirs(rmd.plotDir, exist_ok=True)
        savePath = os.path.join(rmd.plotDir, saveName)
        fig.savefig(savePath, dpi=200)
        print(f'Saved plot to {savePath}')
    if showPlot:
        plt.show()
    return fig


# ======================================================================================================================
# D-alpha rows for the scan figures
# ======================================================================================================================

def measured_dalpha(expTime=6.45e-3, shotList=None):
    """
    The two measured D-alpha chord profiles on one footing, for the scan figures (plot_dalpha_run(),
    plot_dalpha_measured()): both as the line-integrated emission of the chord, relative to the central fiber.
        fibers (measured_midplane_da()) : as measured.
        AXUV DA2 (measured_profile())   : divided by cos^3(theta) (axuv.relative_etendue()) and, for the chords that see
            D-alpha, by the filter transmission (halpha_filter.py), whose range over n_eff = 1.8-2.0 is added to the
            error bar. Its gain relative to the fibers is not known: one factor, from a least-squares match of the usable
            AXUV chords to the fiber profile interpolated linearly in b between the fibers that are kept.

    Returns
    -------
    dict : 'fiber', 'axuv', each with 'impactParams' [m], 'mean', 'std', 'keep', 'shots', 'tExp'; 'axuv' also 'theta' [deg]
        from the camera axis, 'transmission' (D-alpha, relative to the axis), 'bad' (known bad channels) and 'steep'
        (transmission below halpha_filter.minTransmission: does not see D-alpha). 'all': the kept chords of both together.
    """

    shotList = shotList27 if shotList is None else shotList
    fiber = measured_midplane_da(shotList, expTime)
    ax = measured_profile(shotList, expTime)
    b = ax['impactParams']
    ax['theta'] = np.degrees(axuv.chord_angles_from_camera_axis(b, diodeArrayNum))
    ax['transmission'] = hf.relative_chord_transmission(ax['theta'])
    ax['bad'] = ~ax['keep']
    ax['steep'] = ax['transmission'] < hf.minTransmission
    ax['keep'] = ~ax['bad'] & ~ax['steep']

    T = np.where(ax['steep'], 1.0, ax['transmission'])
    low, high = (hf.relative_chord_transmission(ax['theta'], n) for n in (hf.nEffList[0], hf.nEffList[-1]))
    relT = np.where(ax['steep'], 0.0, np.abs(high - low) / 2 / T)
    factor = 1 / (axuv.relative_etendue(b, diodeArrayNum) * T)
    ax['mean'], ax['std'] = ax['mean'] * factor, np.hypot(ax['std'], ax['mean'] * relT) * factor

    order = np.argsort(fiber['impactParams'][fiber['keep']])
    k = ax['keep']
    ref = np.interp(b[k], fiber['impactParams'][fiber['keep']][order], fiber['mean'][fiber['keep']][order])
    gain = np.sum(ref * ax['mean'][k]) / np.sum(ax['mean'][k]**2)
    ax['mean'], ax['std'] = gain * ax['mean'], gain * ax['std']

    both = {key: np.concatenate([d[key][d['keep']] for d in (fiber, ax)]) for key in ('impactParams', 'mean', 'std')}
    both['keep'] = np.ones(len(both['mean']), dtype=bool)
    return {'fiber': fiber, 'axuv': ax, 'all': both}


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

    expTime = 6.45e-3
    scansDir = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/'

    meas = measured_profile(shotList27, expTime)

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
    measDa = measured_midplane_da(shotList27, expTime)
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
    plot_midplane_da_traces(shotList27, saveName='mean27_midplane_da_traces.png')
