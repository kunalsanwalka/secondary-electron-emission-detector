"""
The measured H-alpha profiles: the filtered AXUV array (DIODEARRAY2) and the midplane D-alpha fibers.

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

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, plotting
import axuv
from experiment import halpha_filter as hf, see_data

# H-alpha filtered AXUV array
diodeArrayNum = 2

# Chords left out of the shape comparison (file order, see the module docstring)
defaultAxuvDetectorsToDrop = [8, 9, 10]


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


# ======================================================================================================================
# Midplane D-alpha fiber array (diag.midplane_da)
# ======================================================================================================================
# Eight collimated fibers, each onto its own diode behind an H-alpha filter at normal incidence: every chord is a single
# straight line of sight, with no etendue or filter-angle factor. The tree stores no relative calibration (units 'arb');
# equal gains are assumed (supported by the chords agreeing in the afterglow, 8-11 ms). Known problems (2026-12-21,
# shots 260709060-088): LOS_05 and LOS_06 are the same array (one signal stored twice, so which impact parameter it
# belongs to is unknown), and LOS_07 (b = 16 cm) is zero to within the noise.
midplaneDaDir = paths.dataDir + 'midplane_da/'
midplaneDaBadChannels = [4, 5, 6]       # 0-indexed: LOS_05, LOS_06 (duplicate pair), LOS_07 (no signal)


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
        plotting.save_figure(fig, saveName, dpi=200)
    if showPlot:
        plt.show()
    return fig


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

    shotList = see_data.shotList27 if shotList is None else shotList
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
