"""
Compare the SEE background estimated after the beam turns off (estimate_background() in
compare_to_reduced_model/reduced_model_shinethru_fraction.py) across several shots, and its effect on the measured
shine-through fraction.

For each shot it prints and plots
    - B/S: the background of each detector over its own flat-top signal (offset removed),
    - the symmetrized shine-through fraction at a chosen time, without the corrections (as experimental_data.py) and
      with the offset and background removed.

The per-shot turn-off plots are made with beam_turn_off_background.py.

Usage: python background_multi_shot.py
"""

import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/sanwalka/shinethru/compare_to_reduced_model')

import reduced_model_shinethru_fraction as rsf    # noqa: E402
import reduced_model_vs_data as rmd                # noqa: E402
import beam_turn_off_background as btob           # noqa: E402

plt.rcParams.update({'font.size': 16})

plotDir = '/home/sanwalka/shinethru/plots'

def shot_summary(shotnum, timeToPlot, detectorsToDrop, tFlat=(5.5e-3, 7.0e-3)):
    """
    Background and corrected/uncorrected shine-through fractions of one shot.

    Returns
    -------
    summary : dict
        'refShotnum', 'tOff' [s], 'detectors', 'impactParams' [mm], 'inVessel', 'BoverS' (all detectors with a
        signal), 'b' [mm] and 'fUncorrected', 'fCorrected' (symmetrized, detectors with data, sorted), 'tExp' [s]
    """

    nbi = rsf.load_nbi_data(shotnum)

    fractions = {}
    for label, kwargs in (('uncorrected', dict(subtractOffset=False, subtractBackground=False)),
                          ('corrected', dict())):
        detDictList, _ = rsf.load_measured_fraction(shotnum, detectorsToDrop=detectorsToDrop, nbi=dict(nbi), **kwargs)
        timeArr, attenuation, _, dataPresent = rmd.experimental_arrays(detDictList)
        idx = np.argmin(np.abs(timeArr - timeToPlot))
        b = np.array([detDict['impact_param_vertical'] for detDict in detDictList])[dataPresent]
        order = np.argsort(b)
        fractions[label] = np.exp(-attenuation[order, idx])
        tExp = timeArr[idx]

    # Background over the flat-top signal, for every detector with a signal (the corrected run holds it)
    detectors, impactParams, inVessel, BoverS = [], [], [], []
    for i, detDict in enumerate(detDictList):
        if detDict['raw_node'] == 'nc':
            continue
        timeArr = detDict['time_arr']
        flat = (np.mean(detDict['raw_signal'][(timeArr >= tFlat[0]) & (timeArr < tFlat[1])])
                - rsf.signal_offset(detDict, 'raw_signal'))
        detectors.append(i)
        impactParams.append(detDict['impact_param_vertical'])
        inVessel.append(np.abs(detDict['beam_pos'][1]) > rsf.inVesselImpactParam)
        BoverS.append(detDict['background'] / flat)

    return {'refShotnum': nbi['refShotnum'], 'tOff': rsf.beam_turn_off_time(nbi), 'detectors': np.array(detectors),
            'impactParams': np.array(impactParams), 'inVessel': np.array(inVessel), 'BoverS': np.array(BoverS),
            'b': np.sort(b), 'fUncorrected': fractions['uncorrected'], 'fCorrected': fractions['corrected'],
            'tExp': tExp}

def compare_shots(shotList, timeToPlot=6.45e-3, detectorsToDrop=(9, 13, 15), turnOffPlots=True, saveplot=True,
                  showPlot=True):
    """
    Summarize the background and its effect for every shot in shotList, and plot them.
    """

    summaries = {}
    for shotnum in shotList:
        print(f'\n===== {shotnum}')
        summaries[shotnum] = shot_summary(shotnum, timeToPlot, list(detectorsToDrop))
        if turnOffPlots:
            btob.plot_turn_off_excess(shotnum, detectorsToDrop=detectorsToDrop, saveplot=saveplot, showPlot=False)
            plt.close('all')

    #### Table

    first = summaries[shotList[0]]
    ivIdx = np.nonzero(first['inVessel'] & ~np.isin(first['detectors'], detectorsToDrop))[0]
    ivIdx = ivIdx[np.argsort(first['impactParams'][ivIdx])]

    print('\nB/S: background / flat-top signal of each in-vessel detector (detector index, impact parameter)')
    print(f"{'shot':>10} {'ref':>10} " + ' '.join(f"{first['detectors'][j]:>2}:{first['impactParams'][j]/10:5.1f}cm"
                                              for j in ivIdx) + '   max |B/S| beam dump')
    for shotnum, s in summaries.items():
        dump = np.max(np.abs(s['BoverS'][~s['inVessel'] & ~np.isin(s['detectors'], detectorsToDrop)]))
        print(f"{shotnum:>10} {s['refShotnum']:>10} " + ' '.join(f"{s['BoverS'][j]:>11.3f}" for j in ivIdx)
              + f'   {dump:.3f}')

    outer = np.abs(first['b']) > 100
    print(f"\nSymmetrized shine-through fraction at {first['tExp']*1e3:.2f} ms, outer chords: uncorrected -> corrected")
    print(f"{'shot':>10} " + ' '.join(f'{b/10:>13.1f}cm' for b in first['b'][outer]))
    for shotnum, s in summaries.items():
        o = np.abs(s['b']) > 100
        print(f'{shotnum:>10} ' + ' '.join(f'{u:6.3f}->{c:6.3f}' for u, c in zip(s['fUncorrected'][o], s['fCorrected'][o])))

    #### Plot

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12), tight_layout=True)

    for k, (shotnum, s) in enumerate(summaries.items()):
        color = f'C{k}'
        iv = s['inVessel'] & ~np.isin(s['detectors'], detectorsToDrop)
        ax1.plot(s['impactParams'][iv] / 10, s['BoverS'][iv], 'o', ms=10, color=color,
                 label=f"#{shotnum} (ref {s['refShotnum']})")

        o = np.abs(s['b']) > 100
        ax2.plot(s['b'][o] / 10, s['fUncorrected'][o], 'o', ms=10, markerfacecolor='none', color=color)
        ax2.plot(s['b'][o] / 10, s['fCorrected'][o], 'o', ms=10, color=color)

    ax1.axhline(0, color='k', linewidth=1)
    ax1.set_ylabel('Background / flat-top signal')
    ax1.set_xlabel('Impact parameter [cm]')
    ax1.set_title('In-vessel detectors', loc='right')
    ax1.legend(fontsize=12)

    ax2.plot([], [], 'o', ms=10, markerfacecolor='none', color='grey', label='Uncorrected')
    ax2.plot([], [], 'o', ms=10, color='grey', label='Offset and background removed')
    ax2.set_ylabel(f"Shine-thru fraction at {first['tExp']*1e3:.2f}ms")
    ax2.set_xlabel('Impact parameter [cm]')
    ax2.set_ylim(0, 1)
    ax2.legend(fontsize=12)

    if saveplot:
        savePath = f'{plotDir}/{shotList[0]}-{shotList[-1]}_background_summary.png'
        fig.savefig(savePath, dpi=200)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, summaries

if __name__ == '__main__':

    shotList = [260709060, 260709061, 260709062, 260709063, 260709071, 260709072, 260709073]

    compare_shots(shotList)
