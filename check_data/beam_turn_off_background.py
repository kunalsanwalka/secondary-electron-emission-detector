"""
Look for a plasma-made background on the SEE detectors (e.g. charge-exchange neutrals from the fast ions) right
after the NBI turns off.

When the beam turns off, any SEE signal that is left in the plasma shot, beyond what the beam's own turn-off tail
gives in the reference shot, comes from the plasma. The beam tail is removed with the reference shot scaled by the
ratio of the beam currents, as in experimental_data.py. The excess

    excess(t) = S_plasma(t) - S_ref(t) I_plasma(t) / I_ref(t)

is shown as a fraction of the plasma shot's own flat-top signal. During the beam it is f - 1 (negative, the
attenuation). After turn-off it is the background, as a fraction of the signal it would add to during the beam.

The reference tail is removed at the plasma shot's beam current, but the plasma attenuates the low-energy tail more
than the flat-top beam, so this overestimates the tail in the plasma shot: the excess is a lower bound.

Usage: python beam_turn_off_background.py -s SHOT [-r REF] [--tflat 5.5 7.0]
"""

import argparse
import pickle

import numpy as np
import MDSplus as mds
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 16})

dataDir = '/home/sanwalka/shinethru/data'
plotDir = '/home/sanwalka/shinethru/plots'

# Detectors with |vertical impact parameter| above this are in the vessel, the others are on the beam dump [mm]
inVesselImpactParam = 100

def bin_average(timeArr, signal, edges):
    """
    Average of signal in each bin between edges.
    """

    idx = np.digitize(timeArr, edges) - 1
    good = (idx >= 0) & (idx < len(edges) - 1)
    total = np.bincount(idx[good], weights=signal[good], minlength=len(edges) - 1)
    count = np.bincount(idx[good], minlength=len(edges) - 1)

    with np.errstate(invalid='ignore'):
        return total / count

def turn_off_excess(shotnum, refShotnum=None, tFlat=(5.5e-3, 7.0e-3), tBase=(-4e-3, -0.5e-3), binWidth=50e-6,
                    tWindow=None):
    """
    Excess SEE signal of the plasma shot over the current-scaled reference, around the beam turn-off.

    Returns
    -------
    out : dict
        'tCentres' [s], 'excess' [detector x bin] as a fraction of the plasma flat-top signal, 'detectors' (indices),
        'impactParams' [mm], 'inVessel', 'Ip', 'Ir' [A], 'density' [m^-2], 'tOff' [s], 'refShotnum'
    """

    with open(f'{dataDir}/{shotnum}.pkl', 'rb') as f:
        detDictList = pickle.load(f)

    tree = mds.Tree('wham', shotnum, 'READONLY')
    if refShotnum is None:
        refShotnum = int(tree.getNode('diag.shinethru.ref_shotnum').data())
    voltageNode = tree.getNode('nbi.v_beam')
    nbiTime = voltageNode.dim_of().data()
    voltage = voltageNode.data()
    currentNode = tree.getNode('nbi.i_beam')
    current = np.interp(nbiTime, currentNode.dim_of().data(), currentNode.data())
    try:
        densityNode = tree.getNode('diag.interferomtr.linedens')
        densityTime, density = densityNode.dim_of().data(), densityNode.data()
    except Exception:
        densityTime, density = None, None
    tree.close()

    refTree = mds.Tree('wham', refShotnum, 'READONLY')
    refCurrentNode = refTree.getNode('nbi.i_beam')
    refCurrent = np.interp(nbiTime, refCurrentNode.dim_of().data(), refCurrentNode.data())
    refTree.close()

    # End of the beam: the last time the voltage is above 5 kV
    tOff = nbiTime[voltage > 5e3][-1]

    if tWindow is None:
        tWindow = (tOff - 0.4e-3, tOff + 1.0e-3)
    edges = np.arange(tWindow[0], tWindow[1] + binWidth / 2, binWidth)
    tCentres = 0.5 * (edges[1:] + edges[:-1])

    Ip = bin_average(nbiTime, current, edges)
    Ir = bin_average(nbiTime, refCurrent, edges)

    detectors, impactParams, excess = [], [], []
    for i, detDict in enumerate(detDictList):

        if detDict['raw_node'] == 'nc':
            continue

        timeArr = detDict['time_arr']
        signals = []
        for key in ('raw_signal', 'ref_raw_signal'):
            signal = detDict[key] - np.mean(detDict[key][(timeArr >= tBase[0]) & (timeArr < tBase[1])])
            signals.append(signal)
        plasmaSignal, refSignal = signals

        flat = np.mean(plasmaSignal[(timeArr >= tFlat[0]) & (timeArr < tFlat[1])])

        with np.errstate(divide='ignore', invalid='ignore'):
            ex = (bin_average(timeArr, plasmaSignal, edges) - bin_average(timeArr, refSignal, edges) * Ip / Ir) / flat

        detectors.append(i)
        impactParams.append(detDict['impact_param_vertical'])
        excess.append(ex)

    impactParams = np.array(impactParams)

    out = {'tCentres': tCentres, 'excess': np.array(excess), 'detectors': np.array(detectors),
           'impactParams': impactParams, 'inVessel': np.abs(impactParams) > inVesselImpactParam,
           'Ip': Ip, 'Ir': Ir, 'tOff': tOff, 'refShotnum': refShotnum, 'density': None}

    if density is not None:
        out['density'] = bin_average(densityTime, density, edges)

    return out

def plot_turn_off_excess(shotnum, refShotnum=None, detectorsToDrop=(15,), saveplot=True, showPlot=True, **kwargs):
    """
    Plot the beam currents and line density, and the excess SEE signal of the in-vessel and beam dump detectors.
    """

    out = turn_off_excess(shotnum, refShotnum, **kwargs)
    t = (out['tCentres'] - out['tOff']) * 1e3

    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(12, 14), sharex=True, tight_layout=True)

    ax0.plot(t, out['Ip'], color='C0', linewidth=2, label=f'I$_{{beam}}$ #{shotnum}')
    ax0.plot(t, out['Ir'], color='C1', linewidth=2, label=f'I$_{{beam}}$ reference #{out["refShotnum"]}')
    ax0.set_ylabel('Beam current [A]')
    ax0.set_ylim(0, None)
    ax0.legend(loc='upper right')
    if out['density'] is not None:
        axN = ax0.twinx()
        axN.plot(t, out['density'], color='k', linewidth=2, linestyle='dashed')
        axN.set_ylabel(r'Interferometer $\int n \cdot dl$ [m$^{-2}$] (dashed)')
        axN.set_ylim(0, None)
    ax0.set_title(f'Shot #{shotnum}', loc='right')

    keep = ~np.isin(out['detectors'], detectorsToDrop)
    for ax, mask, title in ((ax1, keep & out['inVessel'], 'In-vessel detectors'),
                            (ax2, keep & ~out['inVessel'], 'Beam dump detectors')):
        order = np.argsort(out['impactParams'][mask])
        for k, j in enumerate(np.nonzero(mask)[0][order]):
            ax.plot(t, out['excess'][j], linewidth=2, marker='o', ms=4, color=plt.cm.viridis(k / max(mask.sum() - 1, 1)),
                    label=f"{out['impactParams'][j]/10:.1f} cm")
        ax.axhline(0, color='k', linewidth=1)
        ax.set_ylabel('Excess / flat-top signal')
        ax.set_title(title, loc='right')
        ax.set_ylim(-0.1, 0.35)
        ax.legend(loc='upper right', ncols=2, fontsize=11, title='Impact parameter')

    for ax in (ax0, ax1, ax2):
        ax.axvline(0, color='grey', linestyle='dotted', linewidth=2)
    ax2.set_xlabel('Time from beam turn-off (V < 5 kV) [ms]')

    if saveplot:
        savePath = f'{plotDir}/{shotnum}_beam_turn_off_background.png'
        fig.savefig(savePath, dpi=200)
        print(f'Saved plot to {savePath}')

    if showPlot:
        plt.show()

    return fig, out

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--shotnum', type=int, default=260709060)
    parser.add_argument('-r', '--refshot', type=int, default=None)
    parser.add_argument('--tflat', type=float, nargs=2, default=[5.5, 7.0], help='flat-top window [ms]')
    args = parser.parse_args()

    plot_turn_off_excess(args.shotnum, args.refshot, tFlat=(args.tflat[0] * 1e-3, args.tflat[1] * 1e-3))
