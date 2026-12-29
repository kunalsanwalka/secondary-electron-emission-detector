"""
Shot 260710099: the beam tripped at 3.3 ms while the ECH stayed on until 8.1 ms. Compared with the shots before and after it
(beam until 8.07 ms). Tree opened read-only."""

import os
import sys

import MDSplus as mds
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import plotting

shots = {260710098: 'C0', 260710099: 'C3', 260710100: 'C2'}
signals = [('nbi.i_beam', 'NBI [A]', 1), ('\\TOP.ECH.ECH_PROC.GYROTRON_I:SIGNAL', 'Gyrotron [A]', 1),
           ('\\FLUXLOOPS::TOP:FL1', 'Flux loop 1 [mWb]', 1e3), ('\\INTERFEROMTR::TOP:DEC_LINEDENS', r'Line density [10$^{18}$ m$^{-2}$]', 1e-18)]


def load(shot, node, dt=0.02):
    """-> time [ms] and the signal, averaged over dt [ms], with the level before the shot removed."""

    n = mds.Tree('wham', shot, 'READONLY').getNode(node)
    y, t = np.asarray(n.data(), float), np.asarray(n.dim_of().data(), float)
    k = min(len(t), len(y))
    t, y = t[:k] * 1e3, y[:k]
    y = y - y[(t > -2) & (t < 0)].mean()
    edges = np.arange(0, 12 + dt, dt)
    i = np.digitize(t, edges)
    keep = (i > 0) & (i < len(edges))
    count = np.bincount(i[keep], minlength=len(edges))[1:]
    return edges[:-1] + dt / 2, np.bincount(i[keep], y[keep], len(edges))[1:] / np.maximum(count, 1)


if __name__ == "__main__":
    plt.rcParams.update({'font.size': 20})
    fig, axs = plt.subplots(4, 1, figsize=(14, 18), sharex=True, layout='constrained')
    for ax, (node, label, factor) in zip(axs, signals):
        for shot, color in shots.items():
            t, y = load(shot, node)
            ax.plot(t, factor * y, color=color, linewidth=3 if shot == 260710099 else 2, label=str(shot))
            if 'FL1' in node:
                at = lambda x: factor * y[abs(t - x) < 0.05].mean()
                print(shot, 'FL1 at 3.1, 3.3, 3.5, 3.7, 4, 4.5 ms:', [round(at(x), 3) for x in (3.1, 3.3, 3.5, 3.7, 4, 4.5)])
        ax.axvline(3.25, color='grey', linestyle='dotted')
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    axs[0].legend(fontsize=16)
    axs[-1].set_xlabel('Time [ms]')
    axs[-1].set_xlim(0, 12)
    plotting.save_figure(fig, '260710099_beam_trip.png', dpi=100)
