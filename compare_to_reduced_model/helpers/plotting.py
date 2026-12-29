"""
Drawing that several comparison scripts share: the measured points, and saving.
"""

import os

from helpers import paths

elaColor, probeColor = 'C3', 'C4'     # Thomson is black


def plot_measured_density(ax, ts, ela, scaleR=1):
    """Thomson n_e (black circles) and ELA n (red squares) on a midplane density axis; scaleR 100 for an axis in cm."""

    r, y, s = ts['ne']
    ax.errorbar(scaleR * r, y, yerr=s, color='k', fmt='o', ms=11, elinewidth=3,
                label=f"Thomson n$_e$ (260710, 37 shots, {ts['t']*1e3:.2f} ms)")
    r, y, s = ela['ne']
    ax.errorbar(scaleR * r, y, yerr=s, color=elaColor, fmt='s', ms=11, elinewidth=3, label=f"ELA n (260709, 34 shots, {ela['t']*1e3:g} ms)")


def plot_measured_temperature(ax, ts, ela, scaleR=1):
    """Thomson (black circles) and ELA (red squares) T_e on a midplane T_e axis in eV."""

    r, y, s = ts['Te']
    ax.errorbar(scaleR * r, y, yerr=s, color='k', fmt='o', ms=11, elinewidth=3, label=f"Thomson T$_e$ (260710, {ts['t']*1e3:.2f} ms)")
    r, y, s = ela['Te']
    ax.errorbar(scaleR * r, y, yerr=s, color=elaColor, fmt='s', ms=11, elinewidth=3, label=f"ELA T$_e$ = V*/5 (260709, {ela['t']*1e3:g} ms)")
    ax.set_ylim(0, 80)


def plot_probe_temperature(ax, probe, scaleR=1):
    """Triple probe T_e (purple triangles) on a T_e axis in eV."""

    r, y, s = probe['Te']
    ax.errorbar(scaleR * r, y, yerr=s, color=probeColor, fmt='^', ms=11, elinewidth=3, label=f"Triple probe T$_e$ (260622, {1e3 * probe['t']:g} ms)")


def plot_measured_points(ax, x, y, sigmaThick, sigmaThin, label=None):
    """Points measured by the SEE array: black, joined by a dashed line, with thick and thin error bars."""

    ax.plot(x, y, color='k', linewidth=3, linestyle='dashed')
    ax.errorbar(x, y, yerr=sigmaThick, color='k', fmt='o', ms=10, elinewidth=7)
    ax.errorbar(x, y, yerr=sigmaThin, color='k', fmt='o', ms=10, elinewidth=3, label=label)


def plot_measured_fraction(ax, md):
    """The measured shine-through fraction (see_data.average_measured_at_time() or measured_at_time())."""

    plot_measured_points(ax, md['impactParams'], md['measured'], md['sigmaThick'], md['sigmaThin'], label=md['label'])


def plot_limiter_radius(ax, a0, **kwargs):
    """Grey dashed lines at +-a0, the midplane radius of the limiter flux surface."""

    for x in (a0, -a0):
        ax.axvline(x, color='grey', linestyle='dashed', **kwargs)


def save_figure(fig, saveName, dpi=200, **kwargs):
    """Save a figure as saveName in paths.plotDir."""

    os.makedirs(paths.plotDir, exist_ok=True)
    savePath = os.path.join(paths.plotDir, saveName)
    fig.savefig(savePath, dpi=dpi, **kwargs)
    print(f'Saved plot to {savePath}')
