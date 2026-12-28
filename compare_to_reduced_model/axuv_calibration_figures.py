"""
Cartoons of the AXUV bench calibration and of the chord etendue, for the notes (analysis_notes/see_outer_chord_notes.tex,
Sec. "AXUV measurement").

The calibration factor of each chord, C_i0 (S_eff in the AXUV processing; Shih et al., Rev. Sci. Instrum. 97, 073505
(2026)), is the PEAK of the diode's response to a collimated laser swept in angle through the slit + diode assembly (for
DA2 without its H-alpha filter). A collimated beam at angle theta from the camera axis puts a power proportional to the projected slit width,
s cos(theta), through the slit, and the line image (width s on the array) lands inside the diode at the peak, so the
peak is ~ eta_i cos(theta_i), with eta_i the diode, cable and resistor response. The plasma is an extended source: each
diode collects every direction in its angular acceptance, i.e. the AREA under the response curve, which is the peak
times the angular width of the diode, w cos^2(theta) / L in the fan plane (the diode is at L tan(theta) on the flat
array) and h cos(theta) / L along the slit (the diode is L / cos(theta) from the slit). Dividing by the peak therefore
leaves cos^3(theta) (axuv.relative_etendue() in integrated_data_analysis).

Figures (in rmd.plotDir):
    axuv_bench_calibration.png   - the bench (top view) and model response curves, peak ~ cos, width ~ cos^2
    axuv_laser_vs_plasma.png     - collimated laser vs plasma light through the slit
    axuv_cos3_geometry.png       - the fan-plane and along-slit geometry, and cos, cos^3, cos^4 against the DA2 table
    axuv_halpha_filter_angle.png - the angle shift of the H-alpha interference filter of DA2 and its D-alpha
                                   transmission against the chord angle, with the measured DA2 profile
    halpha_filter_neff.png       - n_eff from the rings of Baader's Figs. 3 and 2a, and the centre wavelength of the
                                   passband against the angle of incidence

The H-alpha filter of DA2 (Baader H-alpha 6.5 nm CMOS-optimized: CWL 656.3 nm, FWHM 6.5 nm, "> f/3.4", 31 mm x 2 mm) is
mounted in front of the slit, parallel to the diode array, and was NOT in place during the 532 nm bench calibration.
It is an interference filter: its passband moves to shorter wavelength as lambda_c(theta) = lambda_0
sqrt(1 - sin^2(theta) / n_eff^2) with the angle of incidence theta, which for chord theta_i (and a ray at psi along the
slit) is cos(theta) = cos(theta_i) cos(psi). Baader's whitepaper 'Narrowband filters on astronomical telescopes' (2022)
gives this formula (its Eq. 1) and, in its Figs. 3 and 2a, the passband at normal incidence and summed over the rings of an
f/2.5 and an f/4 cone, from which n_eff = 1.92. The digitized curves and the transmission functions are in
halpha_filter.py.

The slit (200 um x 3 mm) and L = 25 mm are from the paper; the diode width w = 0.9 mm is illustrative (about the width
of the calibration curves of the paper's Fig. 4). The cartoons are not to scale.
"""

import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Ellipse, Polygon, FancyBboxPatch

import halpha_filter as hf

plotDir = '/home/sanwalka/shinethru/plots/reduced_model/'

# DA2 calibration table (axuv_postprocessing/axuv_read.py in shinethru/axuv_scripts): chord angles from the camera
# axis [deg] and peak calibration signals S_eff, in file order
D2_angles = np.array([22.05, 19.56, 17.01, 14.58, 12.01, 9.37, 6.7, 4.0, 1.29, -1.49,
                      -4.27, -7.01, -9.77, -12.46, -15.06, -17.7, -20.12, -22.8, -24.99, -27.21])
D2_seff = np.array([0.76814526, 0.78068402, 0.79688044, 0.86612483, 0.82181614, 0.82677999, 0.82278266, 0.83250041,
                    0.81204191, 0.85302393, 0.85014532, 0.82596381, 0.86456005, 0.82225204, 0.83754074, 0.81672052,
                    0.79657567, 0.74485527, 0.74341613, 0.75179168])

# Assembly dimensions [mm]
L = 25.0        # slit to diode array (paper)
s = 0.2         # slit width (paper)
w = 0.9         # diode width in the fan direction (illustrative)


def model_response(thetaDeg, diodeThetaDeg):
    """
    Response of a diode centred at L tan(diodeTheta) on a flat array to a collimated beam at angle theta, per unit
    irradiance and slit length: projected slit width s cos(theta) times the fraction of the line image (width s on the
    array, centred at L tan(theta)) that lands on the diode. [mm]
    """

    th = np.radians(thetaDeg)
    xc = L * np.tan(th)
    xd = L * np.tan(np.radians(diodeThetaDeg))
    overlap = np.clip(np.minimum(xc + s / 2, xd + w / 2) - np.maximum(xc - s / 2, xd - w / 2), 0, None)
    return s * np.cos(th) * overlap / s


def plot_bench_calibration(saveName='axuv_bench_calibration.png'):
    """
    (a) Top view of the bench: the assembly at the centre of a rotation stage, the laser on an arm. (b) Model response
    of a few diodes against the laser angle: the peak falls as cos(theta), the width as cos^2(theta).
    """

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={'width_ratios': [1, 1.25]})

    # (a) Bench, top view
    ax.add_patch(Circle((0, 0), 4.2, facecolor='0.92', edgecolor='0.5'))
    ax.add_patch(Circle((0, 0), 0.08, color='k'))
    # Assembly: slit plate at x = 0, diode array behind it at x = -1.2 (light travels in -x)
    ax.add_patch(Rectangle((-1.5, -0.9), 1.5, 1.8, facecolor='white', edgecolor='k'))
    ax.plot([0, 0], [-0.9, -0.08], color='goldenrod', lw=4)
    ax.plot([0, 0], [0.08, 0.9], color='goldenrod', lw=4)
    ax.plot([-1.2, -1.2], [-0.75, 0.75], color='tab:blue', lw=6)
    ax.text(0.15, -1.3, 'slit (Au, 200 µm)', fontsize=10)
    ax.text(-2.2, 1.15, 'diode array', fontsize=10)
    # Laser on the arm at angle thetaP from the camera axis (+x)
    thP = np.radians(25)
    rL = 5.6
    lx, ly = rL * np.cos(thP), rL * np.sin(thP)
    ax.add_patch(Polygon([[lx + 0.5 * np.cos(thP) - 0.3 * np.sin(thP), ly + 0.5 * np.sin(thP) + 0.3 * np.cos(thP)],
                          [lx + 0.5 * np.cos(thP) + 0.3 * np.sin(thP), ly + 0.5 * np.sin(thP) - 0.3 * np.cos(thP)],
                          [lx - 0.5 * np.cos(thP) + 0.3 * np.sin(thP), ly - 0.5 * np.sin(thP) - 0.3 * np.cos(thP)],
                          [lx - 0.5 * np.cos(thP) - 0.3 * np.sin(thP), ly - 0.5 * np.sin(thP) + 0.3 * np.cos(thP)]],
                         facecolor='tab:green', edgecolor='k'))
    ax.text(lx + 0.4, ly + 0.5, '532 nm laser\non the arm', fontsize=10)
    # Collimated beam, wider than the slit, aimed at the slit (the centre of rotation)
    for off in np.linspace(-0.25, 0.25, 6):
        x0, y0 = lx - 0.5 * np.cos(thP) - off * np.sin(thP), ly - 0.5 * np.sin(thP) + off * np.cos(thP)
        x1, y1 = -off * np.sin(thP), off * np.cos(thP)
        ax.plot([x0, x1], [y0, y1], color='tab:green', lw=1)
    # Through the slit, on to the array
    ax.plot([0, -1.2], [0, -1.2 * np.tan(thP)], color='tab:green', lw=2)
    ax.plot([0, 3.6], [0, 0], 'k--', lw=0.8)
    ax.text(3.0, -0.35, 'camera axis', fontsize=9)
    arc = np.linspace(0, thP, 30)
    ax.plot(2.6 * np.cos(arc), 2.6 * np.sin(arc), 'k', lw=0.8)
    ax.text(2.75, 0.45, r"$\theta'$", fontsize=13)
    arc = np.linspace(np.radians(-60), np.radians(-20), 30)
    ax.annotate('', xy=(4.5 * np.cos(arc[-1]), 4.5 * np.sin(arc[-1])), xytext=(4.5 * np.cos(arc[-2]), 4.5 * np.sin(arc[-2])),
                arrowprops=dict(arrowstyle='->'))
    ax.plot(4.5 * np.cos(arc), 4.5 * np.sin(arc), 'k', lw=1)
    ax.text(2.2, -4.6, 'stage rotates: the laser\nstays on the slit, $\\theta\'$ varies', fontsize=10)
    ax.set_xlim(-4.5, 7.6)
    ax.set_ylim(-5.0, 5.6)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('(a) Bench calibration, top view (not to scale)')

    # (b) Model response curves of a few diodes
    thetaP = np.linspace(-32, 32, 6401)
    for th in [0.0, 12.0, 20.0, 27.0]:
        r = model_response(thetaP, th)
        line, = bx.plot(thetaP, r / s, label=fr'diode at $\theta_i$ = {th:.0f}°')
        k = np.argmax(r)
        bx.plot(thetaP[k], r[k] / s, 'o', color=line.get_color())
    th = np.linspace(-32, 32, 200)
    bx.plot(th, np.cos(np.radians(th)), 'k--', lw=1, label=r'$\cos\theta$: peak = $C_{i0}$')
    bx.set_xlabel(r"Laser angle from the camera axis $\theta'$ [deg]")
    bx.set_ylabel('Diode signal / signal of the axial diode at its peak')
    bx.set_ylim(0, 1.45)
    bx.set_xlim(-5, 32)
    bx.legend(loc='upper right', fontsize=9)
    bx.text(-4.5, 1.4, r'peak $\propto \cos\theta_i$,   width $\Delta\theta_i \approx w\cos^2\theta_i/L$,'
            '\n' r'area $\propto \cos^3\theta_i$ (fan plane)', fontsize=10, va='top')
    bx.set_title('(b) Response to the laser (model, $s$ = 0.2 mm, $w$ = 0.9 mm, $L$ = 25 mm)')

    fig.tight_layout()
    fig.savefig(os.path.join(plotDir, saveName), dpi=200)
    print(f'Saved plot to {os.path.join(plotDir, saveName)}')
    plt.close(fig)


def draw_camera(ax, Lc, sc, wc, pitch, nDiodes, highlight):
    """Slit plate along y = 0 (opening sc wide at x = 0) and a flat diode array along y = -Lc."""

    ax.plot([-4.5, -sc / 2], [0, 0], color='goldenrod', lw=4)
    ax.plot([sc / 2, 4.5], [0, 0], color='goldenrod', lw=4)
    xs = (np.arange(nDiodes) - (nDiodes - 1) / 2) * pitch
    for j, x in enumerate(xs):
        ax.add_patch(Rectangle((x - wc / 2, -Lc - 0.25), wc, 0.25,
                               facecolor='tab:blue' if j == highlight else '0.75', edgecolor='k', lw=0.5))
    return xs


def plot_laser_vs_plasma(saveName='axuv_laser_vs_plasma.png'):
    """
    The same camera (fan plane) lit by (a) a collimated laser at one angle and (b) the plasma, which sends light into
    every direction of the acceptance of each diode.
    """

    Lc, sc, wc, pitch, nD = 5.0, 0.25, 0.8, 1.0, 9
    hi = 6
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.5))

    # (a) Collimated laser
    ax = axs[0]
    xs = draw_camera(ax, Lc, sc, wc, pitch, nD, hi)
    th = np.arctan(xs[hi] / Lc)
    d = np.array([np.sin(th), -np.cos(th)])          # direction of travel
    perp = np.array([np.cos(th), np.sin(th)])
    for off in np.linspace(-0.9, 0.9, 15):
        p0 = off * perp - 5.5 * d
        # rays hit the plate at y = 0
        t0 = -p0[1] / d[1]
        hit = p0 + t0 * d
        passes = abs(hit[0]) < sc / 2
        if passes:
            tEnd = (-Lc - p0[1]) / d[1]
            end = p0 + tEnd * d
            ax.plot([p0[0], end[0]], [p0[1], end[1]], color='tab:green', lw=1.5)
        else:
            ax.plot([p0[0], hit[0]], [p0[1], hit[1]], color='tab:green', lw=1, alpha=0.6)
    ax.text(0.4, 4.9, 'Collimated laser: one\ndirection $\\theta\'$, beam\nwider than the slit', fontsize=11, va='top')
    ax.text(-4.5, -0.6, r"power through the slit" '\n' r"$\propto s\cos\theta'$;" '\n'
            'the line image (width $s$)\nlands inside one diode:\nits signal is the PEAK\nof the response curve',
            fontsize=10, va='top')
    ax.set_title('(a) Bench: collimated laser at the peak of diode $i$')

    # (b) Plasma: extended source, every direction
    ax = axs[1]
    xs = draw_camera(ax, Lc, sc, wc, pitch, nD, hi)
    ax.add_patch(Ellipse((0.5, 4.3), 9.0, 2.4, facecolor='plum', alpha=0.5, edgecolor='none'))
    ax.text(-4.3, 5.35, 'plasma (extended source)', fontsize=11)
    # Acceptance wedge of diode hi: lines from its edges through the slit centre, extended into the plasma
    yTop = 3.4
    edges = [xs[hi] - wc / 2, xs[hi] + wc / 2]
    tops = [-e / Lc * yTop for e in edges]
    ax.add_patch(Polygon([[0, 0], [tops[0], yTop], [tops[1], yTop]], facecolor='tab:blue', alpha=0.25, edgecolor='none'))
    ax.add_patch(Polygon([[0, 0], [edges[0], -Lc], [edges[1], -Lc]], facecolor='tab:blue', alpha=0.25, edgecolor='none'))
    # Rays from points in the plasma through the slit into diode hi, at several angles in the wedge
    for f in np.linspace(0.05, 0.95, 5):
        xe = edges[0] + f * wc
        xt = -xe / Lc * 4.6
        ax.plot([xt, xe], [4.6, -Lc], color='tab:blue', lw=1)
        ax.plot(xt, 4.6, '*', color='purple', ms=7)
    # A few rays into other diodes
    for j in [7, 8]:
        xe = xs[j]
        xt = -xe / Lc * 4.6
        ax.plot([xt, xe], [4.6, -Lc], color='0.6', lw=0.8)
    ax.annotate(r'$\Delta\theta_i \approx w\cos^2\theta_i / L$', xy=(np.mean(tops) + 0.15, yTop - 0.6),
                xytext=(0.6, 2.2), fontsize=11, arrowprops=dict(arrowstyle='->'))
    ax.text(-4.5, -0.6, 'every direction in the\nacceptance of diode $i$\nreaches it: the signal is\n'
            'the AREA under the\nresponse curve = peak\n$\\times\\ \\Delta\\theta_i \\times \\Delta\\psi_i$',
            fontsize=10, va='top')
    ax.set_title('(b) Plasma: light from every direction in the acceptance')

    for ax in axs:
        ax.set_xlim(-4.6, 4.6)
        ax.set_ylim(-5.6, 5.8)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.text(3.1, 0.15, 'slit', fontsize=10)
        ax.text(2.0, -Lc - 0.75, 'diode array', fontsize=10)
        ax.text(xs[hi] - 0.2, -Lc + 0.15, '$i$', fontsize=12, color='tab:blue')

    fig.tight_layout()
    fig.savefig(os.path.join(plotDir, saveName), dpi=200)
    print(f'Saved plot to {os.path.join(plotDir, saveName)}')
    plt.close(fig)


def plot_cos3_geometry(saveName='axuv_cos3_geometry.png'):
    """
    (a) Fan plane: the diode at L tan(theta), L / cos(theta) from the slit, tilted by theta to the chord: its angular
    width is w cos^2(theta) / L. (b) Along the slit: the diode height h seen from L / cos(theta): h cos(theta) / L.
    (c) cos, cos^3 and cos^4 against the DA2 peak calibration table.
    """

    fig = plt.figure(figsize=(14, 9.5))
    ax = fig.add_subplot(2, 2, 1)
    bx = fig.add_subplot(2, 2, 2)
    cx = fig.add_subplot(2, 1, 2)

    # (a) Fan plane
    Lc, th, wc = 5.0, np.radians(35), 1.2
    xd = Lc * np.tan(th)
    ax.plot([-1.0, 5.6], [-Lc, -Lc], color='0.6', lw=1)
    ax.plot([-1.0, -0.1], [0, 0], color='goldenrod', lw=4)
    ax.plot([0.1, 5.6], [0, 0], color='goldenrod', lw=4)
    ax.add_patch(Rectangle((-wc / 2, -Lc - 0.2), wc, 0.2, facecolor='0.75', edgecolor='k'))
    ax.add_patch(Rectangle((xd - wc / 2, -Lc - 0.2), wc, 0.2, facecolor='tab:blue', edgecolor='k'))
    ax.plot([0, 0], [0, -Lc], 'k--', lw=1)
    ax.plot([0, xd], [0, -Lc], 'k-', lw=1.2)
    ax.plot([0, xd - wc / 2], [0, -Lc], color='tab:blue', lw=0.8)
    ax.plot([0, xd + wc / 2], [0, -Lc], color='tab:blue', lw=0.8)
    ax.text(-0.75, -Lc / 2, '$L$', fontsize=13)
    ax.text(xd / 2 + 0.25, -Lc / 2 + 0.2, r'$L/\cos\theta$', fontsize=13)
    arc = np.linspace(-np.pi / 2, -np.pi / 2 + th, 30)
    ax.plot(1.3 * np.cos(arc), 1.3 * np.sin(arc), 'k', lw=0.8)
    ax.text(0.25, -1.75, r'$\theta$', fontsize=13)
    ax.annotate('', xy=(xd + wc / 2, -Lc - 0.45), xytext=(xd - wc / 2, -Lc - 0.45),
                arrowprops=dict(arrowstyle='<->'))
    ax.text(xd - 0.15, -Lc - 0.95, '$w$', fontsize=13)
    # Projection of w normal to the chord
    u = np.array([np.sin(th), -np.cos(th)])
    n = np.array([np.cos(th), np.sin(th)])
    c = np.array([xd, -Lc]) - 0.7 * u
    p0, p1 = c - n * wc * np.cos(th) / 2, c + n * wc * np.cos(th) / 2
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color='tab:red', lw=2.5)
    ax.text(p1[0] + 0.1, p1[1] + 0.05, r'$w\cos\theta$', color='tab:red', fontsize=12)
    ax.text(-1.0, 1.0, r'$\Delta\theta = \dfrac{w\cos\theta}{L/\cos\theta} = \dfrac{w\cos^2\theta}{L}$'
            '\n(equivalently $x = L\\tan\\theta$, $d\\theta/dx = \\cos^2\\theta/L$)', fontsize=12, va='bottom')
    ax.set_xlim(-1.2, 6.2)
    ax.set_ylim(-6.3, 2.6)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('(a) Fan plane: the diode is farther and tilted')

    # (b) Along the slit: plane containing the chord and the slit's long direction
    hD, lS = 1.6, 1.1
    for dist, col, lab in [(Lc, '0.6', r'$\theta = 0$: $L$'), (Lc / np.cos(th), 'tab:blue', r'$\theta$: $L/\cos\theta$')]:
        bx.add_patch(Rectangle((dist, -hD / 2), 0.2, hD, facecolor=col, edgecolor='k'))
        bx.plot([0, dist], [0, hD / 2], color=col, lw=1)
        bx.plot([0, dist], [0, -hD / 2], color=col, lw=1)
        bx.text(dist - 0.3, -hD / 2 - (0.45 if col == '0.6' else 0.95), lab, fontsize=11,
                color='k' if col == '0.6' else col)
    bx.plot([0, 0], [-lS / 2, lS / 2], color='goldenrod', lw=5)
    bx.text(-0.3, lS / 2 + 0.2, 'slit, length $l$', fontsize=11)
    bx.annotate('', xy=(Lc / np.cos(th) + 0.5, hD / 2), xytext=(Lc / np.cos(th) + 0.5, -hD / 2),
                arrowprops=dict(arrowstyle='<->'))
    bx.text(Lc / np.cos(th) + 0.6, 0.45, '$h$', fontsize=13)
    bx.text(0.0, -2.3, r'$\Delta\psi = \dfrac{h}{L/\cos\theta} = \dfrac{h\cos\theta}{L}$'
            '\n(the diode is not tilted in this direction)', fontsize=12, va='top')
    bx.set_xlim(-0.6, 9.5)
    bx.set_ylim(-3.9, 1.6)
    bx.set_aspect('equal')
    bx.axis('off')
    bx.set_title('(b) Along the slit: only the distance changes')

    # (c) Factors against the DA2 calibration table
    thd = np.linspace(-30, 30, 300)
    cth = np.cos(np.radians(thd))
    cx.plot(thd, cth, 'k-', label=r'$\cos\theta$: projected slit area, in the peak $C_{i0}$')
    cx.plot(thd, cth**3, 'tab:blue', label=r'$\cos^3\theta$: acceptance $\Delta\theta\,\Delta\psi$, NOT in $C_{i0}$ '
                                           '(applied to the model)')
    cx.plot(thd, cth**4, 'tab:red', ls='--', label=r'$\cos^4\theta$: full etendue (peak $\times$ acceptance)')
    cD = np.cos(np.radians(D2_angles))
    k = np.sum(D2_seff * cD) / np.sum(cD * cD)
    cx.plot(D2_angles, D2_seff / k, 'o', color='tab:green',
            label=r'DA2 calibration peaks $S_\mathrm{eff}$, scaled to the $\cos\theta$ fit')
    cx.set_xlabel(r'Chord angle from the camera axis $\theta$ [deg]')
    cx.set_ylabel('Relative factor')
    cx.set_ylim(0, 1.1)
    cx.legend(loc='lower center', fontsize=10)
    cx.set_title(r'(c) Signal = $\eta_i\cos\theta_i$ (peak, divided out) $\times\cos^3\theta_i$ (acceptance) '
                 r'$\times$ brightness')

    fig.tight_layout()
    fig.savefig(os.path.join(plotDir, saveName), dpi=200)
    print(f'Saved plot to {os.path.join(plotDir, saveName)}')
    plt.close(fig)


def plot_filter_angle(meas=None, saveName='axuv_halpha_filter_angle.png'):
    """
    (a) The filter in front of the slit, parallel to the array: a chord at theta crosses it at theta. (b) The passband at
    several angles of incidence (n_eff = hf.nEffNominal), and in an f/4 cone, against D-alpha. (c) D-alpha transmission against the chord angle for several
    n_eff, with the measured DA2 chord profile (meas from reduced_model_halpha.measured_profile(), kept chords).
    """

    # Default style: the AXUV loaders import a plot style with large fonts
    with plt.style.context('default'):
        _plot_filter_angle(meas, saveName)


def _plot_filter_angle(meas, saveName):
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(2, 2, 1)
    bx = fig.add_subplot(2, 2, 2)
    cx = fig.add_subplot(2, 1, 2)

    # (a) Cartoon: filter above the slit plate, array below
    Lc = 5.0
    ax.add_patch(Rectangle((-4.0, 0.8), 8.0, 0.35, facecolor='tab:red', alpha=0.35, edgecolor='k'))
    ax.text(0.3, 1.35, 'H$_\\alpha$ interference filter\n(in front of the slit)', fontsize=10)
    ax.plot([-4.0, -0.12], [0, 0], color='goldenrod', lw=4)
    ax.plot([0.12, 4.0], [0, 0], color='goldenrod', lw=4)
    ax.text(2.6, -0.45, 'slit', fontsize=10)
    ax.plot([-4.0, 4.0], [-Lc, -Lc], color='tab:blue', lw=5)
    ax.text(2.0, -Lc - 0.55, 'diode array', fontsize=10)
    for thd, col in [(0, 'k'), (27, 'tab:purple')]:
        th = np.radians(thd)
        x0, y0 = -np.tan(th) * 3.6, 3.6
        ax.plot([x0, Lc * np.tan(th)], [y0, -Lc], color=col, lw=1.5)
    # normal and angle at the filter
    th = np.radians(27)
    xf = -np.tan(th) * 0.975
    ax.plot([xf, xf], [0.975, 3.2], 'k--', lw=0.8)
    arc = np.linspace(np.pi / 2, np.pi / 2 + th, 20)
    ax.plot(xf + 1.4 * np.cos(arc), 0.975 + 1.4 * np.sin(arc), 'k', lw=0.8)
    ax.text(xf - 0.6, 2.55, r'$\theta$', fontsize=13)
    ax.text(-7.4, -1.3, r'$\lambda_c(\theta) = \lambda_0\sqrt{1 - \sin^2\theta / n_\mathrm{eff}^2}$'
            '\n' r'$\approx \lambda_0\,(1 - \theta^2 / 2n_\mathrm{eff}^2)$', fontsize=12, va='top')
    ax.text(-7.4, -3.0, 'chord on the camera axis:\nnormal incidence;\nchord at 27°: the filter\nis crossed at 27°',
            fontsize=10, va='top')
    ax.set_xlim(-7.6, 4.2)
    ax.set_ylim(-5.9, 3.8)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('(a) Filter parallel to the array:\nangle of incidence = chord angle')

    # (b) Passband against angle, and that of a telescope cone around the normal
    lam = np.linspace(615, 665, 2001)
    for aoiDeg in [0, 8, 12, 16, 20, 27]:
        bx.plot(lam, hf.filter_transmission(lam, np.radians(aoiDeg)), label=f'{aoiDeg}°')
    bx.plot(lam, hf.cone_curve(lam, 12, 4.0), 'k--', lw=1.5, label='f/4 cone\n(telescope)')
    bx.axvline(hf.dAlpha, color='k', lw=1.5)
    bx.text(hf.dAlpha + 0.4, 1.08, r'D$_\alpha$', fontsize=11)
    bx.axvspan(615, 640, color='0.9', zorder=0)
    bx.text(616, 1.08, 'D$_2$ Fulcher band region', fontsize=9)
    bx.set_xlim(615, 665)
    bx.set_ylim(0, 1.15)
    bx.set_xlabel('Wavelength [nm]')
    bx.set_ylabel('Transmission')
    bx.legend(title='angle of incidence', fontsize=9, loc='center left')
    bx.set_title(rf'(b) Passband against angle of incidence, $n_\mathrm{{eff}}$ = {hf.nEffNominal}' '\n(normal incidence: Baader, centre 656.3 nm, FWHM 6.6 nm)')

    # (c) D-alpha transmission against the chord angle, with the measured profile
    thd = np.linspace(-30, 30, 241)
    for nEff in hf.nEffList:
        cx.plot(thd, hf.relative_chord_transmission(thd, nEff), linewidth=3 if nEff == hf.nEffNominal else 1.5,
                label=fr'D$_\alpha$ transmission, $n_\mathrm{{eff}}$ = {nEff}' + (' (adopted)' if nEff == hf.nEffNominal else ''))
    if meas is not None:
        import sys
        sys.path.append('/home/sanwalka/integrated_data_analysis')
        import axuv
        thMeas = np.degrees(axuv.chord_angles_from_camera_axis(meas['impactParams'], 2))
        k = meas['keep']
        cx.plot(thMeas[k], meas['mean'][k], 'ko', label='DA2 measured, 27-shot mean (kept chords, peak = 1)')
    cx.axvspan(-8.4, 8.4, color='0.92', zorder=0)
    cx.text(-8.0, 1.12, 'f/3.4 cone', fontsize=9)
    cx.set_xlabel(r'Chord angle from the camera axis $\theta$ [deg]')
    cx.set_ylabel('Relative signal / transmission')
    cx.set_xlim(-30, 30)
    cx.set_ylim(0, 1.2)
    cx.legend(fontsize=9, loc='lower center')
    cx.set_title(r'(c) D$_\alpha$ through the filter against the chord angle (spread along the slit included)')

    fig.tight_layout()
    fig.savefig(os.path.join(plotDir, saveName), dpi=200)
    print(f'Saved plot to {os.path.join(plotDir, saveName)}')
    plt.close(fig)


def plot_neff(saveName='halpha_filter_neff.png'):
    """
    (a) Cartoon: the aperture of a telescope in 12 rings of equal width, and the share of the area of one of them. (b) The 12
    cumulative curves traced from Baader's Fig. 3 (f/2.5) and the same sums of the shifted normal-incidence curve with one
    n_eff. (c) n_eff from each ring alone, Figs. 3 and 2a, at the outer edge and the mean angle of the ring. (d) The centre
    wavelength of the passband (midpoint of its 50% points) against the angle of incidence, with the 50% points of the
    passband, the rings of both figures, the D-alpha line and the angles of the DA2 chords.
    """

    import reduced_model_halpha as rmh
    b = rmh.measured_dalpha()['axuv']

    with plt.style.context('default'), plt.rc_context({'font.size': 14}):
        fig, ((ax, bx), (cx, dx)) = plt.subplots(2, 2, figsize=(17, 14), layout='constrained')

        # (a) Rings of the aperture
        kShow = 9
        for k in range(12, 0, -1):
            ax.add_patch(Circle((0, 0), k, facecolor='tab:orange' if k == kShow else 'white', edgecolor='0.4', lw=1))
        ax.add_patch(Circle((0, 0), 12, facecolor='none', edgecolor='k', lw=2.5))
        for radius, ang, lab, xy in [(kShow, 38, r'$kR/12$', (13.2, 8.6)), (kShow - 1, -20, r'$(k-1)R/12$', (13.2, -5.2)),
                                     (12, -52, r'$R$', (13.2, -10.5))]:
            end = radius * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
            ax.annotate('', xy=end, xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.8))
            ax.annotate(lab, xy=end, xytext=xy, fontsize=16, va='center', arrowprops=dict(arrowstyle='-', lw=0.8, color='0.4'))
        ax.text(26, 9.5, 'share of the area\nof ring $k$:', fontsize=15, ha='center', va='center')
        ax.text(26, 3.0, r'$w_k = \dfrac{\pi(kR/12)^2 - \pi((k-1)R/12)^2}{\pi R^2}$', fontsize=16, ha='center', va='center')
        ax.text(26, -2.2, r'$= \dfrac{k^2 - (k-1)^2}{144} = \dfrac{2k-1}{144}$', fontsize=17, ha='center', va='center')
        ax.text(26, -8.5, 'rings 1 to $k$ together:\n$(k/12)^2$', fontsize=15, ha='center', va='center')
        ax.set_xlim(-13, 36)
        ax.set_ylim(-14, 14)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f"(a) Baader's 12 rings of the aperture (seen along the axis;\norange: ring $k$ = {kShow})")

        # (b) All the curves of Fig. 3 with one n_eff
        lam = np.linspace(646, 664, 1801)
        bx.plot(hf.lam0, hf.T0, color='0.6', linewidth=2, label='normal incidence (f/inf)')
        for k, c in hf.cumulative['fig3'].items():
            q = c[::15] if k == 12 else c
            bx.plot(lam, hf.cone_curve(lam, k, 2.5), 'k-', linewidth=1,
                    label=rf'model, $n_\mathrm{{eff}}$ = {hf.nEffNominal}' if k == 1 else None)
            bx.plot(q[:, 0], q[:, 1], 'o', ms=4, color='tab:orange' if k == kShow else 'tab:red',
                    label="traced from Baader's Fig. 3" if k == 1 else None)
            bx.text(654.6, np.interp(654.6, c[:, 0], c[:, 1]) + 0.013, f'{k}', fontsize=10, ha='center') if k > 2 else None
        bx.axvline(hf.dAlpha, color='k', linestyle='dashed')
        bx.text(hf.dAlpha + 0.15, 1.02, r'D$_\alpha$')
        bx.set_xlim(646, 664)
        bx.set_ylim(0, 1.3)
        bx.set_xlabel('Wavelength [nm]')
        bx.set_ylabel('Transmission')
        bx.legend(fontsize=12, loc='upper left')
        bx.set_title('(b) Rings 1 to $k$ of the f/2.5 cone, summed:\n' r'all 12 curves with one $n_\mathrm{eff}$')

        # (c) n_eff ring by ring
        for figName, lab, col in [('fig3', "Fig. 3 (f/2.5)", 'C1'), ('fig2a', "Fig. 2a (f/4)", 'C3')]:
            rings = hf.neff_from_rings(figName)
            cx.plot([q['thetaEdge'] for q in rings], [q['nEdge'] for q in rings], 'o', color=col, ms=9,
                    label=f'{lab}, outer edge of the ring (legend)')
            cx.plot([q['thetaMean'] for q in rings], [q['nMean'] for q in rings], 'x', color=col, ms=9, mew=2,
                    label=f'{lab}, mean angle of the ring')
        cx.axhline(hf.nEffNominal, color='k', linestyle='dashed', label=rf'$n_\mathrm{{eff}}$ = {hf.nEffNominal} (adopted)')
        cx.set_xlim(0, 12)
        cx.set_ylim(0, 2.5)
        cx.set_xlabel('Angle of incidence of the ring [deg]')
        cx.set_ylabel(r'$n_\mathrm{eff}$')
        cx.legend(fontsize=12, loc='lower right')
        cx.set_title(r'(c) $n_\mathrm{eff}$ from each ring alone (rings 5 to 12)')

        # (d) Passband against the angle
        th = np.linspace(0, 30, 301)
        for n, ls in zip(hf.nEffList, ('dashed', 'solid', 'dotted')):
            dx.plot(th, hf.filterCWL * hf.shift_factor(np.radians(th), n), color='C0', linestyle=ls,
                    linewidth=3 if n == hf.nEffNominal else 2,
                    label=rf'passband centre, $n_\mathrm{{eff}}$ = {n}' + (' (adopted)' if n == hf.nEffNominal else ''))
        f = hf.shift_factor(np.radians(th))
        dx.fill_between(th, hf.bandEdges[0] * f, hf.bandEdges[1] * f, color='C0', alpha=0.2, linewidth=0,
                        label=rf'passband between its 50% points, $n_\mathrm{{eff}}$ = {hf.nEffNominal}')
        for figName, lab, col in [('fig3', 'Fig. 3 (f/2.5)', 'C1'), ('fig2a', 'Fig. 2a (f/4)', 'C3')]:
            rings = hf.neff_from_rings(figName, verbose=False)
            dx.plot([q['thetaEdge'] for q in rings], [hf.filterCWL - q['shift'] for q in rings], 'o', color=col, ms=7,
                    zorder=5, label=f"rings 5 to 12 of Baader's {lab}")
        dx.axhline(hf.dAlpha, color='k', linestyle='dashed', label=r'D$_\alpha$, 656.10 nm')
        a = np.abs(b['theta'])
        dx.plot(a[~b['steep']], np.full(np.sum(~b['steep']), 632.0), 'k|', ms=18, mew=2.5,
                label=r'DA2 chords that see D$_\alpha$ (3 of them bad channels)')
        dx.plot(a[b['steep']], np.full(np.sum(b['steep']), 632.0), '|', color='0.6', ms=18, mew=2.5,
                label='DA2 chords too steep for the filter')
        dx.set_xlim(0, 30)
        dx.set_ylim(630, 662)
        dx.set_xlabel('Angle of incidence [deg]')
        dx.set_ylabel('Wavelength [nm]')
        dx.legend(fontsize=11, loc='lower left', bbox_to_anchor=(0.0, 0.09))
        dx.set_title('(d) Passband of the DA2 filter against the angle of incidence')

        fig.savefig(os.path.join(plotDir, saveName), dpi=170)
        print(f'Saved plot to {os.path.join(plotDir, saveName)}')
        plt.close(fig)


if __name__ == "__main__":

    matplotlib.use('Agg')
    plot_bench_calibration()
    plot_laser_vs_plasma()
    plot_cos3_geometry()

    # The filter figure with the measured DA2 profile (reduced_model_halpha imports cql3d_vs_data, which forces TkAgg)
    plt.switch_backend('Agg')
    plt.switch_backend = lambda *a, **k: None
    import reduced_model_halpha as rmh
    plot_filter_angle(rmh.measured_profile(rmh.shotList27, 6.45e-3))
    plot_neff()

    # Residual of the DA2 table about a cos^n fit, for the notes
    cD = np.cos(np.radians(D2_angles))
    for nPow in [0, 1, 2, 3, 4]:
        c = cD**nPow
        k = np.sum(D2_seff * c) / np.sum(c * c)
        print(f'S_eff vs cos^{nPow}: rms residual {np.std(D2_seff - k * c) / D2_seff.mean():.3f}')
