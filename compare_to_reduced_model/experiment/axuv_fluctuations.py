"""
Mode structure of the plasma fluctuations seen by the AXUV arrays: which m numbers, at which radius?

Interchange should give low-m flutes, strongest near a0; Bohm-level drift turbulence is fine-scaled (k rho_s ~ 0.3, with
rho_s ~ 2 mm at 34 eV) and fills the plasma. The cross-spectra of the 20 chords of one array tell them apart:

A rotating mode e(r) exp(i m theta - i w t) seen by a fan of chords from one pinhole gives each chord a complex amplitude
A(b), with the phase winding from chord to chord. The measured cross-spectral matrix C_ij(f) of the chords is fitted as a
sum of such modes with random phases,
    C_ij = sum_{m, r0} w(m, r0) A_i(m, r0) A_j(m, r0)^* + u_i delta_ij,   w, u >= 0 (non-negative least squares),
with e(r) a Gaussian ring at r0. u_i is what a chord does not share with the others: its private noise and structure finer
than the chord spacing (~1.6 cm). test_fit() recovers known modes from synthetic matrices.

Data: signal_raw_nA of the 27 shots of 2026-07-09 (axuv_data_output.py), 5-8 ms (the beam flat top), 1 MHz. DA1 is
unfiltered (broadband: also neutral light and charge-exchange neutrals), DA3 soft X-ray (10-1000 eV). The background after
the plasma (15-18 ms) is removed as noise. The line at 210-235 kHz is pickup (it outlives the plasma) and is not used.
"""

import functools
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, plotting

pinholeRadius = 0.405                                     # [m] distance of the pinhole of DA1 and DA3 from the axis (tree)
a0, aEdge = 0.1576, 0.20                                  # [m] midplane radius of the limiter surface, and of the fit
badChords = {1: [], 3: [0, 1, 3, 18, 19]}                 # dominated by pickup / noise
mList = np.arange(-14, 15)
r0List = np.arange(0.01, 0.185, 0.0175)                    # [m] ring centres
ringWidth = 0.0125                                          # [m] standard deviation of a ring
bands = [(3e3, 1.2e4), (1.2e4, 3e4)]                       # [Hz] (30-80 kHz: electronics, see pickup_check())
nGroups = 3                                                 # groups of shots, for the error bars
nSeg = 500                                                  # samples per segment: 0.5 ms, 2 kHz resolution


def cross_spectra(diodeArray, group=None, tFlat=(5e-3, 8e-3), tNoise=(15e-3, 18e-3)):
    """
    Shot-averaged cross-spectral density of the chords, normalized to the mean signal of each chord.

    Returns
    -------
    f [Hz], b [m], C, N : (chord, chord, f) complex, plasma and after-plasma [1/Hz], nSegments, mean signal [nA]
    group : None (all shots) or 0 .. nGroups - 1 (every nGroups-th shot).
    """

    window, tau = np.hanning(nSeg), np.arange(nSeg) - (nSeg - 1) / 2

    def segments(y):
        out = []
        for i in range(0, y.shape[1] - nSeg + 1, nSeg // 2):
            x = y[:, i:i + nSeg]
            x = x - x.mean(1, keepdims=True)
            out.append((x - (x @ tau / (tau @ tau))[:, None] * tau) * window)
        return np.fft.rfft(np.array(out), axis=2) * np.sqrt(2 / (window @ window) / 1e6)

    files = sorted(glob.glob(os.path.join(paths.dataDir, f'AXUV_results2607090*_DA{diodeArray}.npz')))
    files = files if group is None else files[group::nGroups]
    C, N, k, b, means = 0, 0, 0, [], []
    for path in files:
        with np.load(path, allow_pickle=True) as d:
            key = [x for x in d.files if x.endswith('_time_s')][0][:-len('time_s')]
            t, y = d[key + 'time_s'], np.asarray(d[key + 'signal_raw_nA'], dtype=float)
            b.append(d[key + 'impact_b_raw_m'])
        flat, late = (t >= tFlat[0]) & (t < tFlat[1]), (t >= tNoise[0]) & (t < tNoise[1])
        mean = y[:, flat].mean(1, keepdims=True)
        means.append(mean[:, 0])
        F, G = segments(y[:, flat] / mean), segments(y[:, late] / mean)
        C = C + np.einsum('sif,sjf->ijf', F, F.conj())
        N = N + np.einsum('sif,sjf->ijf', G, G.conj())
        k += len(F)
    keep = np.setdiff1d(np.arange(20), badChords[diodeArray])
    ix = np.ix_(keep, keep)
    return np.fft.rfftfreq(nSeg, 1e-6), np.mean(b, 0)[keep], C[ix] / k, N[ix] / k, k, np.mean(means, 0)[keep]


@functools.lru_cache(maxsize=8)
def _mode_library(b):
    """
    Chord amplitudes A(m, r0; b) of unit rotating rings [m], from the pinhole through the plasma. The chords are straight,
    b = pinholeRadius sin(alpha); the light of the finite chord width (~2 cm on axis) is not included.
    """

    b = np.array(b)
    alpha = np.arcsin(b / pinholeRadius)
    s = np.linspace(0.18, 0.63, 900)                       # [m] distance from the pinhole
    x = -pinholeRadius + s[None, :] * np.cos(alpha)[:, None]
    y = s[None, :] * np.sin(alpha)[:, None]
    r, th = np.hypot(x, y), np.arctan2(y, x)
    lib = {}
    for m in mList:
        for r0 in r0List:
            if abs(m) > np.pi * r0 / 0.016:                # finer than the chords resolve (spacing ~1.6 cm)
                continue
            ring = np.exp(-0.5 * ((r - r0) / ringWidth)**2) * (r < aEdge) * np.minimum(1, r / 0.01)**abs(m)
            lib[(int(m), round(float(r0), 4))] = (ring * np.exp(1j * m * th)).sum(1) * (s[1] - s[0])
    return lib


def mode_library(b):
    """_mode_library() of an array of impact parameters [m], cached."""

    return _mode_library(tuple(float(x) for x in b))


def fit_modes(C, b, meanSignal):
    """
    Non-negative fit of one cross-spectral matrix. The private term of each chord bounds the modes by the measured
    variance: without it (off-diagonal pairs only) modes seen by a single chord are free and grow without limit.

    Returns
    -------
    w : (m, r0) weights [emissivity units^2], model : the matrix of the modes, without the private terms
    """

    lib = mode_library(b)
    vec = [A / meanSignal for A in lib.values()]
    i, j = np.triu_indices(len(b))
    # pairs weighted so that every pair of chords counts alike (coherence units)
    dC = np.maximum(np.diag(C).real, 1e-3 * np.diag(C).real.max())
    scale = 1 / np.sqrt(np.outer(dC, dC))[i, j]
    G = np.array([v[i] * v[j].conj() * scale for v in vec]).T
    y = C[i, j] * scale
    private = np.array([(i == c) & (j == c) for c in range(len(b))]).T.astype(float)
    G = np.hstack([G, private])
    norm = np.linalg.norm(G, axis=0)
    w, _ = nnls(np.vstack([G.real, G.imag]) / norm, np.concatenate([y.real, y.imag]), maxiter=20000)
    w = (w / norm)[:len(vec)]
    model = sum(wi * np.outer(v, v.conj()) for wi, v in zip(w, vec) if wi > 0)
    W = np.zeros((len(mList), len(r0List)))
    for (m, r0), wi in zip(lib, w):
        W[np.where(mList == m)[0][0], np.argmin(np.abs(r0List - r0))] = wi
    return W, model


def chord_power_by_m(w, b, meanSignal):
    """Relative variance of the chords (mean over the chords) that each |m| of a fit carries. -> |m| list, power"""

    lib = mode_library(b)
    p = np.zeros(w.shape)
    for (m, r0), A in lib.items():
        i, j = np.where(mList == m)[0][0], np.argmin(np.abs(r0List - r0))
        p[i, j] = np.mean(np.abs(A / meanSignal)**2) * w[i, j]
    ms = np.arange(0, mList.max() + 1)
    return ms, np.array([p[np.abs(mList) == m].sum() for m in ms]), p


def emissivity_profile(b, meanSignal):
    """
    Mean emissivity eps(r) [nA/m] of the array: eps = sum c_k (1 - (r/aEdge)^2)^k, k = 1-4, whose chord integrals are fitted
    to the up-down mean of the mean signals (Abel inversion by fit). -> r [m], eps, fitted signals
    """

    s = np.linspace(-aEdge, aEdge, 801)
    rr = np.hypot(np.abs(b)[:, None], s[None, :])
    basis = lambda r, k: np.clip(1 - (r / aEdge)**2, 0, None)**k
    M = np.array([basis(rr, k).sum(1) * (s[1] - s[0]) for k in range(1, 5)]).T
    c, *_ = np.linalg.lstsq(M / meanSignal[:, None], np.ones(len(b)), rcond=None)
    r = np.linspace(0, aEdge, 200)
    return r, sum(ci * basis(r, k) for ci, k in zip(c, range(1, 5))), M @ c


def local_level(W, r):
    """rms fluctuation of the emissivity at radius r [nA/m] of a fit in emissivity units, summed over m."""

    return np.sqrt((W.sum(0)[None, :] * np.exp(-((r[:, None] - r0List[None, :]) / ringWidth)**2)).sum(1))


def coherence(C, N):
    """Magnitude squared coherence of every pair of chords and frequency, with the noise in the denominator kept."""

    d = np.einsum('iif->if', C).real
    return np.abs(C - N)**2 / (d[:, None] * d[None, :])


def test_fit(b, ms, seed=0, nSegments=297 * 4):
    """Synthetic matrices of known modes with the noise level and number of segments of the data: does the fit find them?"""

    rng = np.random.default_rng(seed)
    lib = mode_library(b)
    r0 = sorted({k[1] for k in lib})
    print('test: input m, r0 [cm] -> share of the fitted chord power by |m|')
    for m, ring in ((1, 4), (1, 8), (2, 7), (4, 7), (8, 7), (None, None)):
        if m is None:                                       # broad turbulence: |m| = 3-12 at every radius
            keys = [k for k in lib if 3 <= abs(k[0]) <= 12]
        else:
            keys = [(m, r0[ring])]
        A = np.array([lib[k] / ms for k in keys])
        A = A / np.sqrt((np.abs(A)**2).mean(1, keepdims=True))
        z = rng.normal(size=(nSegments, len(keys), 2)) @ [1, 1j] / np.sqrt(2 * len(keys))
        x = z @ A + 0.7 * (rng.normal(size=(nSegments, len(b), 2)) @ [1, 1j]) / np.sqrt(2)
        w, _ = fit_modes(np.einsum('si,sj->ij', x, x.conj()) / nSegments, b, ms)
        mm, p, pmr = chord_power_by_m(w, b, ms)
        name = 'broad |m|=3-12' if m is None else f'm={m}, r0={100 * r0[ring]:.1f}'
        print(f'  {name:16s} total {p.sum():.2f} (1 put in); by |m| 0..14:', np.round(p / p.sum(), 2), '| rings:',
              np.round((lambda q: q / q.sum())(pmr.sum(0)), 2))


def pickup_check(diodeArray):
    """The phase between chords: a rotating mode winds along the array, electronics does not (0 or 180 deg)."""

    f, b, C, N, n, ms = cross_spectra(diodeArray)
    print(f'\nDA{diodeArray}: strongest shared pattern at each frequency')
    for q in range(2, 42, 3):
        w, V = np.linalg.eigh((C - N)[:, :, q])
        v = V[:, -1] * np.exp(-0.5j * np.angle((V[:, -1]**2).sum()))        # as real as possible
        print(f'  {f[q] / 1e3:4.0f} kHz: share {w[-1] / w[w > 0].sum():.2f}, imaginary part of the pattern '
              f'{(v.imag**2).sum():.2f} (0: standing, up to 0.5: rotating)')


def analyze(diodeArray, nGroup=None):
    """The m spectrum, the local fluctuation level and the coherence against separation of each band. -> dict"""

    f, b, C, N, nSegments, ms = cross_spectra(diodeArray, nGroup)
    df, coh = f[1], coherence(C, N)
    sep, inside = np.abs(b[:, None] - b[None, :]), np.abs(b) < 0.13
    r, eps, _ = emissivity_profile(b, ms)
    out = {'b': b, 'ms': ms, 'r': r, 'eps': eps, 'n': nSegments, 'bands': []}
    for lo, hi in bands:
        k = np.where((f >= lo) & (f <= hi))[0]
        pairs = np.triu(np.outer(inside, inside), 1)
        cs = []
        for e in np.arange(0.008, 0.20, 0.0165):
            s = pairs & (sep >= e) & (sep < e + 0.0165)
            if s.any():
                cs.append((sep[s].mean(), np.mean(coh[s][:, k]) - 1 / nSegments))
        W = 0
        for q in k:
            W = W + fit_modes(C[:, :, q] - N[:, :, q], b, ms)[0] * df
        mm, p, pmr = chord_power_by_m(W, b, ms)
        rms = np.sqrt(np.clip(np.einsum('iif->if', C - N).real[:, k].sum(1) * df, 0, None))
        out['bands'].append({'band': (lo, hi), 'coh': np.array(cs), 'm': mm, 'p': p / np.mean(rms**2), 'W': W,
                             'signed': np.array([pmr[mList > 0].sum(), pmr[mList < 0].sum()]) / np.mean(rms**2),
                             'rms': rms, 'local': local_level(W, r) / np.maximum(eps, 1e-9)})
    return out


def with_errors(diodeArray):
    """analyze() of all shots, and the standard error of the mean of each quantity from nGroups groups of shots."""

    full, parts = analyze(diodeArray), [analyze(diodeArray, g) for g in range(nGroups)]
    for i, band in enumerate(full['bands']):
        for key in ('p', 'signed', 'local', 'rms'):
            band[key + 'Err'] = np.std([q['bands'][i][key] for q in parts], axis=0, ddof=1) / np.sqrt(nGroups)
        lo, hi = band['band']
        s = lambda ms: (band['p'][ms].sum(), np.hypot.reduce(band['pErr'][ms]))
        print(f"\nDA{diodeArray} {lo / 1e3:.0f}-{hi / 1e3:.0f} kHz: chord rms {100 * np.sqrt(np.mean(band['rms']**2)):.2f}%. Share of "
              'the variance:', ', '.join(f'{n} {s(ms)[0]:.2f}+-{s(ms)[1]:.2f}' for n, ms in
                                         (('m=0', [0]), ('m=1', [1]), ('m=2', [2]), ('m=3-5', [3, 4, 5]),
                                          ('m=6-14', list(range(6, 15))))), f"; private {1 - band['p'].sum():.2f}; "
              f"m>0 / m<0 {band['signed'][0]:.2f} / {band['signed'][1]:.2f}")
        q = [np.argmin(np.abs(full['r'] - x)) for x in (0.03, 0.05, 0.08, 0.10, 0.12, 0.14, 0.158, 0.17)]
        print('   local rms/eps [%] at r = 3, 5, 8, 10, 12, 14, 15.8, 17 cm:',
              ', '.join(f"{100 * band['local'][j]:.1f}+-{100 * band['localErr'][j]:.1f}" for j in q))
        print('   coherence:', ', '.join(f'{100 * x:.1f} cm {c:.3f}' for x, c in band['coh'][:6]))
    print('   eps(r)/eps(0) there:', np.round([full['eps'][j] / full['eps'][0] for j in q], 2))
    return full


def plot_modes(results, saveName='260709_axuv_fluctuation_modes.png'):
    """
    One row per band. Left: share of the chord variance by |m|. Middle: local fluctuation level against radius. Right:
    coherence of two chords against their separation. results: {diode array: with_errors()}
    """

    plt.rcParams.update({'font.size': 20})
    names = {1: 'DA1, broadband', 3: 'DA3, soft X-ray'}
    fig, axs = plt.subplots(len(bands), 3, figsize=(28, 8 * len(bands)), layout='constrained')
    for row, (lo, hi) in enumerate(bands):
        for j, (da, res) in enumerate(results.items()):
            q, r = res['bands'][row], 100 * res['r']
            axs[row, 0].bar(q['m'] + 0.4 * (j - 0.5), q['p'], 0.4, yerr=q['pErr'], color=f'C{j}',
                            label=f"{names[da]} ({100 * np.sqrt(np.mean(q['rms']**2)):.1f}% rms, {1 - q['p'].sum():.2f} private)")
            ok = (r > 3) & (res['eps'] > 0.12 * res['eps'][0])
            axs[row, 1].plot(r[ok], 100 * q['local'][ok], color=f'C{j}', linewidth=3, label=names[da])
            axs[row, 1].fill_between(r[ok], 100 * (q['local'] - q['localErr'])[ok], 100 * (q['local'] + q['localErr'])[ok],
                                     color=f'C{j}', alpha=0.3)
            axs[row, 2].plot(100 * q['coh'][:, 0], q['coh'][:, 1], color=f'C{j}', marker='o', ms=10, linewidth=3, label=names[da])
        title = f'{lo / 1e3:.0f}-{hi / 1e3:.0f} kHz: '
        axs[row, 0].set_title(title + 'which m')
        axs[row, 0].set_xlabel('|m|')
        axs[row, 0].set_ylabel('Share of the chord variance')
        axs[row, 1].axvline(100 * a0, color='grey', linestyle='dashed')
        axs[row, 1].set_title(title + 'where (dashed: a$_0$)')
        axs[row, 1].set_xlabel('Midplane radius [cm]')
        axs[row, 1].set_ylabel('rms fluctuation / mean emissivity [%]')
        axs[row, 1].set_xlim(0, 20)
        axs[row, 1].set_ylim(0, None)
        axs[row, 2].axhline(1, color='k', linestyle='dotted', linewidth=3, label='One mode, e.g. a rigid m = 1 shift')
        axs[row, 2].set_ylim(0, 1.1)
        axs[row, 2].set_xlim(0, None)
        axs[row, 2].set_title(title + 'how far it reaches')
        axs[row, 2].set_xlabel('Distance between two chords [cm]')
        axs[row, 2].set_ylabel('Coherence')
        for ax in axs[row]:
            ax.legend(fontsize=16)
    fig.suptitle('AXUV fluctuations, 27 shots of 2026-07-09, 5-8 ms')
    plotting.save_figure(fig, saveName, dpi=150)
    return fig


if __name__ == "__main__":
    # python axuv_fluctuations.py [test|pickup|1|3|plot ...]; OMP_NUM_THREADS=1 is much faster (small matrices)
    for arg in sys.argv[1:] or ['test', 'pickup', 'plot']:
        if arg == 'test':
            test_fit(cross_spectra(1)[1], cross_spectra(1)[5])
        elif arg == 'pickup':
            pickup_check(1), pickup_check(3)
        elif arg == 'plot':
            plot_modes({da: with_errors(da) for da in (1, 3)})
        else:
            with_errors(int(arg))
