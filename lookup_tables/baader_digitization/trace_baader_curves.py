"""
Trace the 12 cumulative curves of Figs. 3 (f/2.5) and 2a (f/4) of Baader's whitepaper 'Narrowband filters on astronomical
telescopes' (2022): transmission of the H-alpha 6.5 nm Narrowband filter in the cone of a telescope, summed over the
rings 1 to k of the aperture. halpha_filter.py uses the result.

The two PNGs are the images embedded in the PDF (mutool extract; 2400 x 1000, lossless). In the color saturation,
max(RGB) - min(RGB), the white background and everything grey or black (grid, f/inf curve, H-alpha line) are zero, and only
the dots remain. Each dot is one connected patch and is assigned to a ring by the color of its core (the legend colors);
the faded rims of the darker dots have the colors of the paler curves, so single pixels cannot be assigned. Dots that
touch another curve (the red flank) are left out by their size.

Output: ../baader_halpha_6.5nm_rings.npz, arrays 'fig3_ring1' ... 'fig2a_ring12' of (wavelength [nm], transmission).
"""

import os

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

here = os.path.dirname(os.path.abspath(__file__))
images = {'fig3': 'baader2022_fig3_original.png', 'fig2a': 'baader2022_fig2a_original.png'}
ringColors = np.array([[255, 240, 210], [255, 232, 191], [255, 220, 172], [255, 207, 153], [255, 191, 134], [255, 175, 115],
                       [255, 154, 96], [255, 134, 76], [255, 109, 57], [255, 81, 38], [255, 56, 19]])   # rings 1 - 11
solidColor = np.array([255, 13, 0])     # the full cone, ring 12


def wavelength(col):
    return 642 + (col - 140.5) / 79.643     # ticks at 642 ... 668 nm


def transmission(row):
    return (883.5 - row) / 827.0            # ticks at 0 ... 100%


def trace(fileName):
    """dict {k: (nDots, 2) array of wavelength [nm] and transmission} of the cumulative curves k = 1 ... 12."""

    im = np.asarray(Image.open(os.path.join(here, fileName)).convert('RGB')).astype(int).copy()
    im[:50] = im[882:] = 255        # frame and axis
    im[:, 1880:] = 255              # legend
    saturation = im.max(axis=2) - im.min(axis=2)
    patches, _ = label(saturation > 6, np.ones((3, 3)))

    dots = {k: [] for k in range(1, 12)}
    for j, box in enumerate(find_objects(patches), 1):
        inside = patches[box] == j
        if inside.sum() > 150:      # merged dots, solid curve
            continue
        weight = np.where(inside, saturation[box], 0)
        core = im[box][weight >= weight.max() - 1].mean(axis=0)
        distance = np.abs(ringColors - core).max(axis=1)
        if distance.min() > 8:
            continue
        r, c = np.nonzero(inside)
        q = weight[r, c]
        dots[int(np.argmin(distance)) + 1].append((wavelength(np.sum(c * q) / q.sum() + box[1].start),
                                                   transmission(np.sum(r * q) / q.sum() + box[0].start), q.sum() / q.max()))

    curves = {}
    for k, p in dots.items():
        p = np.array(sorted(p))
        p = p[np.abs(p[:, 2] / np.median(p[:, 2]) - 1) < 0.25]      # whole dots only
        # A few cut dots of the darker curves pass for pale ones: they are off the line through their neighbours
        while k <= 6:
            line = p[:-2, 1] + (p[2:, 1] - p[:-2, 1]) * (p[1:-1, 0] - p[:-2, 0]) / (p[2:, 0] - p[:-2, 0])
            off = np.abs(p[1:-1, 1] - line)
            if off.max() < 0.012:
                break
            p = np.delete(p, np.argmax(off) + 1, axis=0)
        curves[k] = p[:, :2]

    solid = np.abs(im - solidColor).max(axis=2) <= 5
    rows = [(c, np.nonzero(solid[:, c])[0]) for c in range(142, 1880)]
    curves[12] = np.array([(wavelength(c), transmission((r.min() + r.max()) / 2)) for c, r in rows if len(r) >= 5])
    return curves


if __name__ == "__main__":

    out = {}
    for fig, fileName in images.items():
        curves = trace(fileName)
        print(fig, 'points per curve:', {k: len(v) for k, v in curves.items()})
        out.update({f'{fig}_ring{k}': v for k, v in curves.items()})
    np.savez_compressed(os.path.join(here, '../baader_halpha_6.5nm_rings.npz'), **out)
