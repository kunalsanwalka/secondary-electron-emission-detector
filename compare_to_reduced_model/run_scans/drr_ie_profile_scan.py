"""
1D scan of Drr_ie_coeff_edge: a radial profile of the D_ie multiplier that is Drr_ie_coeff = 100 (the reference)
inside the midplane radius Drr_ie_r_rise = 0.10 m and rises linearly in R to Drr_ie_coeff_edge at the limiter radius
a0; the SOL bins take the edge value. Every other setting from impurity_check/reference (=
radial_transport_scan_drr_none/Drr_ie_coeff_100, the simulation compared against the SEE data). The aim is to see
whether stronger edge transport takes down the hollow edge density peak that makes the outer SEE chords too dense.
Drr_ie_coeff_edge = 100 is the reference itself (the multiplier is then one scalar, as there): a consistency check.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

values = [100, 200, 500, 1000, 2000, 5000]     # D_ie multiplier at the limiter radius a0 (and on the SOL bins)

scan = Scan(name='drr_ie_profile_scan',
            cases={f'Drr_ie_coeff_edge_{number_label(x)}': {'Drr_ie_coeff_edge': x, 'Drr_ie_r_rise': 0.10} for x in values},
            driver='Drr_ie_coeff_edge', dIePerBin=True)


if __name__ == '__main__':
    scan_launcher.main(scan)
