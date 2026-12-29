"""
1D scan of Drr_ie_coeff_SOL, the multiplier of D_ie on the SOL bins, at a limiter bias current I_BIAS = 50 A (electron collection, the
measured value); every other setting from impurity_check/reference (core Drr_ie_coeff = 100). The driver (main_fsolve.py of the scan
directory) is that of ReducedMirrorTransport branch limiter-bias.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

values = [1, 2, 5, 10, 20, 50, 100, 200, 500]     # multiplier of D_ie on the SOL bins (core: Drr_ie_coeff = 100)

scan = Scan(name='sol_drr_scan',
            cases={f'Drr_ie_coeff_SOL_{number_label(x)}': {'Drr_ie_coeff_SOL': x, 'I_BIAS': 50.0} for x in values},
            driver='Drr_ie_coeff_SOL', dIePerBin=True)


if __name__ == '__main__':
    scan_launcher.main(scan)
