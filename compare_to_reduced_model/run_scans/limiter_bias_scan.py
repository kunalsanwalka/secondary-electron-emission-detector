"""
1D scan of the limiter bias current I_BIAS; every other setting from impurity_check/reference.

I_BIAS [A] is the net electron current the limiter collects from the SOL flux tubes (> 0: electron collection). The driver
(main_fsolve.py of the scan directory) is that of ReducedMirrorTransport branch limiter-bias, commit c41c65c.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

values = [0, 1, 2, 5, 10, 20, 50, 100]     # net electron current collected by the limiter [A]

scan = Scan(name='limiter_bias_scan',
            cases={f'I_BIAS_{number_label(x)}': {'I_BIAS': x} for x in values},
            driver='I_BIAS')


if __name__ == '__main__':
    scan_launcher.main(scan)
