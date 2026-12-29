"""
1D scan of the width of the modelled SOL at the midplane, d_SOL; every other setting from impurity_check/reference.
a0 + d_SOL must stay inside the KN1DC wall at 1.5 R_lim: d_SOL < 0.0788 m.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

values = [0, 0.01, 0.02, 0.05, 0.07]     # width of the SOL at the midplane [m]

scan = Scan(name='sol_width_scan',
            cases={f'd_SOL_{number_label(x)}': {'d_SOL': x} for x in values})


if __name__ == '__main__':
    scan_launcher.main(scan)
