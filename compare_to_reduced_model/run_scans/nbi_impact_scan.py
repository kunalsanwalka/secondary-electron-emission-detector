"""
1D scan of the impact parameter of the beam centre, b0; every other setting from impurity_check/reference.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

values = [0, 0.01, 0.02, 0.05, 0.1]     # impact parameter of the beam centre [m]

scan = Scan(name='nbi_impact_scan',
            cases={f'b0_{number_label(x)}': {'b0': x} for x in values})


if __name__ == '__main__':
    scan_launcher.main(scan)
