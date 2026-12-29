"""
1D scan of the full energy of the neutral beam, E_NBI; every other setting from impurity_check/reference.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

values = [20, 21, 22, 23, 24, 25]     # full beam energy [keV]

scan = Scan(name='nbi_energy_scan',
            cases={f'E_NBI_{number_label(x)}': {'E_NBI': x} for x in values})


if __name__ == '__main__':
    scan_launcher.main(scan)
