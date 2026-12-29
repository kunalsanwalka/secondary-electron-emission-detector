"""
1D scan of the multiplier of the ion-electron radial diffusion, Drr_ie_coeff, with classical ion-ion radial diffusion (Drr = "Classical"), at
nH_at_wall = 5e18 m^-3 and nH_at_wall_GB = 1e16 m^-3.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

values = [1, 2, 5, 10, 20, 50, 100, 200, 500]     # multiplier of the classical ion-electron D_ie

scan = Scan(name='radial_transport_scan_drr_classical',
            cases={f'Drr_ie_coeff_{number_label(x)}': {'Drr': '"Classical"', 'Drr_ie': 'True', 'Drr_ie_coeff': x, 'nH_at_wall': 5e18,
                                                       'nH_at_wall_GB': 1e16} for x in values},
            template='test_runs/WHAMR_kn1dc')


if __name__ == '__main__':
    scan_launcher.main(scan)
