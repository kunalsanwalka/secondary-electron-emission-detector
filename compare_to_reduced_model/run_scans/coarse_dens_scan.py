"""
2D scan of the neutral density at the main vessel wall (nH_at_wall) and at the gas box wall (nH_at_wall_GB).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

mainVesselDens = [2e17, 5e17, 1e18, 2e18, 5e18, 1e19, 2e19]     # nH_at_wall [m^-3]
gasBoxDens = [m * 10.0**e for e in range(15, 21) for m in (1, 2, 5)] + [1e21, 2e21]     # nH_at_wall_GB [m^-3]

scan = Scan(name='coarse_dens_scan',
            cases={f'mainVessel_{number_label(mv)}_gasBox_{number_label(gb)}': {'nH_at_wall': mv, 'nH_at_wall_GB': gb}
                   for mv in mainVesselDens for gb in gasBoxDens},
            template='test_runs/WHAMR_kn1dc')


if __name__ == '__main__':
    scan_launcher.main(scan)
