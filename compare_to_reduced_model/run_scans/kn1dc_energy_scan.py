"""
Scan of the energy of the wall neutrals (KN1DC TH_at_wall) against the main vessel neutral density.

The model's hollow edge density peak comes from the wall neutrals being ionized at the edge. Faster wall neutrals get
further in before they are ionized, so this scan asks how much of the edge peak is fueling rather than transport. The
transport is that of the reference (uniform D_ie multiplier 100, no edge profile, no anomalous D), so that no edge
transport helps. nH_at_wall rescales the neutral density at the wall, so at a fixed nH_at_wall faster neutrals also
carry a larger flux (~ n v): the neutral density is scanned too, to separate the penetration from the amount of
fueling.
    TH_at_wall = 1.75 (the reference value), 3, 5, 10, 20 eV  x  nH_at_wall = 1e18, 2e18, 3e18, 5e18 m^-3
TH_at_wall is used by the midplane and the gas-box KN1DC runs alike (the gas box, at nH_at_wall_GB = 1e16, does not
matter). Every other setting from impurity_check/reference; TH_at_wall = 1.75 at 5e18 is the reference itself.

The driver (main_fsolve.py of the scan directory) is a copy of anomalous_transport_scan/main_fsolve.py; with none of its extra
inputs set it is the limiter-bias driver of the reference.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

scan = Scan(name='kn1dc_energy_scan',
            cases={f'TH_{th:g}eV_mainVessel_{number_label(mv)}': {'TH_at_wall': th, 'nH_at_wall': mv}
                   for mv in (1e18, 2e18, 3e18, 5e18) for th in (1.75, 3.0, 5.0, 10.0, 20.0)},
            driver='D_anom', dIePerBin=True, maxParallel=10)


if __name__ == '__main__':
    scan_launcher.main(scan)
