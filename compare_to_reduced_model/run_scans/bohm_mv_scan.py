"""
Bohm anomalous transport at lower main-vessel neutral density and higher coefficient.

anomalous_transport_scan ran Bohm (D_anom = C T_e / (16 e B0), on the classical D_ie, Drr_ie_coeff = 1) for C = 0.25-2
at nH_at_wall = 3e18 and 5e18. The shine-through profile kept improving up to C = 2, the top of that scan, and its
level was too low (too much stopping) at both neutral densities. nH_at_wall is not measured, so here it is scanned
down with C extended up:
    C = 1, 2, 4, 8 at nH_at_wall = 1e18, 1.5e18, 2e18, 2.5e18, and C = 4, 8 at 3e18
(C = 1 was added later, as the plain-Bohm reference; the existing runs are skipped. bohm_1_mainVessel_3e18 and
bohm_2_mainVessel_3e18 are in anomalous_transport_scan; the ones here are symbolic links to them, so that the comparison
scripts see the whole grid). Every other setting from impurity_check/reference.

The driver (main_fsolve.py of the scan directory) is a copy of anomalous_transport_scan/main_fsolve.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

# (C, nH_at_wall [m^-3])
grid = ([(c, mv) for mv in (1e18, 1.5e18, 2e18, 2.5e18) for c in (1.0, 2.0, 4.0, 8.0)]
        + [(4.0, 3e18), (8.0, 3e18)])     # C = 1, 2 at 3e18 are in anomalous_transport_scan

scan = Scan(name='bohm_mv_scan',
            cases={f'bohm_{c:g}_mainVessel_{number_label(mv)}':
                   {'D_anom': '"Bohm"', 'D_anom_coeff': c, 'Drr_ie_coeff': 1.0, 'nH_at_wall': mv, 'D_anom_relax': 0.2} for c, mv in grid},
            driver='D_anom', dIePerBin=True, maxParallel=14)


if __name__ == '__main__':
    scan_launcher.main(scan)
