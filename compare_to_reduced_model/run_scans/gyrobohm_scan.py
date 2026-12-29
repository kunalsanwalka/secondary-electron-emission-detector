"""
Gyro-Bohm anomalous transport against the main vessel neutral density.

D_anom = C D_B rho_s / a0, with D_B = T_e / (16 e B0) and rho_s = sqrt(m_i T_e) / (e B0) the ion sound gyroradius
(main_fsolve.py, D_anom = "GyroBohm"), on the classical D_ie (Drr_ie_coeff = 1), as the Bohm runs of
anomalous_transport_scan and bohm_mv_scan. rho_s / a0 ~ 0.013 here (T_e ~ 34 eV, B0 = 0.41 T, D), so C = 1 is only
~0.07 m^2/s on axis: C of a few hundred is needed to reach the ~20 m^2/s on axis of the best Bohm run (C = 4). Gyro-Bohm
scales as T_e^3/2, so it is even more peaked on axis than Bohm.
    C = 150, 300, 600  x  nH_at_wall = 2e18, 2.5e18, 3e18 m^-3, and C = 76 at 2.5e18 (added later, for the comparison
    with Bohm at the same Bohm-equivalent coefficient: C a0/rho_s ~ C / 76 = 1, 2, 4, 8; the existing runs are skipped)
Every other setting from impurity_check/reference.

The driver (main_fsolve.py of the scan directory) is anomalous_transport_scan/main_fsolve.py plus D_anom = "GyroBohm".
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

# (C, nH_at_wall [m^-3])
grid = ([(c, mv) for mv in (2e18, 2.5e18, 3e18) for c in (150.0, 300.0, 600.0)]
        + [(76.0, 2.5e18)])               # C = 76 ~ a0 / rho_s, i.e. plain Bohm

scan = Scan(name='gyrobohm_scan',
            cases={f'gyrobohm_{c:g}_mainVessel_{number_label(mv)}':
                   {'D_anom': '"GyroBohm"', 'D_anom_coeff': c, 'Drr_ie_coeff': 1.0, 'nH_at_wall': mv, 'D_anom_relax': 0.2}
                   for c, mv in grid},
            driver='GyroBohm', dIePerBin=True, maxParallel=9)


if __name__ == '__main__':
    scan_launcher.main(scan)
