"""
Check of the impurity species that Zeff > 1 is attributed to (Z_IMP, A_IMP).

Every case starts from radial_transport_scan_drr_none/Drr_ie_coeff_100 (Drr = "None", Drr_ie_coeff = 100,
nH_at_wall = 5e18, nH_at_wall_GB = 1e16, Zeff = 1.5, Z_IMP = 74, A_IMP = 184) and changes only the parameters
listed for it. Its case `reference` is the template of most of the other scans.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan

scan = Scan(name='impurity_check',
            cases={'reference': {},                                   # unchanged (Z_IMP = 74, A_IMP = 184: tungsten)
                   'carbon_6plus': {'Z_IMP': '6', 'A_IMP': '12'},     # fully stripped carbon 12
                   'carbon_4plus': {'Z_IMP': '4', 'A_IMP': '12'}},    # C4+
            template='radial_transport_scan_drr_none/Drr_ie_coeff_100')


if __name__ == '__main__':
    scan_launcher.main(scan)
