"""
Scan of anomalous radial transport models whose radial shape comes from the plasma, not from an input profile.

drr_ie_profile_scan and drr_ie_edge_mv_scan matched the SEE array with a D_ie multiplier that rises towards the edge,
but that profile was chosen by hand. Here the anomalous diffusion D_anom (added to D_ie on every bin, the same for
every ion speed; see the D_anom block of main_fsolve.py) has one of two forms:
    Bohm     : D_anom = C T_e / (16 e B0), with the classical D_ie under it (Drr_ie_coeff = 1). Bohm falls with T_e,
               so it is largest on axis: a test of whether a plasma-set shape without an edge rise can do it.
    CritGrad : D_anom = C T_e / (16 e B0) max(0, a0 |dn/dr| / n - g_c), on top of the reference D_ie (Drr_ie_coeff
               = 100). Stiff transport switched on by the density gradient: the hollow edge peak drives its own
               transport, wherever it forms.
each at nH_at_wall = 3e18 (the level of the best drr_ie_edge_mv_scan run) and 5e18 (the reference). Every other
setting from impurity_check/reference.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

mainVesselDens = [3e18, 5e18]               # nH_at_wall [m^-3]
bohmCoeffs = [0.25, 0.5, 1.0, 2.0]          # C of Bohm (1 = Bohm)
critCoeffs = [3.0, 10.0, 30.0]              # C of CritGrad (stiffness, in units of D_B)
critGrads = [0.5, 1.0]                      # g_c of CritGrad: critical a0 / L_n

scan = Scan(name='anomalous_transport_scan',
            cases={**{f'bohm_{c:g}_mainVessel_{number_label(mv)}':
                      {'D_anom': '"Bohm"', 'D_anom_coeff': c, 'Drr_ie_coeff': 1.0, 'nH_at_wall': mv, 'D_anom_relax': 0.2}
                      for mv in mainVesselDens for c in bohmCoeffs},
                   **{f'critgrad_{c:g}_crit_{g:g}_mainVessel_{number_label(mv)}':
                      {'D_anom': '"CritGrad"', 'D_anom_coeff': c, 'D_anom_crit': g, 'nH_at_wall': mv, 'D_anom_relax': 0.2}
                      for mv in mainVesselDens for g in critGrads for c in critCoeffs}},
            driver='D_anom', dIePerBin=True, maxParallel=10)


if __name__ == '__main__':
    scan_launcher.main(scan)
