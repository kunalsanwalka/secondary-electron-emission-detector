"""
Where things are: simulations, data, plots, and the two other code directories that are used here. Importing this module puts those two on
sys.path (compare_to_simulation of this repository, and integrated_data_analysis).
"""

import os
import sys

shinethruDir = '/home/sanwalka/shinethru/'
integratedDataAnalysisDir = '/home/sanwalka/integrated_data_analysis/'
compareToSimulationDir = shinethruDir + 'compare_to_simulation/'

scansDir = integratedDataAnalysisDir + 'reduced_mirror_model/'      # one directory per simulation scan, <scan>/<run>/
dataDir = shinethruDir + 'data/'                                    # not in git
lookupTableDir = shinethruDir + 'lookup_tables/'
plotDir = shinethruDir + 'plots/reduced_model/'

for path in (compareToSimulationDir, integratedDataAnalysisDir):
    if path not in sys.path:
        sys.path.append(path)


def scan_dir(scan):
    """Directory of a simulation scan, e.g. scan_dir('bohm_mv_scan')"""

    return os.path.join(scansDir, scan, '')
