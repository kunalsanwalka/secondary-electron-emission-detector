"""
This script compares the reduced mirror model scan of the NBI beam-centre impact parameter b0 to the SEE array.

The scan is in reduced_mirror_model/nbi_impact_scan/; every other setting is that of impurity_check/reference.
See parameter_scan_plot.plot_parameter_scan() for the plot.
"""

from parameter_scan_plot import plot_parameter_scan

simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/nbi_impact_scan/'

if __name__ == "__main__":

    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    plot_parameter_scan(shotnum, timeToPlotSim, timeToPlotExp, simulation_directory,
                        parameter='b0', parameterLabel=r'$b_0$ [m]',
                        saveplot=True, detectorsToDrop=detectorsToDrop)
