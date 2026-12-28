"""
This script compares the reduced mirror model scan of the limiter bias current I_BIAS to the SEE array.

I_BIAS [A] is the net electron current the limiter collects from the SOL flux tubes (> 0: electron collection);
it needs the driver of ReducedMirrorTransport branch limiter-bias. The scan is in
reduced_mirror_model/limiter_bias_scan/; every other setting is that of impurity_check/reference.
See parameter_scan_plot.plot_parameter_scan() for the plot. The colors are on a symmetric log scale (linear below
1 A), since the scan includes 0 and spans two decades.
"""

from parameter_scan_plot import plot_parameter_scan

simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/limiter_bias_scan/'

if __name__ == "__main__":

    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    plot_parameter_scan(shotnum, timeToPlotSim, timeToPlotExp, simulation_directory,
                        parameter='I_BIAS', parameterLabel=r'$I_{bias}$ [A] (> 0: e- coll.)',
                        symlogThresh=1.0, saveplot=True, detectorsToDrop=detectorsToDrop)
