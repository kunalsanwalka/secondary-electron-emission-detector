"""
This script compares the reduced mirror model scan of Drr_ie_coeff_SOL, the multiplier of the ion-electron radial
diffusion coefficient D_ie on the SOL bins, to the SEE array.

The scan is in reduced_mirror_model/sol_drr_scan/: Drr_ie_coeff_SOL = 1 ... 500 (core Drr_ie_coeff = 100) at a
limiter bias current I_BIAS = 50 A (electron collection); every other setting is that of impurity_check/reference.
It needs the driver of ReducedMirrorTransport branch limiter-bias. See parameter_scan_plot.plot_parameter_scan()
for the plot; the colors are on a log scale.
"""

from parameter_scan_plot import plot_parameter_scan

simulation_directory = '/home/sanwalka/integrated_data_analysis/reduced_mirror_model/sol_drr_scan/'

if __name__ == "__main__":

    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # Times to plot (in seconds)
    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    plot_parameter_scan(shotnum, timeToPlotSim, timeToPlotExp, simulation_directory,
                        parameter='Drr_ie_coeff_SOL', parameterLabel=r'SOL $D_{ie}$ multiplier (core: 100)',
                        logScale=True, markLimiter=True, saveplot=True, detectorsToDrop=detectorsToDrop)
