# compare_to_reduced_model

The reduced mirror model (ReducedMirrorTransport) against the WHAM diagnostics.

| directory | what is in it |
|---|---|
| `run_scans/` | starts the simulation scans, one short script per scan; `scan_launcher.py` does the work |
| `experiment/` | experimental data: loading, processing, figures of the data alone |
| `compare/` | simulations against the data, and the plots |
| `helpers/` | shared code |
| `analysis_notes/` | LaTeX notes |

Every script runs from any directory, e.g. `python compare/limiter_heat.py scan`. Figures go to `plots/reduced_model/` (`helpers/paths.py`).

## run_scans

    conda activate reduced_mirror_model_env
    python run_scans/bohm_mv_scan.py list                       # the cases, and which are done; starts nothing
    nohup python run_scans/bohm_mv_scan.py > scan.out 2>&1 &    # runs the cases that are not done

The output goes to `integrated_data_analysis/reduced_mirror_model/<scan>/`. New values of a parameter: add them to the scan's script; the
finished cases are skipped. A new scan: copy one of the scripts; if it needs its own driver, put `main_fsolve.py` in the scan directory.

## experiment

| file | data |
|---|---|
| `see_data.py` | SEE array: shine-through fraction, offset and background corrections, `mean_27_shots()` |
| `thomson_data.py`, `ela_data.py` | Thomson scattering, end loss analyzers |
| `halpha_data.py`, `halpha_filter.py` | H-alpha AXUV array and midplane D-alpha fibers; the angular response of the filter |
| `limiter_calorimeter_data.py` | limiter calorimeters, mapped to the midplane |
| `triple_probe_data.py`, `triple_probe_library.py` | triple probe; the library makes the .h5 files |
| `axuv_calibration_figures.py`, `axuv_fluctuations.py`, `beam_trip.py` | stand-alone analyses |

## compare

`reduced_model_vs_data.py` (SEE, whole 2D scan), `reduced_model_shinethru_fraction.py`, `reduced_model_radial_profiles.py`, and one
`reduced_model_<diagnostic>.py` for each of Thomson, ELA, H-alpha and the triple probe. The others are named after the scan they plot;
`parameter_scans.py` does the 1D scans of limiter bias, NBI energy, NBI impact parameter, SOL D_ie and SOL width.

## helpers

| file | what |
|---|---|
| `paths.py` | every directory; importing it makes `compare_to_simulation` and `integrated_data_analysis` importable |
| `model_output.py` | reading the simulations: profiles, parameters, D, synthetic SEE signal |
| `beam_stopping.py`, `shinethru_model.py` | stopping cross sections and energy components; predicted shine-through fraction |
| `neutralizer_efficiency.py`, `cross_sections.py` | neutralizer |
| `plotting.py`, `density_see_figure.py` | measured points, `save_figure()`; the density + synthetic SEE figure |
