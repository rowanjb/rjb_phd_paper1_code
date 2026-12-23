## Code relating to "Shallow Convective Plumes in the Southern Ocean Drive Deep Ocean Heat Release"

#### Directory contents
 - `analysis_model_heat_entrainment.py` : Estimating heat entrainment in our simulations
 - `analysis_mooring_atm_and_ice.py` : Evaluating atmospheric and sea ice conditions at the mooring
 - `analysis_mooring_time_series.py` : Opening and processing the mooring time series data
 - `cds_request.py` : For accessing Copernicus (ERA5) data
 - `cell_thickness_calculator.py` : Parametrically define model cell thicknesses
 - `experimental_design.py` : Preparing output for an MITgcm experiment
 - `figure_data_processing.py` : Illustrate the effects of WOA data processing
 - `figure_model_eval_1.py` : Compare the mooring to the model (1)
 - `figure_model_eval_2.py` : Compare the mooring to the model (2)
 - `figure_model_overview.py` : Overview of the model setup
 - `figure_mooring_atm_and_ice.py` : Overview of atmospheric and sea ice conditions
 - `figure_mooring.py` : Overview of mooring data
 - `figure_results.py` : Overview of key model results
 - `figure_supp_results_1.py` : Sensitivity analysis based on vertical heat anomaly
 - `figure_supp_results_2.py` : Sensitivity analysis based on vertical heat flux
 - `make_relax_mask.py` : Creating relaxation masks for the RBCS package
 - `example_mitgcm_setup` : See below

#### Model output reproducibility
The source code for the MITgcm is available at [https://doi.org/10.5281/zenodo.1409237](https://doi.org/10.5281/zenodo.1409237). We used checkpoint 69a. All simulations can be reproduced using input binary files generated with `experimental_design.py` and associated variables from the manuscript. Our model setup was built off the deep convection verification setup (`verification/tutorial_deep_convection`) with customisations applied to the `code/` and `input/` directories. Examples of these customisations for simulation S1 are provided in the directory `example_mitgcm_setup/`. Example output files for a select few timesteps are provided for verification purposes in `example_mitgcm_setup/example_output/`.
