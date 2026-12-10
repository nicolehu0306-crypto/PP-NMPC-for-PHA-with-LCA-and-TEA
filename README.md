# PP-NMPC-for-PHA-with-LCA-and-TEA
Simulation code for "Prescribed performance nonlinear model predictive control of fed-batch polyhydroxyalkanoate production with life cycle and techno-economic assessment"

DF.py is the Python code to fit the kinetics model with experimental data. Change the 'EXCEL_PATH' and 'OUTPUT_DIR' to the ones you use.

PP-NMPC.py is the code for the control of the nominal kinetics model.

rate_analysis.py is the work of the Section Origin of the Gain in PHA Content in the paper. Before running, please download model.py and nmpc.py into the same folder from https://github.com/jhumasadhukhan/PP-NMPC-PHA-fed-batch.

monte_carlo_kinetic_parameters.py is the work of the Section Random Perturbation of the Kinetic Parameters in the paper. Before running, please download model.py and nmpc.py into the same folder from https://github.com/jhumasadhukhan/PP-NMPC-PHA-fed-batch.

monte_carlo_summary.py is the summary statistics of the Monte Carlo study: reads every mc_cv*.json in the current folder (written by monte_carlo_kinetic_parameters.py)
