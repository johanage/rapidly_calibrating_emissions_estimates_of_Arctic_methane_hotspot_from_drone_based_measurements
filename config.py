import os
import torch
import numpy as np

N = 256;
# Root Dell computer
ROOT = #TODO : set root directory
PROJECT = #TODO : set project directory

projdir      = os.path.join(ROOT, PROJECT)
DATA_PATH    = os.path.join(projdir, "data")
#NOTE expect the data processing repository https://doi.org/10.5281/zenodo.19597182 to be in the same root as this analysis repository
MAP_PATH     = os.path.join(ROOT, "lagoon-pingo-analysis", "data")
RESULTS_PATH = os.path.join(projdir, "results")
PLOT_PATH    = os.path.join(projdir, "plots")     

# ----- random seeds -----
torch_seed = 1
numpy_seed = 2

# ---- common estimation configurations ------

# ----- EM alg. hyperparameters -----
# EM iterations
#N_EM        = 10
N_EM        = 40
# number of epochs of SGD
nepoch      = 5
# number of SGD iterations in the maximise step
N_EMmax     = 2
# M-step learning rate
lrate_Mstep = 0.1
# number of samples use for the Monte Carlo estimate of E_{theta ~ q*}[logp(y, theta | Psi)]
Nsamples    = 2000

# ------- UKI hyperparameters ----------
uki_version  = "UKI2"
delta_t      = .2
#Tstop        = 40
Tstop        = 80
mconstraints = "logit"

# Setup varnames and rng dict
param_keys      = ["R_0", "R_1", "c0", "a", "b", "p", "n", "wind_dir", "dsigmay_dx",]
prior_mean_rate = torch.tensor(5.)  # SOLUTION SOURCE RATE mg/s
bound_height    = [1,120]
# constraints on indices
I1 = 0
I2 = -1
dI1 = {i : I1 for i in range(13)}
dI2 = {i : I2 for i in range(13)}

# length of the concentration series for all flights
M_all = [
  1173, #  0
  673,  #  1
  877,  #  2
  1071, #  3
  1025, #  4
  1070, #  5
  1218, #  6
  1228, #  7
  1300, #  8
  991,  #  9
  1104, # 10
  1040, # 11
  1229, # 12
]


# parameter constraints
constraints_lower = torch.tensor([
  0, 0,       # R_1, R_2
  0.5,        # c0
  1e-8, 1e-8, # a, b
  1e-8, 1e-8, # p, n
  0,1e-2,     # phi, d sigmay/dx
], dtype = torch.float)

constraints_upper = torch.tensor([
  10*prior_mean_rate,  # R_1
  10*prior_mean_rate, # R_2
  3,                   # c0
  10., 2,              # a, b
  1., 1.,              # p, n
  2*np.pi, 2,          # phi, d sigmay/dx
], dtype = torch.float)

# box-constraints with scale to determine shape of resulting distribution
constraints_lower_psi = torch.tensor([
  # mu_phi
  constraints_lower.flatten()[-2].item(), 
  # k_Sigma
  1e-1, 
  # mu_c0
  constraints_lower.flatten()[2].item(), 
  # k_C0
  1e-1, 
], dtype = torch.float)

constraints_upper_psi = torch.tensor([
  # mu_phi
  constraints_upper.flatten()[-2].item(), 
  # k_Sigma
  1e1, 
  # mu_c0
  constraints_upper.flatten()[2].item(), 
  # k_C0
  1e1, 
], dtype = torch.float)

#####################################
# --- synthetic configurations -----#
#####################################
# SOLUTION NOISE LEVEL CONCENTRATION
noise_sol_conc = .01                         
# SOLUTION NOISE LEVEL WIND SPEED
noise_sol_windspeed = 1.5             
# SOLUTION NOISE LEVEL WIND DIRECTION
noise_sol_winddir   = 0.5             

# assumed noise level in the modeled concentration and wind measurements
std_meas_conc_synth      = 0.05  # noise level of the concentration signal in terms of mg/m^3
std_meas_windspeed_synth = 2.    # noise level of horizontal wind speed in terms m/s
std_meas_winddir_synth   = 1.    # noise level of wind direction in terms of radians

# prior median, also called constrained prior mean
prior_mean_constrained_synth = torch.tensor([
  10, 10,       # R1, R2
  1.37,         # c0
  3, 0.5,       # a, b
  0.5, 0.5,     # p, n
  float(np.pi), # phi
  0.1,          # K, dsigma_y^2/dx (assuming sigma_y^2(x) = Kx)
], dtype=torch.float)

# Define the initial hyperparameter vector before the EM-alg
Psi_constrained_synth = torch.tensor([
  prior_mean_constrained_synth.flatten()[-2], # mean wind direction
  1.,                                         # measurement covariance matrix factor
  prior_mean_constrained_synth.flatten()[2],  # mean background concentration c0
  1.,                                         # prior covariance matrix factor
], dtype=torch.float)

##############################
# --- real configurations ---#
##############################
# the relative noise level in the modeled concentration and wind measurements
std_meas_conc_real      = 0.05  # assumed obs. error std in mg/m^3
std_meas_windspeed_real = 1.5   # assumed obs. error std in m/s 
std_meas_winddir_real   = 0.5   # assumed obs. error std in radians

# prior mean 
prior_mean_constrained_real = torch.tensor([
  prior_mean_rate.item(), prior_mean_rate.item(),  # R1, R2
  1.37,                                            # c0
  2., 1.,                                          # a, b
  0.5, 0.3,                                        # p, n
  float(np.pi),                                    # phi
  0.125,                                           # K, dsigma_y^2/dx (assuming sigma_y^2(x) = Kx)
], dtype=torch.float)

# hyperprior mean
Psi_constrained_real = torch.tensor([
  prior_mean_constrained_real.flatten()[-2], # mean wind direction
  1.,                                        # measurement covariance matrix factor
  prior_mean_constrained_real.flatten()[2],  # mean background concentration c0
  1.,                                        # prior covariance matrix factor
], dtype=torch.float)

# Results files for different experiments
# -> EM
lseeds_string_synth_EM = """
TODO: run ls -l command in the directory with the flight result directories with naming convention f_#_seed_#seed
"""
lseeds_string_real_EM = """
"""

# -> GEM
lseeds_string_synth_GEM_unconstrained_kC0 = """
"""
lseeds_string_real_GEM_unconstrained_kC0 = """
"""

lseeds_string_synth_GEM_constrained_kC0 = """
"""
lseeds_string_real_GEM_constrained_kC0 = """
"""

# early stopping UKI T=5
lseeds_string_synth_GEM_constrained_kC0_earlystopping = """
"""
lseeds_string_real_GEM_constrained_kC0_earlystopping = """
"""

# T=40 N_EM=10
lseeds_string_synth_GEM_constrained_kC0_T40_Nem10 = """
"""

lseeds_string_real_GEM_constrained_kC0_T40_Nem10 = """
"""
