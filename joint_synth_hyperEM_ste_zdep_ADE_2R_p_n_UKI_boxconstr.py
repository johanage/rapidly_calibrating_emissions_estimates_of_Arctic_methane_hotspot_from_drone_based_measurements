# ---------------- Description ------------------------------------------------------------
# Estimating the methane surface flux using the Unscented Kalman inversion 
# and the solution to the multi-point source stationary mean-field advection-diffusion eq .
# ------------------------------------------------------------------------------------------

# general imports
import os, sys
import matplotlib as mpl
import pandas as pd
import torch, numpy as np
import xarray as xr
from torch.distributions import MultivariateNormal, LowRankMultivariateNormal

# utilitary imports
from functools import partial
from math import prod
from tqdm import tqdm
from loggers import logger_UKI
# alg and computational tools import
from constraints import box_constraints, inv_box_constraints
from forward import (
  ADEstation_zdep_transfields_forward_model, 
  conversion_concentration_density,
  G_phi,
  G_Uz,
  G_c,
)
from meanfield_filtering import joint_modified_UKI_step
from comptools import (
  inverse_via_cholesky,
  closest_indices_2Dsurf, 
  marginal_likelihood_gaussian_post_IS, 
  nearest_pos_def_mat, 
  Gaussian_Q_joint,
)
# plotting libs
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm
from matplotlib import colors
from matplotlib import colormaps
import seaborn as sns

# ----- load configuration -----
import config  # isort:skip

# ----- global configuration -----
# plotting config
mpl.rcParams['font.family'] = "sans-serif" 
mpl.rcParams['font.size'] = 18
mpl.use("qt5agg")

# torch device config
device = torch.device("cpu")
# if GPU available
gpu_avail = torch.cuda.is_available()
if gpu_avail:
  device = torch.device("cuda:0")
  torch.cuda.set_device(device)

# ----- EM alg. hyperparameters -----
# EM iterations
N_EM        = config.N_EM
# number of epochs of SGD
nepoch      = config.nepoch
# number of SGD iterations in the maximise step
N_EMmax     = config.N_EMmax
# M-step learning rate
lrate_Mstep = config.lrate_Mstep
# number of samples use for the Monte Carlo estimate of E_{theta ~ q*}[logp(y, theta | Psi)]
Nsamples    = config.Nsamples

# ------- UKI hyperparameters ----------
uki_version  = config.uki_version
delta_t      = config.delta_t
Tstop        = config.Tstop
mconstraints = config.mconstraints

# ------- STE hyperparameters ---------
prior_mean_rate          = config.prior_mean_rate     # SOLUTION SOURCE RATE mg/s

# solution error stds
std_noise_meas_winddir   = config.noise_sol_winddir   # noise level of wind direction in terms of radians
std_noise_meas_windspeed = config.noise_sol_windspeed # noise level of horizontal wind speed in terms m/s
std_noise_meas_conc      = config.noise_sol_conc      # noise level of the concentration signal in terms of mg/m^3

# assumed error stds
std_meas_conc      = config.std_meas_conc_synth 
std_meas_windspeed = config.std_meas_windspeed_synth 
std_meas_winddir   = config.std_meas_winddir_synth 

# manual random seeds for sampling
generator_mb = torch.Generator(device="cpu")
generator_mb.initial_seed()
Nseed = generator_mb.seed()
generator_mb.manual_seed(Nseed)

# mask all points with alt under this value
bound_height = config.bound_height

# get flight from argv and set bounds on indices
Nflight = int(sys.argv[1])
dI1, dI2 = config.dI1, config.dI2
I1, I2 = dI1[Nflight], dI2[Nflight]
# Set the flight to be used in inference
fileindex = [Nflight]

# Get methane measuremnet example 
tensordir = "nonavg_xref517023_yref8685187"
fn_suffixes = [x[3:] for x in os.listdir(os.path.join(config.DATA_PATH, tensordir) ) if "ch4_" in x]
fn_suffixes = sorted(fn_suffixes)

# load tensors from path
path = os.path.join(config.DATA_PATH, tensordir)

# load measurement positions
len_file = []
measurement_real, measurement_real_ppm, northing, easting, tfs, h_ortho, u, v, w = (torch.tensor([], dtype=torch.float),)*9
# TODO double check reference positions used for measurement tensors and sourcepositions
for ifile in fileindex: 
  # choose specific flight
  fn_suffix   = fn_suffixes[ifile]
  print("Loading file: ", fn_suffix)

  # filenames
  fn_meas     = "ch4" + fn_suffix
  fn_temp     = "T_anem_degC" + fn_suffix
  fn_pressure = "P_anem_kPA" + fn_suffix
  fn_north    = "northing" + fn_suffix
  fn_east     = "easting" + fn_suffix
  fn_tfs      = "tfs" + fn_suffix
  fn_h_ortho  = "h_ortho" + fn_suffix
  fn_u        = "u" + fn_suffix
  fn_v        = "v" + fn_suffix
  fn_w        = "w" + fn_suffix

  # load measurement data
  meas_ppm = torch.load(os.path.join(path, fn_meas),  weights_only=True)
  measurement_real_ppm = torch.concat(
    [measurement_real_ppm, meas_ppm],
    dim = 0,
  )
  pressure     = torch.load(os.path.join(path, fn_pressure), weights_only=True)
  temperature  = torch.load(os.path.join(path, fn_temp), weights_only=True)
  meas_density = conversion_concentration_density(
    concentration = meas_ppm,
    pressure      = pressure,
    temperature   = temperature,
  )
  # concat the density measurements to the measurment_real tensor used later as observations in inference
  measurement_real = torch.concat(
    [measurement_real, meas_density],
    dim = 0,
  )
  northing = torch.concat(
    [northing, torch.load(os.path.join(path, fn_north), weights_only=True)],
    dim = 0,
  )
  easting  = torch.concat(
    [easting, torch.load(os.path.join(path, fn_east),  weights_only=True)],
    dim = 0,
  )
  tfs = torch.concat(
    [tfs, 1e-9*torch.load(os.path.join(path, fn_tfs),   weights_only=True)],
    dim = 0,
  )
  # orthometric height
  h_ortho = torch.concat(
    [
      h_ortho, 
      torch.load(os.path.join(path, fn_h_ortho),   weights_only=True)
    ],
    dim = 0,
  )
  u = torch.concat(
    [u, torch.load(os.path.join(path, fn_u),   weights_only=True)],
    dim = 0,
  )
  v = torch.concat(
    [v, torch.load(os.path.join(path, fn_v),   weights_only=True)],
    dim = 0,
  )
  w = torch.concat(
    [w, torch.load(os.path.join(path, fn_w),   weights_only=True)],
    dim = 0,
  )

  # compute nonan mask for all vars
  mask_nonan = ~(northing.isnan() + measurement_real.isnan() ) \
    & (h_ortho > bound_height[0]) \
    & (h_ortho < bound_height[1])
  # append to list over number of measurement each flight or group of flight used for inference
  len_file.append( mask_nonan.sum() )

# Masking for predetermined source locations
# - thermal cold spot
sourcepos_coldspot = torch.load(os.path.join(config.DATA_PATH, "coldspot_sourcepos_f11_xref_517023_yref_8685187.pt"), weights_only=True)
sourcepos_coldspot[2] -= 32.388
sourcemask_coldspot = torch.load(os.path.join(config.DATA_PATH, "coldspot_sourcemask_N256_f11_xref_517023_yref_8685187.pt"), weights_only=True )
Ns_cold = sourcemask_coldspot.sum().item()

# - thermal hot spot
sourcepos_hotspot = torch.load(os.path.join(config.DATA_PATH, "hotspot_sourcepos_f11_xref_517023_yref_8685187.pt"),weights_only=True)
sourcepos_hotspot[2] -= 32.388
sourcemask_hotspot = torch.load(os.path.join(config.DATA_PATH, "hotspot_sourcemask_N256_f11_xref_517023_yref_8685187.pt"), weights_only=True )
Ns_hot  = sourcemask_hotspot.sum().item()

# divide in different indices
nsources   = Ns_cold + Ns_hot 
indices_source = torch.arange(nsources)
ind_s1 = indices_source[:Ns_cold]
ind_s2 = indices_source[Ns_cold:]
assert len(ind_s2) == Ns_hot
ind_s      = [
  ind_s1, 
  ind_s2
]
N_sc       = len(ind_s)
sourcemask = sourcemask_coldspot + sourcemask_hotspot
sourcemask = sourcemask.clone().type(torch.bool)

# ------------ 3D coordinates of the surface : from the digital elevation model ------------ 
surface   = torch.load(os.path.join(config.DATA_PATH, "surface_N256_xref_517023_yref_8685187.pt"),weights_only=True)
surface[2] -= 32.388

# update source index subset split according to the curr. nr. of true elements in the subset
sourcepos   = surface[:,sourcemask.ravel()]
assert (sourcepos - torch.cat([sourcepos_coldspot, sourcepos_hotspot], dim=1)).sum() == 0

# interp to fill nan values
h_orthointerp   = torch.tensor(np.interp(np.arange(len(h_ortho.flatten() ) ), np.arange(len(h_ortho.flatten() ) )[~h_ortho.isnan()], h_ortho.numpy()[~h_ortho.isnan()] ) )
h_ortho         = h_orthointerp.clone()

# make a mask to mask out all the nan values in the positional data
mask_nonan = ~(northing.isnan() + measurement_real.isnan() ) \
  & (h_ortho > bound_height[0]) \
  & (h_ortho < bound_height[1])

# get the indices of the pixel in a NxN domain closest to each hor. meas. pos.
N = 256 # resolution of discretised domain in R^(3,N,N)
indices_closest, unique_i, icount, measmask = closest_indices_2Dsurf(
  easting = easting[mask_nonan],
  northing = northing[mask_nonan],
  N = N,
)

# set tensors to given index bounds
measurement_real = measurement_real[mask_nonan][I1:I2]
northing         = northing[mask_nonan][I1:I2]
easting          = easting[mask_nonan][I1:I2]
tfs              = tfs[mask_nonan][I1:I2]
h_ortho_nosel    = h_ortho[mask_nonan]
zmeas_wind_all   = h_ortho_nosel.type(torch.float).to(device)
h_ortho          = h_ortho[mask_nonan][I1:I2]

assert measurement_real.shape == northing.shape
assert measurement_real.shape == easting.shape
assert measurement_real.shape == tfs.shape
M_c = len(measurement_real.flatten())
print("Ended up with ", M_c, " measurements after filtering out measurements outside the height bounds and what we consider redundant measurements")

# measurement positions
measpos = torch.nan * torch.ones((3,) + measurement_real.shape)
measpos[0] = easting
measpos[1] = northing
measpos[2] = h_ortho

# compute the mean wind speed and direction
mask_wind       = ~(u.isnan() + v.isnan() + w.isnan())
windspeed_mean  = (u[mask_wind]**2 + v[mask_wind]**2 + w[mask_wind]**2).pow(0.5).mean()
wind_dir        = torch.arctan2(u[mask_wind], v[mask_wind])
Mphi            = len(wind_dir.flatten())
wind_dir        = torch.arctan2(u[mask_wind], v[mask_wind]) 
wind_dir_mean   = (wind_dir.mean() + 2*np.pi)%(2*np.pi)
wind_dir_std    = wind_dir.std() 
wind_dir_median = (wind_dir.median() + 2*np.pi)%(2*np.pi)

# Move all relevant tensors to GPU
sourcemask     = sourcemask.type(torch.bool).to(device)
surface        = surface.type(torch.float).to(device)
sourcepos      = sourcepos.type(torch.float).to(device)
measpos        = measpos.to(device)

# --------------------------------------------------------------
# ------------------- Prior and constraints --------------------
# --------------------------------------------------------------

# ---- Apply box constraints to get parameter-values in transformed space ----
# load parameter constraints from config
constraints_lower = config.constraints_lower.to(device)[None]
constraints_upper = config.constraints_upper.to(device)[None]
# Define constraints functions using only theta as args
fconstraints = partial(
  box_constraints,
  method = mconstraints,
  tmin   = constraints_lower,
  tmax   = constraints_upper,
)

finv_constraints = partial(
  inv_box_constraints,
  method = mconstraints,
  tmin   = constraints_lower,
  tmax   = constraints_upper,
)
# ------------------ Setting up synthetic measurements ----------------------
# Defining the solution of the parameters
psol         = .2
nsol         = .1
alpha_sol    = 2 + psol - nsol
nu_sol       = (1 - nsol) / alpha_sol
wind_dir_sol = wind_dir_median.item()
print("wind_dir_sol", wind_dir_sol)
# set the constrained solution because this is related to the physical solution
theta_sol_constrained = torch.tensor([
  prior_mean_rate, prior_mean_rate, # R_1, R_2
    1.35,         # c0
    1.8, 0.2,     # a, b
    psol, nsol,   # p, n
    wind_dir_sol, # phi
    .1,          # dsigma_y/dx (assuming sigma_y is linear in dsigma_y/dx
], dtype = torch.float).to(device)
theta_sol = theta_sol_constrained.clone()
theta_sol = finv_constraints(theta_sol)

################################################################################################
########################## Forward Operators START #############################################
################################################################################################

# Forward model for the wind direction
G_phi = partial(
  G_phi,
  Mphi         = Mphi,
  fconstraints = fconstraints,
)

# compute the wind direction 
# with real wind measurements : noisy_measured_winddir = torch.arctan(u[mask_nonan]**2 + v[mask_nonan]**2)**.5
measured_winddir         = G_phi(theta_sol).flatten().type(torch.float) 
M_winddir                = len(measured_winddir.squeeze())
Sigma_sol_winddir        = std_noise_meas_winddir**2*torch.eye(*measured_winddir.diag().shape).type(torch.float).to(device) 
noise_distr_winddir      = MultivariateNormal(0*measured_winddir, Sigma_sol_winddir)
noise_meas_winddir       = noise_distr_winddir.sample().to(device).type(torch.float) 
noisy_measured_winddir = (noise_meas_winddir + measured_winddir).type(torch.float)

# Forward model for the vertical wind profile
G_Uz = partial(
  G_Uz,
  z            = measpos[2],
  fconstraints = fconstraints,
)

# compute the wind speed 
# with real wind measurements : noisy_measured_windspeed = (u[mask_nonan]**2 + v[mask_nonan]**2)**.5
measured_windspeed       = G_Uz(theta_sol, z = h_ortho_nosel.to(device)).flatten().type(torch.float) 
M_windspeed              = len(measured_windspeed.squeeze())
Sigma_sol_wind           = std_noise_meas_windspeed**2*torch.eye(*measured_windspeed.diag().shape).type(torch.float).to(device) 
noise_distr_wind         = MultivariateNormal(0*measured_windspeed, Sigma_sol_wind)
noise_meas_windspeed     = noise_distr_wind.sample().to(device).type(torch.float) 
noisy_measured_windspeed = (noise_meas_windspeed + measured_windspeed).type(torch.float)

# Forward model for concentration (use the A operator notation from compressed sensing)
G_c = partial(
  G_c,
  measpos      = measpos,
  sourcepos    = sourcepos,
  device       = device,
  fconstraints = fconstraints,
  ind_s        = ind_s,
)
# Generate the synthetic noiseless measurment
measurement_conc = G_c(theta_sol).flatten() # inference on real measurements : noisy_measurement = measurement_real.clone().to(device)
# get nr meas. 
M_c = len(measurement_conc.flatten())

# ----- Set up the noisy measurements using the std. error parameter
Sigma_sol_conc      = std_noise_meas_conc**2*torch.eye(*measurement_conc.diag().shape).to(device)
noise_distr         = MultivariateNormal(
  loc               = measurement_conc*0, 
  covariance_matrix = Sigma_sol_conc,
) 
noise_meas          = noise_distr.sample().to(device)
noisy_measurement_conc   = measurement_conc + noise_meas 

# plot to check noiseless and noisy concentration
if False:
  plt.plot(measurement_conc.cpu())
  plt.scatter(np.arange(M_c), noisy_measurement_conc.cpu(), color="black", marker="o", s=10, alpha=0.5)
  plt.show()

# Make the joint forward operator
def forward_operator_joint(theta):
  Gout_winddir       = G_phi(theta)
  Gout_windspeed     = partial(G_Uz, z = zmeas_wind_all)(theta)
  Gout_concentration = partial(G_c, measpos = measpos)(theta)
  return torch.concat([Gout_winddir, Gout_windspeed, Gout_concentration], dim=1)

# equivalent with doing getting the output of the forward model and adding the concatenated noise
noisy_joint_measurements = torch.concatenate([noisy_measured_winddir, noisy_measured_windspeed, noisy_measurement_conc,])

################################################################################################
########################## Forward Operators END ###############################################
################################################################################################

# ------------- Covaraiance prior for the measurement ----------------------------------
# -> define joint covariance matrix as block diag of all (equiv with initial assumption of no correlation between the measurements)
cov_meas_prior           = std_meas_conc**2 * torch.eye(M_c,M_c).to(device)
cov_meas_prior_windspeed = std_meas_windspeed**2 * torch.eye(M_windspeed,M_windspeed).to(device)
cov_meas_prior_winddir   = std_meas_winddir**2 * torch.eye(M_winddir,M_winddir).to(device)
cov_meas_prior_joint     = torch.block_diag(cov_meas_prior_winddir, cov_meas_prior_windspeed, cov_meas_prior)

# ----------------- Prior for parameters --------------------------
prior_mean_constrained = config.prior_mean_constrained_synth.to(device)
prior_mean = prior_mean_constrained.clone()
prior_mean = finv_constraints(prior_mean).flatten()

# define the prior covariance matrix
# NOTE : the mean was directly translatable to the physical values but the stds are not
# -> notice there is no inverse constraint function applied here
prior_std  = torch.ones(prior_mean_constrained.shape, dtype=torch.float).to(device)
prior_cov = prior_std.pow(2.).flatten().diag()

# --------- plot the covariance matrix last control before inference ----------------
# Setup varnames and rng dict
param_keys = config.param_keys

# Suffix for savefiles 
fn_suffix = "hyperEM_p_n_seed{seed}_{uki_version}_N{N}_M{M}_dt{dt}_Tstop{Tstop}_{add}".format(
  seed        = Nseed,
  uki_version = uki_version,
  N           = sourcemask.size()[0],
  M           = M_c,
  dt          = delta_t,   # initial step length 
  Tstop       = Tstop,
  add         = "multisource", 
)

# log for E-step
log = pd.DataFrame()

# log for M-step
log_mstep = pd.DataFrame()

# progressbar setup
progress_bar = tqdm(
  desc  = "Train UKI",
  total = N_EM,
)

# load log to build on estimated parameters from prev flights
log_subdir =  "synth"

# save all multidimensional tensors / arrays
# -> they can't be saved in attributes in log file
# -> save_dir the same as subdir for loading the log files
s_fileindex = "{}_"*len(fileindex)
s_fileindex = s_fileindex.format(*fileindex)
save_dir = os.path.join(
  config.RESULTS_PATH, 
  "uki", log_subdir, 
  "f_%s_seed_%i"%(s_fileindex,Nseed),
)
if not os.path.exists(save_dir):
  os.mkdir(save_dir)

# store the original prior mean vector and covariance matrix to be used in the update using the hyperparameters
prior_mean_orig = prior_mean.clone()
prior_cov_orig  = prior_cov.clone()
cov_meas_prior_joint_orig = cov_meas_prior_joint.clone()

# save all other tensors relevant for plotting
################ General tensors to be saved ##########################################################
torch.save(theta_sol.cpu(),              os.path.join(save_dir, "theta_sol.pt"))
torch.save(prior_mean_constrained.cpu(), os.path.join(save_dir, "prior_mean_constr.pt"))
torch.save(prior_mean_orig.cpu(),        os.path.join(save_dir, "prior_mean_orig.pt"))
torch.save(prior_cov_orig.cpu(),         os.path.join(save_dir, "prior_cov_orig.pt"))
torch.save(sourcemask.cpu(),             os.path.join(save_dir, "sourcemask.pt"))
torch.save(constraints_lower.cpu(),      os.path.join(save_dir, "constraints_lower.pt"))
torch.save(constraints_upper.cpu(),      os.path.join(save_dir, "constraints_upper.pt"))
torch.save(cov_meas_prior_joint_orig.cpu(), os.path.join(save_dir, "cov_meas_orig.pt"))

################ Concentration measurement and related tensors ########################################
torch.save(measpos.cpu(),             os.path.join(save_dir, "meas_pos.pt"))
torch.save(measurement_real.cpu(),    os.path.join(save_dir, "meas_real.pt"))
torch.save(measurement_conc.cpu(),         os.path.join(save_dir, "meas_synth_noiseless.pt"))
torch.save(noise_meas.cpu(),          os.path.join(save_dir, "noise_meas_synth.pt"))
torch.save(Sigma_sol_conc.cpu(),      os.path.join(save_dir, "Sigma_sol_conc.pt"))
torch.save(noisy_measurement_conc.cpu(),   os.path.join(save_dir, "noisy_measurement_synth.pt"))

################  Wind measurement and related tensors ################################################
torch.save(cov_meas_prior_windspeed.cpu(), os.path.join(save_dir, "cov_meas_windspeed_orig.pt"))
torch.save(zmeas_wind_all.cpu(),           os.path.join(save_dir, "zmeas_wind_all.pt"))
# NOTE these are the noiseLESS wind measurements
torch.save(measured_windspeed.cpu(), os.path.join(save_dir, "measured_windspeed.pt"))
# NOTE this is the NOISE of the wind measurements
torch.save(noise_meas_windspeed.cpu(),     os.path.join(save_dir, "noise_meas_windspeed.pt"))
torch.save(Sigma_sol_wind.cpu(),           os.path.join(save_dir, "Sigma_sol_wind.pt"))
torch.save(h_ortho_nosel.cpu(),            os.path.join(save_dir, "h_ortho_nosel.pt"))
torch.save(noisy_measured_windspeed.cpu(), os.path.join(save_dir, "noisy_measured_windspeed_synth.pt"))

################  Wind measurement and related tensors ################################################
torch.save(cov_meas_prior_winddir.cpu(), os.path.join(save_dir, "cov_meas_winddir.pt"))
# NOTE these are the noiseLESS wind direction 
torch.save(measured_winddir.cpu(),   os.path.join(save_dir, "measured_winddir.pt"))
# NOTE this is the NOISE of the wind direction
torch.save(noise_meas_winddir.cpu(),      os.path.join(save_dir, "noise_meas_winddir.pt"))
torch.save(Sigma_sol_winddir.cpu(),       os.path.join(save_dir, "Sigma_sol_winddir.pt"))
torch.save(noisy_measured_winddir.cpu(),  os.path.join(save_dir, "noisy_measured_winddir_synth.pt"))

#########################################################################################################
################### START EM-alg     ####################################################################
#########################################################################################################
# load hyperparam constraints from config
constraints_lower_psi = config.constraints_lower_psi.to(device)
constraints_upper_psi = config.constraints_upper_psi.to(device)

# save hyperparameter constraints
torch.save(constraints_lower_psi.cpu(), os.path.join(save_dir, "constraints_lower_psi.pt"))
torch.save(constraints_upper_psi.cpu(), os.path.join(save_dir, "constraints_upper_psi.pt"))
  
# Define constraints functions using only theta as args
fconstraints_psi = partial(
  box_constraints,
  method = mconstraints,
  tmin   = constraints_lower_psi,
  tmax   = constraints_upper_psi,
)
  
finv_constraints_psi = partial(
  inv_box_constraints,
  method = mconstraints,
  tmin   = constraints_lower_psi,
  tmax   = constraints_upper_psi,
) 

# Define the initial hyperparameter vector before the EM-alg
# load initial Psi constrained from config
Psi_constrained = config.Psi_constrained_synth.to(device)
Psi = finv_constraints_psi(Psi_constrained)
# NOTE: only if prior cov factor is not allowed to be constrained
#Psi[-1] = 1

# Define the hyperprior
prior_mean_psi = Psi.clone()[None].to(device)
prior_cov_psi  = torch.eye(*(len(Psi.flatten()),)*2).to(device)
P_psi          = inverse_via_cholesky(prior_cov_psi)

# save tensors
torch.save(prior_mean_psi.cpu(), os.path.join(save_dir, "prior_mean_psi.pt"))
torch.save(prior_cov_psi.cpu(),  os.path.join(save_dir, "prior_cov_psi.pt"))
torch.save(P_psi.cpu(),          os.path.join(save_dir, "prior_precision_psi.pt"))

# want the .grad field to be populated for a non-leaf Tensor, use .retain_grad() on the non-leaf Tensor
Psi.requires_grad = True
Psi = Psi.to(device)
# NOTE Psi is a non-leaf Tensor
Psi.retain_grad()
optimiser_Mstep = torch.optim.Adam([Psi], lr=lrate_Mstep)

#########################################################################################################
################### EM-alg. loop ########################################################################
#########################################################################################################
# -------------------- Check the prior before inference -------------------------------------------------
# plot empirical and kernel density estimations of marginal prior distribution before constraints
plot_priors = False 
if plot_priors:
  sns_param_keys = ["$%s$"%x for x in ("R_1", "R_2", "c_0", "a", "b", "p", "n", "\\phi", "d\\sigma_y/dx")]

  prior = MultivariateNormal(loc = prior_mean, covariance_matrix = prior_cov)
  sample_prior = prior.sample([1000])
  df_prior_sampled = pd.DataFrame(
    sample_prior.cpu().numpy(),
    columns = sns_param_keys,
  )
  g = sns.PairGrid(df_prior_sampled)
  g.map_upper(sns.histplot)
  g.map_lower(sns.kdeplot, fill=True)
  g.map_diag(sns.histplot, kde=True)
  g.savefig(os.path.join(config.PLOT_PATH, "prior_illustration.png"))

  # constrained prior distribution
  constrained_sample_prior = fconstraints(sample_prior)
  df_constr_prior_sampled = pd.DataFrame(
    constrained_sample_prior.cpu().numpy(),
    columns = sns_param_keys,
  )
  g = sns.PairGrid(df_constr_prior_sampled)
  g.map_upper(sns.histplot)
  g.map_lower(sns.kdeplot, fill=True)
  g.map_diag(sns.histplot, kde=True)
  g.savefig(os.path.join(config.PLOT_PATH, "constrained_prior_illustration.png"))
  plt.show()

# ------------------------ Prior check passed ----------------------------------------------------- 

# store the original prior mean vector and covariance matrix to be used in the update of the hyperparameters
prior_mean_orig = prior_mean.clone()
prior_cov_orig  = prior_cov.clone()

# ---- Update the hyperparameter with optimised values of Psi ----
# -> updating the prior mean wind direction and prior covar
with torch.no_grad():
  prior_mean           = prior_mean_orig.clone()
  prior_mean[2]        = Psi[2]
  prior_mean[-2]       = Psi[0]
  #prior_cov            = Psi[3]**2 * prior_cov_orig
  Psi_constr           = fconstraints_psi(Psi).flatten()
  prior_cov            = Psi_constr[3] * prior_cov_orig
  cov_meas_prior_joint = Psi_constr[1] * cov_meas_prior_joint_orig.clone()

for iEM in range(N_EM):
  # set the mean and the covariance of UKI to the prior mean and covariance to initiatie the algorithm
  m = prior_mean.clone()
  C = prior_cov.clone()

  # add the prior for each epoch to the log
  dlog = {}
  dmeans = {"mean_%s"%name : mean.item() for name, mean  in zip(param_keys, m)}
  dlog.update(dmeans)
  dstds  = {"Cdiag_%s"%name : var.item() for name, var  in zip(param_keys, C.diag() )}
  dlog.update(dstds)
  dstds  = {"std_%s"%name : torch.sqrt(var).item() for name, var  in zip(param_keys, C.diag() )}
  dlog.update(dstds)

  # Compute precision matrices from the measurement noise covariance matrices
  Pmatrix = inverse_via_cholesky(cov_meas_prior_joint)

  # put components together
  dy        = noisy_joint_measurements - forward_operator_joint(m[None])
  dy        = dy.squeeze()
  yloss     = .5 * dy @ Pmatrix @ dy 
  optim_err = yloss         # prior term is zero when m is initialised at prior_mean  

  # append to log
  dlog.update({
    "yloss"       : yloss.item(),
    "loss_reg"    : 0,
    "optimerr"    : optim_err.item(),
    "DKL_P0_Pt"   : 0,
    "DKL_Pt-1_Pt" : 0,
    "frobC"       : C.norm(p="fro").item(),
  }) 

  # add prior (diagnostic)information to the log
  app_log = pd.DataFrame(dlog, index = [0])
  log = pd.concat([log, app_log], ignore_index=True, sort=False)

  #########################################################################################################
  ################### Expectation step START ##############################################################
  #########################################################################################################
  # ---- Define the Q-function befor the EM-alg ----
  # Precision matrix from the prior covariance
  P_priorcov = inverse_via_cholesky(prior_cov)

  # make a function that only takes in the new Psi and Psi' through the samples of theta from post_UKI
  # NOTE that the prior mean is the mean computed from the previous EM iteration
  Q_Psi_Psiprime = partial(
    Gaussian_Q_joint,
    y                = noisy_joint_measurements,
    forward_op       = forward_operator_joint,
    prior_mean       = prior_mean,
    Sigma_0          = prior_cov,
    Sigma_0_inv      = P_priorcov,
    Sigma_eta        = cov_meas_prior_joint,
    Sigma_eta_inv    = Pmatrix,
    fconstraints_psi = fconstraints_psi,
    device           = device,
  )
  
  # -------- Likelihood tempering loop --------- 
  for t in range(Tstop):
    # --------------- Compute the 2nd order statitistic joint update ---------------------
    mnext, Cnext = joint_modified_UKI_step(
      forward_op   = forward_operator_joint,
      y            = noisy_joint_measurements,
      cov_meas     = cov_meas_prior_joint,
      mean_prior   = prior_mean,
      cov_prior    = prior_cov,
      m            = m,
      C            = C,
      delta_t      = delta_t,
      method       = uki_version,
      device       = device,
      eps_chol     = 1e-5,
    )
    # add to log
    log = logger_UKI(
      y          = noisy_joint_measurements,
      forward_op = forward_operator_joint,
      cov_meas   = cov_meas_prior_joint,
      mean_prior = prior_mean,
      cov_prior  = prior_cov,
      mnext      = mnext,
      Cnext      = Cnext,
      m          = m,
      C          = C,
      device     = device,
      log        = log,
      str_var    = "",
      varnames   = param_keys,
    )
    # Update current values for computing the next
    m = mnext.clone()
    C = Cnext.clone()

    # save the mean and the covariance to compare improvement between each M-step
    torch.save(m.cpu(), os.path.join(save_dir, "posterior_mean_%i.pt"%iEM))
    torch.save(C.cpu(), os.path.join(save_dir, "posterior_covariance_%i.pt"%iEM))
    # update progbar
    progress_bar.set_postfix(
      **{
        "D_KL(P_t, P_t-1)" : log["DKL_Pt-1_Pt"].values[-1],
        "t"        : t,
      }
    )

  #########################################################################################################
  ################### Expectation step END ################################################################
  #########################################################################################################
  
  #########################################################################################################
  ################### Maximisation step setup #############################################################
  #########################################################################################################
 
  # Enforce pos. def. for sampling of MV-Gaussian using product of Chol decomp is used rather than C
  L = torch.linalg.cholesky(C)
  Cposdef = L@L.T
  if not torch.allclose(C/C.norm(p=2), Cposdef/C.norm(p=2), atol=1e-2):
    print(torch.allclose(C/C.norm(p=2), Cposdef/C.norm(p=2), atol=1e-2))
    breakpoint()
  
  assert torch.allclose(C/C.norm(p=2), Cposdef/C.norm(p=2), atol=1e-2) 
  postUKI = MultivariateNormal(loc = m, covariance_matrix = Cposdef)

  #########################################################################################################
  ################### Maximise step START #################################################################
  #########################################################################################################
  if iEM < N_EM - 1:
    # progressbar setup
    progress_bar_epoch = tqdm(
      desc  = "Epoch",
      total = nepoch,
    )
    # sample outside of SGD to reuse samples
    # -> break samples up in N_EMmax equal mini-batches to gain stochastic gradients
    theta_sampled = postUKI.expand(batch_shape=(Nsamples,) ).sample().to(device)
    yhat_sampled  = forward_operator_joint(theta_sampled)
    for i_epoch in range(nepoch):
      indices_mb = torch.randperm(Nsamples).reshape(N_EMmax, Nsamples // N_EMmax)
      for i_EMmax in range(N_EMmax):
        # appxomate the integral with the minibatch samples
        Q_Psi = partial(
          Q_Psi_Psiprime, 
          theta_sampled = theta_sampled[indices_mb[i_EMmax]],
          yhat          = yhat_sampled[indices_mb[i_EMmax]],
        )
        # --- Optimiser routine for one gradient descent step -----------
        optimiser_Mstep.zero_grad()
        # define MAP objective
        # -> prior_mean_psi.shape = (1, dim(psi))
        minus_Qvalue_minus_log_p_Psi = (1 / N_EMmax) * (
          Q_Psi(Psi=Psi) \
          + 0.5 * torch.einsum("ij, jk, ik -> i", Psi - prior_mean_psi, P_psi, Psi - prior_mean_psi).mean()
        )
        # backwards pass on MAP objective to get gradients 
        minus_Qvalue_minus_log_p_Psi.backward()
        #... and update uconstrained hyperparams
        optimiser_Mstep.step()  

        # ---- Update log of M-step ------
        dlog = {
          "Epoch"                       : i_epoch,
          "EM iteration"                : iEM, 
          "M-step iteration"            : i_EMmax, 
          "minus type-II MAP objective" : minus_Qvalue_minus_log_p_Psi.item()
        }
        # add the unconstrained hyperparams to the log
        dlog.update({
          "Psi_%i"%iPsi : Psi[iPsi].item() for iPsi in range(len(Psi))
        })
        # add the gradients of the hyperparameters to the log to check convergence within each M-step (argmax/argmin problem)
        dlog.update({
          "dminMAPII_dPsi_%i"%iPsi  : Psi.grad[iPsi].item() for iPsi in range(len(Psi))
        })
        log_mstep = pd.concat([
          log_mstep, 
          pd.DataFrame(dlog, index = [0]),        
        ], ignore_index=True, sort=False)

      # update progress bar for M-step
      progress_bar_epoch.set_postfix(
        **{
          "-Q-log(Psi)" : log_mstep["minus type-II MAP objective"].values[-1],
          "i"  : i_epoch,
          }
      )
      progress_bar_epoch.update(1)

    # ---- Update the hyperparameter with optimised values of Psi ----
    # -> updating the prior mean wind direction and prior covar
    with torch.no_grad():
      prior_mean           = prior_mean_orig.clone()
      prior_mean[2]        = Psi[2]
      prior_mean[-2]       = Psi[0]
      #prior_cov            = Psi[3]**2 * prior_cov_orig
      Psi_constr           = fconstraints_psi(Psi).flatten()
      prior_cov            = Psi_constr[3] * prior_cov_orig
      cov_meas_prior_joint = Psi_constr[1] * cov_meas_prior_joint_orig.clone()
       
  # update progress bar
  progress_bar.update(1)
  
#########################################################################################################
################### Maximisation step END   #############################################################
#########################################################################################################

# save the M-step log
log_mstep.to_pickle(os.path.join(save_dir, "log_mstep_%s.pkl"%fn_suffix))

# Save the posterior covariance matrices
torch.save(C.cpu(), os.path.join(save_dir, "posterior_covariance.pt"))
 
#########################################################################################################
################### END EM-alg.   #######################################################################
#########################################################################################################

#########################################################################################################
################### Evaluation of results ###############################################################
#########################################################################################################
prior_mean = prior_mean.detach()
prior_cov  = prior_cov.detach()

# ----------------------- Add epoch and step to the log ---------------------------
log = log.assign(
  step  = np.tile(np.concat([np.array([0]), np.arange(Tstop)]), N_EM),
)

# adding important information to log attributes
log = log.to_xarray()
log.attrs = {
  "algorithm"           : uki_version,
  "param_keys"          : param_keys,
  "stopping_time"       : Tstop,
  "time_step_size"      : delta_t,
  "method_constraints"  : mconstraints,
  "prior_mean_rate"     : prior_mean_rate.item(),
  "Nsource_classes"     : N_sc,
  "Nsources"            : nsources,
  "Nsources_hot"        : Ns_hot,
  "Nsources_cold"       : Ns_cold,
  "concentration_bkgd"  : theta_sol_constrained[2].item(), 
  "seed_number"         : Nseed,
  "bound_height_low"    : bound_height[0],
  "bound_height_high"   : bound_height[1],
  "number_meas"         : M_c,
  "std_meas_conc"       : std_meas_conc,
  "std_meas_windspeed"  : std_meas_windspeed,
  "std_meas_winddir"    : std_meas_winddir,
  "load_from_dir"       : tensordir,
  "fn_suffix"           : fn_suffix,
}

# save log and multi-dim. arrays/tensors
log.to_netcdf(os.path.join(save_dir, "log_%s.nc"%fn_suffix))

# save the estimated concentration measurements
# 1. define the plotlog as the ensemble mean of each step of the EKS alg.
log_df = log.to_dataframe()
plotlog = pd.concat( [log_df[log_df["step"] == t].mean() for t in range(Tstop)], axis=1 ).T
key_last = plotlog["step"] == Tstop-1

# 2. Set synthetic measurements from measuring in a surface over the whole horisontal domain
theta_est_mean = torch.tensor(
  plotlog[key_last][[key for key in list(plotlog.keys()) if key[:5]=="mean_"]].values,
  dtype = torch.float,
).to(device)
# get and save the estimated concentration along flight path with posterior mean
Cest = G_c(theta = theta_est_mean, measpos = measpos)
torch.save(Cest.cpu(), os.path.join(save_dir, "concentration_est.pt"))

# get and save the estimated concentration along flight path with  prior mean
Cprior = G_c(theta = prior_mean_orig[None], measpos = measpos)
torch.save(Cest.cpu(), os.path.join(save_dir, "concentration_prior_est.pt"))
