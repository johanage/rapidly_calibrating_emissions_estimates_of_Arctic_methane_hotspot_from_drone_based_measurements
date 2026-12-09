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
mpl.use("qt5agg")
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.size"]   = 18

# set device
device = torch.device("cpu")
# if GPU available
gpu_avail = torch.cuda.is_available()
if gpu_avail:
  device = torch.device("cuda:0")
  torch.cuda.set_device(device)

# ----- EM alg. hyperparameters -----
# EM iterations
N_EM = config.N_EM 
# number of epochs of SGD
nepoch = config.nepoch
# number of SGD iterations in the maximise step
N_EMmax = config.N_EMmax
# M-step learning rate
lrate_Mstep = config.lrate_Mstep
# number of samples use for the Monte Carlo estimate of E_{theta ~ q*}[logp(y, theta | Psi)]
Nsamples = config.Nsamples

# ------- UKI hyperparameters ----------
uki_version  = config.uki_version
#NOTE the timesteps are linked to tempering the likelihood and the prior so these need to be set with caution
# -> they're probably linked to the std-ratio between the EM-initial measurement covariance matrices
delta_t      = config.delta_t
Tstop        = config.Tstop
mconstraints = config.mconstraints

# ------- STE hyperparameters ---------
prior_mean_rate = config.prior_mean_rate # 10^{-6} kg/s = mg / s
# the noise level in the modeled concentration and wind measurements
std_meas_conc      = config.std_meas_conc_real      # noise level in terms of mg/m^3
std_meas_windspeed = config.std_meas_windspeed_real # noise level in terms of m/s
std_meas_winddir   = config.std_meas_winddir_real   # noise level in terms of radians 

# manual seeds for sampling
generator_mb = torch.Generator(device="cpu")
generator_mb.initial_seed()
Nseed = generator_mb.seed()
generator_mb.manual_seed(Nseed)

# load measurement positions
ifile = int(sys.argv[1]) # cli argument
# mask all points with alt under this value
bound_height = config.bound_height
# set mask such that xrot > 0 in the measpos vector
dI1 = config.dI1 # standard index partition - start indexes from 0
dI2 = config.dI2 # standard index partition - end indexes at -1 (last)
I1, I2, = dI1[ifile], dI2[ifile]

# Get methane measuremnet example 
tensordir = "nonavg_xref517023_yref8685187"
fn_suffixes = [x[3:] for x in os.listdir(os.path.join(config.DATA_PATH, tensordir) ) if "ch4_" in x]
fn_suffixes = sorted(fn_suffixes)

# load tensors from path
path = os.path.join(config.DATA_PATH, tensordir)

len_file = []
measurement_real, measurement_real_ppm, northing, easting, tfs, h_ortho, u, v, w = (torch.tensor([], dtype=torch.float),)*9
# Flights for estimating NW source (downwind): 6, 11, 12
# Flights for estimating SE source (downwind): 5, 7, 8 (7 and 8 is along wind hor. lawnmower at too high alt.)  
fileindex = [ifile]
for ifile in fileindex: 
#for ifile in [0]: 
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
N_sc       = len(ind_s)# + 1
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

# apply position mask such that no values have corresponding nan values in position vector
measurement_real  = measurement_real[mask_nonan][I1:I2]
northing          = northing[mask_nonan][I1:I2]
easting           = easting[mask_nonan][I1:I2]
tfs_all           = tfs.clone()
tfs               = tfs[mask_nonan][I1:I2]
h_ortho_all       = h_ortho.clone()
h_ortho_nosel     = h_ortho[mask_nonan]
h_ortho           = h_ortho[mask_nonan][I1:I2]

assert measurement_real.shape == northing.shape
assert measurement_real.shape == easting.shape
assert measurement_real.shape == tfs.shape
M = len(measurement_real.flatten())
print("Ended up with ", M, " measurements after filtering out measurements outside the height bounds and what we consider redundant measurements")

# measurement positions
measpos = torch.nan * torch.ones((3,) + measurement_real.shape)
measpos[0] = easting
measpos[1] = northing
measpos[2] = h_ortho

# compute the mean wind speed and direction
mask_wind       = ~(u.isnan() + v.isnan())
windspeed       = (u[mask_wind]**2 + v[mask_wind]**2)**.5
windspeed_mean  = windspeed.mean()
windspeed_std   = windspeed.std()
windspeed_median= windspeed.mean()
wind_dir        = torch.arctan2(u[mask_wind], v[mask_wind])
wind_dir        = (wind_dir + 2*np.pi)%(2*np.pi) 
wind_dir_mean   = wind_dir.mean()
wind_dir_std    = wind_dir.std() 
wind_dir_median = wind_dir.median()
winddir_lower = wind_dir_median - 0.5
winddir_upper = wind_dir_median + 0.5

# Move all relevant tensors to GPU
sourcemask     = sourcemask.type(torch.bool).to(device)
surface        = surface.type(torch.float).to(device)
sourcepos      = sourcepos.type(torch.float).to(device)
measpos        = measpos.to(device)

# --------------------------------------------------------------
# ------------------- Constraints-------------------------------
# --------------------------------------------------------------

# ---- Apply box constraints to get parameter-values in transformed space ----
# box-constraints with scale to determine shape of resulting distribution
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

################################################################################################
########################## Forward Operators START #############################################
################################################################################################

# Filter out far from median wind direction measurements (typically when the drone turns the measurements can't be trusted due to tile + induced velocity + turbulence etc.)
mask_winddir_meas = (~wind_dir.isnan() ) & (wind_dir > winddir_lower) & (wind_dir < winddir_upper) 
if winddir_upper > 2*np.pi:
  winddir_upper_over2pi = winddir_upper - 2*pi
  mask_winddir_meas = mask_winddir_meas & (wind_dir < winddir_upper_over2pi) 

noisy_measured_winddir = wind_dir[mask_winddir_meas].to(device)
M_winddir              = len(noisy_measured_winddir.flatten())
# Forward model for the wind direction
G_phi = partial(
  G_phi,
  Mphi         = M_winddir,
  fconstraints = fconstraints,
)

# Forward model for the vertical wind profile
G_Uz = partial(
  G_Uz,
  z            = measpos[2],
  fconstraints = fconstraints,
)
# compute the wind speed 
noisy_measured_windspeed        = windspeed.to(device)
noisy_measured_windspeed_nomask = (u**2 + v**2)**.5
M_windspeed                     = len(noisy_measured_windspeed)
zmeas_wind_all                  = h_ortho_all[mask_wind].type(torch.float).to(device)

# Forward model for concentration (use the A operator notation from compressed sensing)
G_c = partial(
  G_c,
  measpos      = measpos,
  sourcepos    = sourcepos,
  device       = device,
  fconstraints = fconstraints,
  ind_s        = ind_s,
)
# setting the noisy measurement as the EMA avg. of the real measurment
noisy_measurement = measurement_real.to(device)
# get nr meas. and batch size
M = len(noisy_measurement.flatten())

# Make the joint forward operator
def forward_operator_joint(theta):
  Gout_winddir       = G_phi(theta)
  Gout_windspeed     = partial(G_Uz, z = zmeas_wind_all)(theta)
  Gout_concentration = partial(G_c, measpos = measpos)(theta)
  return torch.concat([Gout_winddir, Gout_windspeed, Gout_concentration], dim=1)

# equivalent with doing getting the output of the forward model and adding the concatenated noise
noisy_joint_measurements = torch.concatenate([noisy_measured_winddir, noisy_measured_windspeed, noisy_measurement,])

################################################################################################
########################## Forward Operators END ###############################################
################################################################################################

# ------------- Covaraiance prior for the measurement START ----------------------------------
# -> define joint covariance matrix as block diag of all (equiv with initial assumption of no correlation between the measurements)
cov_meas_prior_conc      = std_meas_conc**2 * torch.eye(M,M).to(device)
cov_meas_prior_windspeed = std_meas_windspeed**2 * torch.eye(M_windspeed,M_windspeed).to(device)
cov_meas_prior_winddir   = std_meas_winddir**2 * torch.eye(M_winddir,M_winddir).to(device)
cov_meas_prior_joint     = torch.block_diag(cov_meas_prior_winddir, cov_meas_prior_windspeed, cov_meas_prior_conc)
# ------------- Covaraiance prior for the measurement END ----------------------------------

# ----------------- Prior for parameters --------------------------
prior_mean_constrained = config.prior_mean_constrained_real.to(device)
prior_mean = prior_mean_constrained.clone()
prior_mean = finv_constraints(prior_mean).flatten()

# define the prior covariance matrix
# NOTE : the mean was directly translatable to the physical values but the stds are not
# -> notice there is no inverse constraint function applied here
# -> reasonable stds can only be visually inspected (prior predictive check in terms of prior distr stucture)
prior_std  = torch.ones(prior_mean_constrained.shape, dtype=torch.float).to(device)
prior_cov = prior_std.pow(2.).flatten().diag()
# ----------------- Prior for parameters --------------------------

# Setup varnames and rng dict
param_keys = config.param_keys

# Suffix for savefiles 
fn_suffix = "hyperEM_p_n_seed{seed}_{uki_version}_N{N}_M{M}_dt{dt}_Tstop{Tstop}_{add}".format(
  seed        = Nseed,
  uki_version = uki_version,
  N           = sourcemask.size()[0],
  M           = M,
  dt          = delta_t,
  Tstop       = Tstop,
  add         = "_multisource", 
)

# log setup
log = pd.DataFrame()

# load log to build on estimated parameters from prev flights
log_subdir =  "real"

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
# store the original meas prior covariance matrices to be used to update meas. covariances using hyperparameters
cov_meas_prior_joint_orig = cov_meas_prior_joint.clone()

# save all other tensors relevant for plotting
torch.save(prior_mean_constrained.cpu(),          os.path.join(save_dir, "prior_mean_constr.pt"))
torch.save(prior_mean_orig.cpu(),                 os.path.join(save_dir, "prior_mean_orig.pt"))
torch.save(prior_cov_orig.cpu(),                  os.path.join(save_dir, "prior_cov_orig.pt"))
torch.save(cov_meas_prior_joint_orig.cpu(),       os.path.join(save_dir, "cov_meas_orig.pt"))
torch.save(sourcemask.cpu(),                      os.path.join(save_dir, "sourcemask.pt"))
torch.save(constraints_lower.cpu(),               os.path.join(save_dir, "constraints_lower.pt"))
torch.save(constraints_upper.cpu(),               os.path.join(save_dir, "constraints_upper.pt"))
torch.save(measpos.cpu(),                         os.path.join(save_dir, "meas_pos.pt"))
torch.save(measurement_real.cpu(),                os.path.join(save_dir, "meas_real.pt"))
torch.save(noisy_measurement.cpu(),               os.path.join(save_dir, "meas_EMA.pt"))
torch.save(zmeas_wind_all.cpu(),                  os.path.join(save_dir, "zmeas_wind_all.pt"))
torch.save(mask_wind.cpu(),                       os.path.join(save_dir, "mask_wind.pt"))
torch.save(noisy_measured_windspeed_nomask.cpu(), os.path.join(save_dir, "noisy_measured_windspeed_nomask.pt"))
torch.save(noisy_measured_winddir.cpu(),          os.path.join(save_dir, "noisy_measured_winddir.pt"))
torch.save(h_ortho_nosel.cpu(),                   os.path.join(save_dir, "h_ortho_nosel.pt"))

# progressbar setup
progress_bar = tqdm(
  desc  = "Train UKI",
  total = N_EM,
)

# establish log for M-step
log_mstep = pd.DataFrame()

#########################################################################################################
################### START EM-alg     ####################################################################
#########################################################################################################
"""
# box-constraints with scale to determine shape of resulting distribution
constraints_lower_psi = torch.cat([
  torch.tensor([constraints_lower.flatten()[-2], 1e-2, constraints_lower.flatten()[2], 1e-2]), # mu_phi, k_Sigma, mu_c0, k_C0 
]).to(device)

constraints_upper_psi = torch.cat([
  torch.tensor([constraints_upper.flatten()[-2], 1e1, constraints_upper.flatten()[2], 1e1]), # mu_phi, k_Sigma, mu_c0, k_C0
]).to(device)
"""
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
# NOTE constrained hyperparameters still "work" in the unconstrained parameter space
Psi_constrained = config.Psi_constrained_real.to(device)
Psi = finv_constraints_psi(Psi_constrained)
# NOTE only when k_C is not constrained
#Psi[-1] = 1

# Define the hyperprior
prior_mean_psi = Psi.clone()[None].to(device)
prior_cov_psi  = torch.eye(*(len(Psi.flatten()),)*2).to(device)
P_psi = inverse_via_cholesky(prior_cov_psi)

# save tensors
torch.save(prior_mean_psi.cpu(), os.path.join(save_dir, "prior_mean_psi.pt"))
torch.save(prior_cov_psi.cpu(),  os.path.join(save_dir, "prior_cov_psi.pt"))
torch.save(P_psi.cpu(),          os.path.join(save_dir, "prior_precision_psi.pt"))

# activate gradient and move to device
Psi.requires_grad = True
Psi = Psi.to(device)

# want the .grad field to be populated for a non-leaf Tensor, use .retain_grad() on the non-leaf Tensor
# NOTE Psi is a non-leaf Tensor
Psi.retain_grad()
optimiser_Mstep       = torch.optim.Adam([Psi], lr=lrate_Mstep, betas=(0.9,0.999), eps=1e-6)

#########################################################################################################
################### EM-alg. loop ########################################################################
#########################################################################################################
# -------------------- Check the prior before inference -------------------------------------------------
# prior distribution before constraints
plot_priors = False 
if plot_priors:
  sns_param_keys = ["$%s$"%x for x in ("R_1", "R_2", "c_0", "a", "b", "p", "n", "\\phi", "K")]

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

  # Compute precision matrices from the measurement noise covariance matrices
  Pmatrix = inverse_via_cholesky(cov_meas_prior_joint)
  dy      = noisy_joint_measurements - forward_operator_joint(m[None])
  dy      = dy.squeeze()
  yloss   = .5 * dy @ Pmatrix @ dy
  # include the log-posterior in Eq. 9 Huang et al. 2022
  # NOTE just in the case of the prior the optimerr = ||y_c - G_c(theta)||_{Sigma_eta} + ||y_U - G_U(theta)||_{Sigma_epsilon}
  # -> || m_i - mu_0 ||_{C_0} = 0, m_i = mu_0
  optim_err = yloss
  
  # add the prior for each epoch to the log
  dlog = {}
  # append diagnostics to log
  dlog.update({
    "yloss"       : yloss.item(),
    "loss_reg"    : 0,
    "optimerr"    : optim_err.item(),
    "DKL_P0_Pt"   : 0,
    "DKL_Pt-1_Pt" : 0,
    "frobC"       : C.norm(p="fro").item(),
  })
  # add means and diag (var and std) from covar. matrix
  dmeans = {"mean_%s"%name : mean.item() for name, mean  in zip(param_keys, m)}
  dlog.update(dmeans)
  dstds  = {"Cdiag_%s"%name : var.item() for name, var  in zip(param_keys, C.diag() )}
  dlog.update(dstds)
  dstds  = {"std_%s"%name : torch.sqrt(var).item() for name, var  in zip(param_keys, C.diag() )}
  dlog.update(dstds)

  # add prior (diagnostic)information to the log
  app_log = pd.DataFrame(dlog, index = [0])
  log = pd.concat([log, app_log], ignore_index=True, sort=False)

  #########################################################################################################
  ################### Expectation step ####################################################################
  #########################################################################################################
  # ---- Define the Q-function befor the EM-alg ----
  # Precision matrix from the prior covariance
  P_priorcov = inverse_via_cholesky(prior_cov)
  
  # make a function that only takes in the new Psi and Psi' through the samples of theta from post_UKI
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
    # --------------- Compute the 2nd order statistic update for the vertical wind profile ---------------------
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

  # Enforce pos. def. for sampling of MV-Gaussian using product of Chol decomp is used rather than C
  L = torch.linalg.cholesky(C)
  Cposdef = L@L.T
  if not torch.allclose(C/C.norm(p=2), Cposdef/C.norm(p=2), atol=1e-2):
    print(torch.allclose(C/C.norm(p=2), Cposdef/C.norm(p=2), atol=1e-2))
    breakpoint()
  
  assert torch.allclose(C/C.norm(p=2), Cposdef/C.norm(p=2), atol=1e-2) 
  postUKI = MultivariateNormal(loc = m, covariance_matrix = Cposdef)
  # NOTE This is an MC estimate of the Gaussian posterior from UKI
  # -> thete in R^8, so the dimensionality is already high enough for MC estimates to be very inaccurate
  # -> bear in mind that if too few samples are drawn here the approximated particle distr might be very inconsistent
  #    given that the random seed is not fixed for this sampling procedure

  # plot of Q with different number of samples to decide a sufficient number of samples
  # in term of the MC error
  plot_Q_sample_scale = False 
  if plot_Q_sample_scale:
    pd_Q_nsamples = pd.DataFrame() 
    for n in np.logspace(2,5,10):
      Nsamples = int(n)
      try:
        for itheta in range(100):
          theta_sampled = postUKI.expand(batch_shape=(Nsamples,) ).sample().to(device)
          Qtest         = Q_Psi_Psiprime(theta_sampled = theta_sampled, Psi=Psi).cpu()
          df_sample     = pd.DataFrame({"Number of samples" : Nsamples, "$-Q(\\Psi=\\Psi', \\Psi')$" : Qtest.detach().cpu().item()}, index=[0])
          pd_Q_nsamples = pd.concat([pd_Q_nsamples, df_sample], ignore_index=True)
          if not itheta%100:
            print("itheta ", itheta, "Nsamples ", Nsamples)
      except torch.OutOfMemoryError:
        print("Out of memory for this sample size!")

    # plot violin + sina
    fig, ax = plt.subplots(1,1, figsize=(10,7))
    sns.violinplot(x="Number of samples", y="$-Q(\\Psi=\\Psi', \\Psi')$", data=pd_Q_nsamples, inner="point", ax=ax)
    ax.set_xticks(ax.get_xticks(), labels=["1e"+"%.1f"%np.log10(x) for x in pd_Q_nsamples["Number of samples"].unique()])
    fig.tight_layout()
    plt.show()
    fig.savefig(os.path.join(config.PLOT_PATH, "EM_real", "EM_Mstep_nsamples_minusQ_scaling_alt_iEM%i.pdf"%iEM))
  
  #########################################################################################################
  ################### Maximise step #######################################################################
  #########################################################################################################
  if iEM < N_EM - 1:
    # progressbar setup
    progress_bar_epoch = tqdm(
      desc  = "epoch",
      total = nepoch,
    )  
    # sample outside of SGD to reuse samples
    # -> break samples up in N_EMmax equal mini-batches to gain stochastic gradients
    theta_sampled = postUKI.expand(batch_shape=(Nsamples,) ).sample().to(device)
    yhat_sampled  = forward_operator_joint(theta_sampled)
    for i_epoch in range(nepoch):
      indices_mb = torch.randperm(Nsamples).reshape(N_EMmax, Nsamples // N_EMmax)      
      for i_EMmax in range(N_EMmax):
        Q_Psi = partial(
          Q_Psi_Psiprime, 
          theta_sampled = theta_sampled[indices_mb[i_EMmax]], 
          yhat          = yhat_sampled[indices_mb[i_EMmax]])
        # --- Optimiser routine for one gradient descent step -----------
        # -> prior_mean_psi.shape = (1, dim_psi)
        optimiser_Mstep.zero_grad()
        minus_Qvalue_minus_log_p_Psi = (1/N_EMmax) * (Q_Psi(Psi=Psi) \
          + 0.5 * torch.einsum("ij, jk, ik -> i", Psi - prior_mean_psi, P_psi, Psi - prior_mean_psi).flatten() ) 
        minus_Qvalue_minus_log_p_Psi.backward()
        optimiser_Mstep.step()  
        # ---- Update log of M-step ------
        dlog = {
          "Epoch"                       : i_epoch,
          "EM iteration"                : iEM, 
          "M-step iteration"            : i_EMmax, 
          "minus type-II MAP objective" : minus_Qvalue_minus_log_p_Psi.item(),
        }
        dlog.update({
          "Psi_%i"%iPsi      : Psi[iPsi].item() for iPsi in range(len(Psi))
        })    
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
          "Epoch"       : i_epoch,
          }
      )

      # update progress bar for M-step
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
################### END EM-alg.   #######################################################################
#########################################################################################################
# save the M-step log
log_mstep.to_pickle(os.path.join(save_dir, "log_mstep_%s.pkl"%fn_suffix))

# Save the posterior covariance matrices
torch.save(m.cpu(), os.path.join(save_dir, "posterior_covariance.pt"))
torch.save(C.cpu(), os.path.join(save_dir, "posterior_covariance.pt"))

#########################################################################################################
################### Evaluation of results ###############################################################
#########################################################################################################
prior_mean = prior_mean.detach()
prior_cov = prior_cov.detach()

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
  "seed_number"         : Nseed,
  "bound_height_low"    : bound_height[0],
  "bound_height_high"   : bound_height[1],
  "number_meas"         : M,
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
theta_est_mean_constr = fconstraints(theta_est_mean).flatten().cpu()
# print estimated thetas
print("Ens. mean theta")
for k,t in zip(param_keys, theta_est_mean_constr.flatten() ): print(k, t.item())

# get and save the estimated concentration along flight path with posterior mean
Cest = G_c(theta = theta_est_mean, measpos = measpos)
torch.save(Cest.cpu(), os.path.join(save_dir, "concentration_est.pt"))

# get and save the estimated concentration along flight path with  prior mean
Cprior = G_c(theta = prior_mean_orig[None], measpos = measpos)
torch.save(Cprior.cpu(), os.path.join(save_dir, "concentration_prior_est.pt"))
