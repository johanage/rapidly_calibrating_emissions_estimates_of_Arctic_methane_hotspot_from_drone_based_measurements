# general imports
import os, sys
import matplotlib as mpl
import pandas as pd
import xarray as xr
import torch, numpy as np
from scipy.special import expit
from torch.distributions import MultivariateNormal, LowRankMultivariateNormal

# utilitary imports
from functools import partial
from math import prod
from tqdm import tqdm

# alg and computational tools import
from constraints import box_constraints, inv_box_constraints
from comptools import (
  var_gaussian_mixture,
  inverse_via_cholesky,
  Gaussian_Q_joint,
)
from forward import (
  conversion_concentration_density, 
  ADEstation_zdep_transfields_forward_model,
  G_phi,
  G_Uz,
  G_c,
)

# plotting libs
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm
from matplotlib import colors
from matplotlib import colormaps
from plot_tools import predictors_source_locations
from copy import copy
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
import seaborn as sns

# ----- load configuration -----
import config  # isort:skip
device = torch.device("cpu")

# ----- global configuration -----
mpl.use("Qt5Agg")
plt.style.use(["science", "grid"])
# set font
plt.rcParams['font.family']        = "sans-serif"
plt.rcParams['font.size']          = 18
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['text.usetex']        = False
plt.rcParams['mathtext.fontset']   = "cm"

# set width of plots wrt. width of latex file
textwidth_pt = 503.61377
textwidth = textwidth_pt / 72.27
aspect_ratio = 6/8
scale = 1.0
width = textwidth * scale
height = width * aspect_ratio

# load background maps
thermal = xr.open_dataset(os.path.join(config.MAP_PATH, "thermal.zarr"))
ndvi    = xr.open_dataset(os.path.join(config.MAP_PATH, "NDVI-lagoon.zarr"))
rgb     = xr.open_dataset(os.path.join(config.MAP_PATH, "RGB_lagoon_uint8.zarr"))
dem     = xr.open_dataset(os.path.join(config.MAP_PATH, "DSM-lagoon.zarr"))

# define map origin
xref = 517023.33490992
yref = 8685187.60295743
# set origin thermal
thermal["X"] = thermal["X"] - xref
thermal["Y"] = thermal["Y"] - yref
# set origin ndvi
ndvi["X"] = ndvi["X"] - xref
ndvi["Y"] = ndvi["Y"] - yref
# set origin rgb 
rgb["X"] = rgb["X"] - xref
rgb["Y"] = rgb["Y"] - yref
# set origin dem
dem["X"] = dem["X"] - xref
dem["Y"] = dem["Y"] - yref


# define domain bounds for shifted coordinate system
xlim = [-110, 350]
ylim = [-110, 250]

# reload altumpt only from domain
thermal = thermal.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))
ndvi    = ndvi.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))
rgb     = rgb.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))
dem     = dem.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))

# background from predictors
nskip = 10
s_source = 10

# load log
#lseeds_string = config.lseeds_string_synth_GEM_constrained_kC0_earlystopping 
#lseeds_string = config.lseeds_string_synth_GEM_constrained_kC0 
lseeds_string = config.lseeds_string_synth_GEM_constrained_kC0_T40_Nem10
lseeds = [int(s.split("seed_")[-1]) for s in lseeds_string.split("\n")[1:-1]]
ntot_flights = len(lseeds)
load_data_dict = {
  "Flight"     : [i for i in range(ntot_flights)],
  "Nseed"      : lseeds,
  "M"          : config.M_all,
  "Tstop"      : [config.Tstop,]      * ntot_flights, # UKI run beyond convergence
  "dt"         : [config.delta_t,]    * ntot_flights,
  "I1"         : [config.I1,]         * ntot_flights,
  "I2"         : [config.I2,]         * ntot_flights,
  "uki_method" : [config.uki_version] * ntot_flights,
}
load_data_dict = pd.DataFrame(load_data_dict)
Nflight        = int(sys.argv[1]) # choose which flight to produce plots from
flight_config  = load_data_dict[load_data_dict["Flight"]==Nflight]
dt             = flight_config["dt"].item()
Tstop          = flight_config["Tstop"].item()
Nseed          = flight_config["Nseed"].item()
M              = flight_config["M"].item()
I1             = flight_config["I1"].item()
I2             = flight_config["I2"].item()
uki_method     = flight_config["uki_method"].item()

# set plot path
subdir = "synth"
plot_path = os.path.join(config.PLOT_PATH, "uki", subdir, "f%i__seed%i"%(Nflight, Nseed))
if not os.path.exists(plot_path):
  os.makedirs(plot_path)

# data log config
logdir_suffix = ""
logfile_suffix = "multisource"

# load log file
load_dir  = os.path.join(config.RESULTS_PATH,"uki", subdir, "f_%i__seed_%i%s"%(Nflight,Nseed, logdir_suffix))
fn_suffix = "hyperEM_p_n_seed%i_%s_N256_M%i_dt%s_Tstop%i_%s"%(Nseed, uki_method, M, dt, Tstop, logfile_suffix)
log       = xr.open_dataset(os.path.join(load_dir, "log_%s.nc"%fn_suffix))
log_mstep = pd.read_pickle(os.path.join(load_dir, "log_mstep_%s.pkl"%fn_suffix))

# Get metadata before converting to dataframe (cannot store metadata), and instantiate variables
Tstop        = log.attrs["stopping_time"]
N_sc         = log.attrs["Nsource_classes"]
nsources     = log.attrs["Nsources"]
Ns_hot       = log.attrs["Nsources_hot"]
Ns_cold      = log.attrs["Nsources_cold"]
inds_sources = torch.arange(nsources)
ind_s        = [inds_sources[:Ns_cold], inds_sources[Ns_cold:] ]
assert len(ind_s[1]) == Ns_hot
mconstraints = log.attrs["method_constraints"]
param_keys   = log.attrs["param_keys"]

# set log to data frame, NOTE log will loose the attrs
log         = log.to_dataframe()
Tstop       = int(log.step.unique()[-1])
log["step"] = log["step"].astype(int)
N_EM        = log_mstep["EM iteration"].max().item() + 2
log["i_EM"] = np.arange(N_EM).repeat(Tstop+2)

# 1. prior
key_first = (log.index == log.index[0])
# 2. posterior after UKI without EM
index_uki  = log[log["i_EM"] == 0].index.values[-1]
key_uki    = (log.index == index_uki)
# 3. full type-II MAP estimate posterior
index_last = log[log["optimerr"] == log["optimerr"].min()].index.values[-1]
key_last = (log.index == index_last)
i_EM_optim = log_mstep["EM iteration"].max().item()
# type-II MAP hyperparameters
Psi_typeIIMAP = log_mstep.iloc[-1][[k for k in log_mstep.keys() if k[:4] == "Psi_"]].to_numpy()
Psi_typeIIMAP = torch.from_numpy(Psi_typeIIMAP).squeeze()

# ------- Construct the hyperparameter constraints -----------------
# -> upper and lower hyperparam constraints
constraints_lower_psi = torch.load(os.path.join(load_dir, "constraints_lower_psi.pt"), weights_only=True)
constraints_upper_psi = torch.load(os.path.join(load_dir, "constraints_upper_psi.pt"), weights_only=True)

# hyperparam constraint function
fconstraints_psi = partial(
  box_constraints,
  method = mconstraints,
  tmin   = constraints_lower_psi,
  tmax   = constraints_upper_psi,
  scale  = scale,
)

# get constrained type-II MAP hyperparameter
Psi_typeIIMAP_constrained = fconstraints_psi(Psi_typeIIMAP).squeeze()
print("type-II MAP Psi_constrained: ", Psi_typeIIMAP_constrained)

# inverse hyperparam constraint function
finv_constraints_psi = partial(
  inv_box_constraints,
  method = mconstraints,
  tmin   = constraints_lower_psi,
  tmax   = constraints_upper_psi,
  scale  = scale,
)

# load multidim data (arrays and tensors)
prior_mean             = torch.load(os.path.join(load_dir, "prior_mean_orig.pt"),   weights_only=True)
prior_covariance       = torch.load(os.path.join(load_dir, "prior_cov_orig.pt"),    weights_only=True)
prior_mean_constrained = torch.load(os.path.join(load_dir, "prior_mean_constr.pt"), weights_only=True)
sourcemask             = torch.load(os.path.join(load_dir, "sourcemask.pt"),        weights_only=True)
constraints_lower      = torch.load(os.path.join(load_dir, "constraints_lower.pt"), weights_only=True)
constraints_upper      = torch.load(os.path.join(load_dir, "constraints_upper.pt"), weights_only=True)
measpos                = torch.load(os.path.join(load_dir, "meas_pos.pt"),          weights_only=True)

# concentration
meas_noise_conc           = torch.load(os.path.join(load_dir, "noise_meas_synth.pt"),     weights_only=True)
meas_conc_synth_noiseless = torch.load(os.path.join(load_dir, "meas_synth_noiseless.pt"), weights_only=True)
measured_conc_noisy     = torch.load(os.path.join(load_dir, "noisy_measurement_synth.pt"), weights_only=True)
M_conc = len(measured_conc_noisy.flatten())

# wind speed
zmeas_wind_all           = torch.load(os.path.join(load_dir, "zmeas_wind_all.pt"),    weights_only=True)
measured_windspeed       = torch.load(os.path.join(load_dir, "measured_windspeed.pt"),weights_only=True)
meas_noise_windspeed     = torch.load(os.path.join(load_dir, "noise_meas_windspeed.pt"),weights_only=True)
measured_windspeed_noisy = torch.load(os.path.join(load_dir, "noisy_measured_windspeed_synth.pt"),weights_only=True)
h_ortho_nosel            = torch.load(os.path.join(load_dir, "h_ortho_nosel.pt"),     weights_only=True)
M_windspeed              = len(measured_windspeed_noisy.flatten())

# winddir
measured_winddir       = torch.load(os.path.join(load_dir, "measured_winddir.pt"),weights_only=True)
meas_noise_winddir     = torch.load(os.path.join(load_dir, "noise_meas_winddir.pt"),weights_only=True)
measured_winddir_noisy = torch.load(os.path.join(load_dir, "noisy_measured_winddir_synth.pt"),weights_only=True)
M_winddir              = len(measured_winddir_noisy.flatten())

# assumed observation error covariance matrix
Sigma_err_obs         = torch.load(os.path.join(load_dir, "cov_meas_orig.pt"), weights_only=True)
Mtot                  = Sigma_err_obs.shape[0]
Sigma_err_obs_winddir = Sigma_err_obs.diag()[:M_winddir].diag()
Sigma_err_obs_wind    = Sigma_err_obs.diag()[M_winddir:(Mtot-M_conc)].diag()
Sigma_err_obs_conc    = Sigma_err_obs.diag()[-M_conc:].diag()

# surface data and source positions
surface   = torch.load(os.path.join(config.DATA_PATH, "surface_N256_xref_517023_yref_8685187.pt"), weights_only=True)
sourcepos = surface[:,sourcemask.ravel()]

# special for synthetic experiment
theta_sol            = torch.load(os.path.join(load_dir,"theta_sol.pt"),             weights_only=True)
Sigma_sol_conc       = torch.load(os.path.join(load_dir, "Sigma_sol_conc.pt"),          weights_only=True)
Sigma_sol_wind       = torch.load(os.path.join(load_dir, "Sigma_sol_wind.pt"),          weights_only=True)
Sigma_sol_winddir    = torch.load(os.path.join(load_dir, "Sigma_sol_winddir.pt"),       weights_only=True)

assert Sigma_sol_conc.shape == Sigma_err_obs_conc.shape
assert Sigma_sol_wind.shape == Sigma_err_obs_wind.shape
assert Sigma_sol_winddir.shape == Sigma_err_obs_winddir.shape

# ------- Construct the constraints -----------------
fconstraints = partial(
  box_constraints,
  method = mconstraints,
  tmin   = constraints_lower,
  tmax   = constraints_upper,
  scale  = scale,
)
theta_sol_constrained = fconstraints(theta_sol).squeeze()

finv_constraints = partial(
  inv_box_constraints,
  method = mconstraints,
  tmin   = constraints_lower,
  tmax   = constraints_upper,
  scale  = scale,
)

####################################################################
# ---------------- Load logs and setup priors and posteriors ----- #
####################################################################
# get original prior mean
prior_mean = torch.load(os.path.join(load_dir, "prior_mean_orig.pt"), weights_only=True)
prior_cov  = torch.load(os.path.join(load_dir, "prior_cov_orig.pt"), weights_only=True)
# get the constrained parameters for the prior
theta_prior_median = fconstraints(prior_mean.flatten()[None]).flatten()

# use the mean of the last posterior as estimate for all parameters
theta_est_mean = torch.load(os.path.join(load_dir, "posterior_mean_%i.pt"%(i_EM_optim + 1)), weights_only=True)
theta_est_mean_constrained = theta_est_mean.clone()
theta_est_mean_constrained = fconstraints(theta_est_mean[None])
theta_est_mean_constrained = theta_est_mean_constrained.cpu().flatten()

# get posterior std
theta_est_cov = torch.load(os.path.join(load_dir, "posterior_covariance_%i.pt"%(i_EM_optim + 1)), weights_only=True)

# compute posterior q0.25 and q0.75
pdf_post = MultivariateNormal(
  loc = theta_est_mean,
  covariance_matrix = theta_est_cov,
)
samples_post        = pdf_post.sample([1000])
samples_post_constr = fconstraints(samples_post)
post_q0_25  = samples_post_constr.quantile(0.25, dim=0)
post_q0_75 = samples_post_constr.quantile(0.75, dim=0)

####################################################################
# ---------------- Forward models -------------------------------- #
####################################################################
# Forward model for the wind direction 
G_phi = partial(
  G_phi,
  Mphi         = M_winddir,
  fconstraints = fconstraints,
)
# Forward model for the vertical wind profile
G_Uz = partial(
  G_Uz,
  z            = zmeas_wind_all,
  fconstraints = fconstraints,
)
# Forward model for concentration (use the A operator notation from compressed sensing)
G_c = partial(
  G_c,
  measpos      = measpos,
  sourcepos    = sourcepos,
  device       = torch.device("cpu"),
  fconstraints = fconstraints,
  ind_s        = ind_s,
)
# Get prior mean prediction
Cprior = G_c(prior_mean[None])
# Get posterior mean +- sigma
Cest   = G_c(theta_est_mean[None])

# joint forward operator
def forward_operator_joint(theta):
  Gout_winddir       = G_phi(theta)
  Gout_windspeed     = partial(G_Uz, z = zmeas_wind_all)(theta)
  Gout_concentration = partial(G_c, measpos = measpos)(theta)
  return torch.concat([Gout_winddir, Gout_windspeed, Gout_concentration], dim=1)

####################################################################
# ---------------- Plots ----------------------------------------- #
####################################################################

# print estimated thetas
print("Ens. mean theta")
for k,t in zip(param_keys, theta_est_mean_constrained.flatten() ): print(k, t.item())

# make residual dataseries
residual_theta = theta_est_mean_constrained -theta_sol_constrained
print("\nDifferences in ensemble means and solutions\n\n", residual_theta)

# Set synthetic measurements from measuring in a surface over the whole horisontal domain
# comptue relative residual beetween approximate meas. and real meas.
resC = Cest.cpu().flatten() - meas_conc_synth_noiseless.cpu()
rel_resC = resC / meas_conc_synth_noiseless.cpu().norm(p=2)
rel_errC = rel_resC.norm(p=2)

# rgb background
xsel = rgb.X.values[::2*nskip]
ysel = rgb.Y.values[::2*nskip]
rgb_f32 = rgb["RGB_lagoon_uint8"].astype(np.float32)
xsel_mids = (xsel[1:] + xsel[:-1])/2
ysel_mids = (ysel[1:] + ysel[:-1])/2
rgb_msel = rgb_f32.interp(X = xsel_mids, Y = ysel_mids, method="linear").values.astype(np.uint8)

# plot the sources and concentration, and their residuals (in synthetic exp)
def plot_measurement_residual_map():
  fig, axs  = plt.subplots(1,2, figsize=(20,10))
  for ax in axs:
    ax.pcolormesh(
      xsel,
      ysel,
      np.swapaxes(rgb_msel.T,0,1),
      linewidth=0,
      rasterized=True,
    )

  # scatter plots of source rates and concentration measurements
  for i, (x, marker, color) in enumerate( zip(ind_s, ["^", "o"], ["#ff5433", "#ffba33"]) ):
    imR = axs[0].scatter(
      sourcepos[0].cpu()[x],
      sourcepos[1].cpu()[x],
      s      = s_source,
      marker = marker,
      color  = color,
      label  = "$R_%i \\, [\\mathrm{mg}/\\mathrm{s}]$"%i,
    )
    im_deltaR = axs[1].scatter(
      sourcepos[0].cpu()[x],
      sourcepos[1].cpu()[x],
      s      = s_source,
      marker = marker,
      color  = color,
      label  = "$\\Delta R_%i = %.2f \\, [\\mathrm{mg}/\\mathrm{s}]$"%(i+1, residual_theta[:2][i]),
    )

  # plot the est. measurements with in the same map as the RBG image of the domain and source rate locations
  scatC = axs[0].scatter(
    measpos[0].cpu(),
    measpos[1].cpu(),
    s      = 10 * measured_conc_noisy.flatten(),
    c      = measured_conc_noisy.flatten(),
    cmap   = "hot",
    marker = "s",
  )
  plt.colorbar(scatC, ax = axs[0], label="$\\rho_\\mathrm{CH4} \\, [\\mathrm{mg} \\, \\mathrm{m}^{-3}]$", pad=0.05);

  # plot the residual between real (or true synth) measurment and est. measurement
  divnorm = colors.TwoSlopeNorm(vcenter=0.)
  scat_dC = axs[1].scatter(
    measpos[0].cpu(),
    measpos[1].cpu(),
    c      = resC.flatten(),
    s      = 14,
    cmap   = "coolwarm",
    norm   = divnorm,
    marker = "d",
  )
  plt.colorbar(scat_dC, ax = axs[1], label="$\\Delta \\rho_\\mathrm{CH4} \\, [\\mathrm{mg} \\, \\mathrm{m}^{-3}]$", pad=0.05);

  # plot wind direction +- std
  len_arrow = 20
  for ax in axs:
    [ax.arrow(
      60, 120,
      len_arrow*np.sin(x.item()),
      len_arrow*np.cos(x.item()),
      width = 3,
      label=y,
      color=z,
      alpha=.75,
    ) for x,y,z in zip([
      theta_est_mean_constrained[-2],
      post_q0_25[-2],
      post_q0_75[-2]
    ],[
      "$\\phi_\\mathrm{median}$",
      "$\\phi_{q_{0.25}}$",
      "$\\phi_{q_{0.75}}$",
    ], ["black", "orange", "red"])]


  # configure the plot
  [ax.set_xlim(-75, 200) for ax in axs]
  [ax.set_ylim(0, 250) for ax in axs]
  [ax.set_xlabel("East $\\, [m]$") for ax in axs]
  [ax.set_ylabel("North $\\, [m]$") for ax in axs]
  title_left = "Measurements"
  title_right = "Residuals"
  [a.set_title(t, pad=10) for a, t in zip(axs.flatten(), (title_left,title_right) )]

  # set legends
  # generate and locate legends under x-axis
  h, l = axs[0].get_legend_handles_labels()
  legend_elements = h + [
    Line2D([0], [0], marker='s', color='w', label="$\\rho_\\mathrm{CH4}$", markerfacecolor='grey', markersize=15),
    Line2D([0], [0], marker='d', color='w', label="$\\Delta\\rho_\\mathrm{CH4}$", markerfacecolor='grey', markersize=15),
  ]
  axs[0].legend(handles=legend_elements, ncol=len(legend_elements), loc='lower left', bbox_to_anchor=(-0.075, -.2, 1., .102))

  fig.savefig( os.path.join(plot_path, fn_suffix + "_fluximg.pdf") )

###########################################################################
# ------------- Alternative plot estimate and optimisation path ----------------------#
###########################################################################
def plot_optimisation_path_uq_with_quantiles(nsamples : int = 1000):
  # define palette if necessary
  palette = ["#cc5050","#ceb5a7","#2596be", "#a17c6b","#5b7b7a","#3c887e","#4e938a","#5e9d95","#6da69f"]
  # labels and figure settings
  labels_param = ("R_P", "R_L", "c_0", "a", "b", "p", "n", "\\phi", "K")# "d\\sigma_y^2/dx")
  mpl.rcParams['font.size'] = 18

  # initiate dataframe to store quantiles
  df_quantiles = pd.DataFrame()
  # prepare the samples for each UKI step
  for i in log.index.values:
    mask = log.index == i
    log_i = log[mask]
    mean_theta = torch.tensor(log_i[[key for key in log.keys() if key[:5]=="mean_"]].to_numpy(), dtype=torch.float)
    std_theta  = torch.tensor(log_i[[key for key in log.keys() if key[:4]=="std_"]].to_numpy(),  dtype=torch.float)
    cov_theta  = std_theta.pow(2).flatten().diag()
    pdf_theta  = MultivariateNormal(
      loc               = mean_theta.flatten(),
      covariance_matrix = cov_theta,
    )
    samples_theta        = pdf_theta.sample([nsamples,])
    samples_theta_constr = fconstraints(samples_theta)
    # compute the quantiles from the constrained samples of theta
    dict_quantiles = {}
    for j, suff in enumerate(labels_param):
      dict_quantiles.update({
        "$q_{0.25} %s$"%suff : samples_theta_constr.quantile(0.25, dim=0)[j].item(),
        "$q_{0.50} %s$"%suff : samples_theta_constr.quantile(0.50, dim=0)[j].item(),
        "$q_{0.75} %s$"%suff : samples_theta_constr.quantile(0.75, dim=0)[j].item(),
      })
    
    # update dataframe for each UKI step
    df_quantiles = pd.concat([df_quantiles, pd.DataFrame(dict_quantiles, index=[0])], ignore_index=True, sort=False)

  # figure and axes
  fig, axs  = plt.subplots(3, 3, figsize=(10, 8), sharex="col")
  axs = axs.flatten()
  # plot mean optimisation paths 
  [axs[i].plot(
    log.index.values,
    df_quantiles["$q_{0.50} %s$"%label].values,
    label = "$\\tilde{%s}_{q_{0.50}}$"%label, 
    color = palette[i],
  ) for i, label in enumerate(labels_param) ]
  # plot uncertainties q0.25 - q0.75
  [axs[i].fill_between(
    log.index.values,
    df_quantiles["$q_{0.25} %s$"%label].values,
    df_quantiles["$q_{0.75} %s$"%label].values,
    label = "$%s$"%label, 
    color = palette[i],
    alpha = 0.5,
  ) for i, label in enumerate(labels_param) ]
  # hlines for parameter solution 
  [axs[i].axhline(tsol, ls="-.", color=palette[i] ) for i, (key,tsol, label) in enumerate(zip(param_keys, theta_sol_constrained.cpu().flatten(), labels_param)) ]

  # plot the prior means
  [ax.axhline(m, ls="--", color=col) for ax, m, col in zip(axs.flatten(), prior_mean_constrained, palette)] 

  # set legends
  dummyline_dashed    = Line2D([0,1], [0,1], ls="--",   color="grey", label="Prior $m_i^j$")
  dummyline_dasheddot = Line2D([0,1], [0,1], ls="-.",   color="grey", label="$\\boldsymbol{\\theta}_\\mathrm{sol}$")
  dummyline           = Line2D([0,1], [0,1], ls="-",    color="grey", label="$\\tilde{\\boldsymbol{\\theta}}_{q_{0.50}}$")
  dummyfill           = axs[0].fill_between([], [], [], color="grey", label="$\\tilde{\\boldsymbol{\\theta}}_{q_{0.25}}, \\tilde{\\boldsymbol{\\theta}}_{q_{0.75}}$", alpha=0.3)
  legend_elements = [dummyline_dashed, dummyline_dasheddot, dummyline, dummyfill]
  axs[0].legend(handles=legend_elements, ncol=len(legend_elements), loc='upper left', bbox_to_anchor=(0., 1.4, 1., .102))

  # set labels
  [axs[i].set_xlabel("UKI step") for i in (7,)]
  # last figure settings
  plt.subplots_adjust(hspace=0.2, wspace=0.5)
  [ax.grid(False) for ax in axs.flatten()]
  [ax.set_ylabel("$%s$"%ylabel) for ax, ylabel in zip(axs.flatten(), labels_param)]
  fig.savefig(
    os.path.join(plot_path, "optim_path_quantiles_" + fn_suffix + ".pdf", ),
    bbox_inches='tight',
  )
  #plt.show()


def plot_optimisation_path():
  # define palette if necessary
  paletteR = ["#cc5050","#ceb5a7",]
  palette = ["#2596be", "#a17c6b","#5b7b7a","#3c887e","#4e938a","#5e9d95","#6da69f"]
  # labels and figure settings
  labels_param = ("R_P", "R_L", "c_0", "a", "b", "p", "n", "\\phi", "K")# "d\\sigma_y^2/dx")
  mpl.rcParams['font.size'] = 18
  # figure and axes
  fig, axs  = plt.subplots(3, 3, figsize=(10, 8), sharex="col")
  axs = axs.flatten()
  # Plot optimisation paths means
  # -plot mean optimisation paths for source rates R1 and R2
  [axs[i].plot(
    log.index.values,
    box_constraints(
      torch.tensor(log["mean_" + key].values, dtype=torch.float),
      method = mconstraints,
      tmin   = constraints_lower.flatten()[i],
      tmax   = constraints_upper.flatten()[i],
    ).cpu(),
    label="$f_\\mathrm{constr}(\\mu_{%s})$"%label, color=paletteR[i]) for i,(key,label) in enumerate(zip(param_keys[:N_sc], labels_param[:N_sc]))
  ]
  # plot mean optimisation paths for atmospheric variables 
  # - a, b, alpha, nu, phi, K
  [axs[2+i].plot(
    log.index.values,
    box_constraints(
      torch.tensor(log["mean_" + key].values, dtype=torch.float),
      method = mconstraints,
      tmin   = constraints_lower.flatten()[i+N_sc],
      tmax   = constraints_upper.flatten()[i+N_sc],
    ).cpu(),
    label="$f_\\mathrm{constr}(\\mu_{%s})$"%label, color=palette[i]) for i,(key,label) in enumerate(zip(param_keys[N_sc:], labels_param[N_sc:]))
  ]
  # plot the uncertainty as fill between min-max plots
  itheta = 0
  for axes, pal, pks,lbl in zip([axs[:2], axs[2:]], [paletteR, palette], [param_keys[:N_sc], param_keys[N_sc:] ], [labels_param[:N_sc], labels_param[N_sc:]]):
    for i, (key, label) in enumerate(zip(pks, lbl)):
      axes[i].set_ylabel("$%s$"%label)
      axes[i].fill_between(
        log.index.values,
        box_constraints(
          torch.tensor( (log["mean_" + key] - log["std_" + key]).values, dtype=torch.float),
          method = mconstraints,
          tmin   = constraints_lower.flatten()[itheta],
          tmax   = constraints_upper.flatten()[itheta],
        ).cpu(),
        box_constraints(
          torch.tensor( (log["mean_" + key] + log["std_" + key]).values, dtype=torch.float),
          method = mconstraints,
          tmin   = constraints_lower.flatten()[itheta],
          tmax   = constraints_upper.flatten()[itheta],
        ).cpu(),
        alpha = 0.3,
        label = "$f_\\mathrm{constr}(\\mu_\\mathrm{%s} \\pm \\sigma_\\mathrm{%s})$"%(label, label),
        color = pal[i],
      )
      itheta += 1

  # hlines for parameter prior mean
  [axs[i].hlines(tsol, xmin=0, xmax = log.index.values[-1], ls="--", color=(paletteR + palette)[i] ) for i, (key,tsol,label) in enumerate(zip(param_keys, prior_mean_constrained.cpu().flatten(), labels_param)) ]
  # hlines for parameter solution 
  [axs[i].hlines(tsol, xmin=0, xmax = log.index.values[-1], ls="-.", color=(paletteR + palette)[i] ) for i, (key,tsol, label) in enumerate(zip(param_keys, theta_sol_constrained.cpu().flatten(), labels_param)) ]

  # set legends
  dummyline_dashed    = Line2D([0,1], [0,1], ls="--", color="grey", label="Prior $m_i^j$")
  dummyline_dasheddot = Line2D([0,1], [0,1], ls="-.", color="grey", label="$\\theta_\\mathrm{sol}$")
  dummyline           = Line2D([0,1], [0,1], ls="-", color="grey", label="$m_i^j$")
  dummyfill           = axs[0].fill_between([], [], [], color="grey", label="$\\pm\\mathrm{diag}(C_i)^j$", alpha=0.3)
  legend_elements = [dummyline_dashed, dummyline_dasheddot, dummyline, dummyfill]
  axs[0].legend(handles=legend_elements, ncol=len(legend_elements), loc='upper left', bbox_to_anchor=(0., 1.4, 1., .102))

  # set labels
  [axs[i].set_xlabel("UKI step") for i in (7,)]
  [ax.grid(False) for ax in axs.flatten()]
  # last figure settings
  plt.subplots_adjust(hspace=0.2, wspace=0.5)
  fig.savefig(
    os.path.join(plot_path, "alt_optim_path_" + fn_suffix + ".pdf", ),
    bbox_inches='tight',
  )

# Plot optimisation error of the equivalent nonlinear least-squares problem
def plot_optimerr():
  # compute the noiselevels
  Sigma_sol_conc_inv = torch.linalg.solve(Sigma_sol_conc, torch.eye(*Sigma_sol_conc.shape))
  norm_noise_conc = 0.5 * meas_noise_conc @ Sigma_sol_conc_inv @ meas_noise_conc

  Sigma_sol_wind_inv = torch.linalg.solve(Sigma_sol_wind, torch.eye(*Sigma_sol_wind.shape))
  norm_noise_wind = 0.5 * meas_noise_windspeed @ Sigma_sol_wind_inv @ meas_noise_windspeed

  Sigma_sol_winddir_inv = torch.linalg.solve(Sigma_sol_winddir, torch.eye(*Sigma_sol_winddir.shape))
  norm_noise_winddir    = 0.5 * meas_noise_winddir @ Sigma_sol_winddir_inv @ meas_noise_winddir


  # color samples for showing M-step in E-step
  f, ax = plt.subplots(1,4, figsize=(15,5), gridspec_kw={"hspace" : 0.2, "wspace" : 0.6})
  for i in log["i_EM"].unique():
    # DKL between consecutive posterior approximations
    ax[0].plot(
      log["step"][log["i_EM"] == i],
      log["DKL_Pt-1_Pt"][log["i_EM"] == i],
      lw=2,
      color="black",
      alpha = 0.5,
    )
    # type-I MAP
    ax[1].plot(
      log["step"][log["i_EM"] == i],
      log["optimerr"][log["i_EM"] == i],
      lw=2,
      color="black",
      alpha = 0.5,
    )
    ax[1].axhline(   
      norm_noise_conc.item() + norm_noise_wind.item() + norm_noise_winddir.item(),
      ls     = "--", 
      lw     = 4,
      color  = "grey",
      zorder = 2,
    )
    # plot frobenius norm of parameter covariance matrix
    ax[2].plot(
      log["step"][log["i_EM"] == i],
      log["frobC"][log["i_EM"] == i],
      lw=2,
      color="black",
      alpha = 0.5,
    )

  # set ylabels on the UKI internal updates
  ax[0].set_ylabel("$D_\\mathrm{KL}(p_t, p_{t-1})$")
  ax[1].set_ylabel("Negative type-I MAP objective")
  ax[2].set_ylabel("$\\Vert C \\Vert_\\mathrm{F}$")

  # set xlabel for all UKI diagnostics
  [ax[i].set_xlabel("UKI step") for i in range(3)]

  # type-II MAP
  iterations_EM = log_mstep["EM iteration"].unique()
  ax[3].plot(
    iterations_EM,
    log_mstep["minus type-II MAP objective"][log_mstep["Epoch"] + log_mstep["M-step iteration"] == 0],
    color  = "red",
    marker = "d",
    label  = "Initial",
  )
  ax[3].plot(
    iterations_EM,
    log_mstep["minus type-II MAP objective"][(log_mstep["Epoch"] == log_mstep["Epoch"].max()) & (log_mstep["M-step iteration"] == log_mstep["M-step iteration"].max())],
    color  = "blue",
    marker = "*",
    label  = "Last",
  )
  ax[3].set_ylabel("Negative type-II MAP objective")
  ax[3].set_xlabel("M-step iteration")
  ax[3].legend(loc="upper right")
  # savefig
  f.savefig( os.path.join(plot_path, "optimerr_" + fn_suffix + ".pdf" ), format="pdf" )

# prior distribution before constraints
def plot_distribution_matrix():
  sns_param_keys = ["$%s$"%x for x in ("R_1", "R_2", "a", "b", "p", "n", "\\phi", "d\\sigma_y/dx")]
  posterior_covariance = torch.load(os.path.join(load_dir,"posterior_covariance.pt"), weights_only=True)
  posterior = MultivariateNormal(loc = theta_est_mean.squeeze(), covariance_matrix = posterior_covariance)
  sample_post = posterior.sample([1000])
  df_post_sampled = pd.DataFrame(
    sample_post.cpu().numpy(),
    columns = sns_param_keys,
  ) 
  g = sns.PairGrid(df_post_sampled)
  g.map_upper(sns.histplot)
  g.map_lower(sns.kdeplot, fill=True)
  g.map_diag(sns.histplot, kde=True)
  g.savefig(os.path.join(plot_path, "posterior_pairwise_distributions_%s.png"%fn_suffix))

  # constrained prior distribution
  constrained_sample_post = fconstraints(sample_post)
  df_constr_prior_sampled = pd.DataFrame(
    constrained_sample_post.cpu().numpy(),
    columns = sns_param_keys,
  )
  g = sns.PairGrid(df_constr_prior_sampled)
  g.map_upper(sns.histplot)
  g.map_lower(sns.kdeplot, fill=True)
  g.map_diag(sns.histplot, kde=True)
  g.savefig(os.path.join(plot_path, "posterior_constrained_pairwise_distributions_%s.png"%fn_suffix))
  #plt.show()


###########################################################################################################################
#############   Plot estimated measuremnt vs. real measurements  ##########################################################
###########################################################################################################################

def plot_predictions(nsamples : int = 1000, q1 : float = 0.25, q2 : float = 0.75):
  # sample parameters from the prior
  prior               = MultivariateNormal(
    loc = prior_mean.squeeze(), 
    covariance_matrix = prior_covariance,
  )
  theta_samples_prior = prior.sample([nsamples])
  # samples parameters form the uki posterior
  theta_est_mean_uki  = torch.load(os.path.join(load_dir,"posterior_mean_0.pt"),       weights_only=True)
  post_uki_covariance = torch.load(os.path.join(load_dir,"posterior_covariance_0.pt"), weights_only=True)
  L_uki = torch.linalg.cholesky(post_uki_covariance)
  post_uki_covariance_posdef = L_uki @ L_uki.T
  post_uki = MultivariateNormal(
    loc               = theta_est_mean_uki.flatten(),
    covariance_matrix = post_uki_covariance_posdef,
  )
  theta_samples_uki = post_uki.sample([nsamples])

  # sample parameters from the emuki posterior with estimated mean and covariance
  posterior_covariance = torch.load(os.path.join(load_dir,"posterior_covariance_%i.pt"%(1 + i_EM_optim)), weights_only=True)
  # Enforce pos. def. for sampling of MV-Gaussian using product of Chol decomp is used rather than C
  L = torch.linalg.cholesky(posterior_covariance)
  posterior_covariance_posdef = L@L.T
  posterior_mean_emuki = torch.load(os.path.join(load_dir,"posterior_mean_%i.pt"%(1 + i_EM_optim)), weights_only=True)
  # sample theta from emuki posterior
  posterior_emuki = MultivariateNormal(
    loc               = posterior_mean_emuki.squeeze(), 
    covariance_matrix = posterior_covariance_posdef,
  )
  theta_samples_emuki = posterior_emuki.sample([nsamples])

  # compute the constrained samples
  theta_samples_prior_constrained = fconstraints(theta_samples_prior)
  theta_samples_uki_constrained   = fconstraints(theta_samples_uki)
  theta_samples_emuki_constrained = fconstraints(theta_samples_emuki)

  # - define height vector across all relevant heights not only measured heights
  zrange = torch.logspace(0,torch.log10(zmeas_wind_all.max()+1), 100)-1

  # sample measurement noise prior
  pdf_prior_conc_noise    = MultivariateNormal(loc = 0*Sigma_err_obs_conc.diag(),  covariance_matrix = Sigma_err_obs_conc)
  pdf_prior_wind_noise    = MultivariateNormal(loc = 0*zrange,                     covariance_matrix = Sigma_err_obs_wind.diag().unique()*torch.eye(*zrange.shape*2))
  pdf_prior_winddir_noise = MultivariateNormal(loc = 0*Sigma_err_obs_winddir.diag(), covariance_matrix = Sigma_err_obs_winddir)

  # sample measurement noise type-II MAP estimate posterior 
  pdf_conc_noise      = MultivariateNormal(
    loc               = 0*Sigma_err_obs_conc.diag(),    
    covariance_matrix = Psi_typeIIMAP_constrained[1] * Sigma_err_obs_conc)
  pdf_wind_noise      = MultivariateNormal(
    loc               = 0*zrange,
    covariance_matrix = Psi_typeIIMAP_constrained[1] * Sigma_err_obs_wind.diag().unique()*torch.eye(*zrange.shape*2),
  )
  pdf_winddir_noise   = MultivariateNormal(
    loc               = 0*Sigma_err_obs_winddir.diag(), 
    covariance_matrix = Psi_typeIIMAP_constrained[1] * Sigma_err_obs_winddir
  )
  # get samples of concentration, wind speed, wind direction, and eddy diffusivity from samples
  # -prior
  concentration_samples_prior = G_c(theta_samples_prior)             + pdf_prior_conc_noise.sample([nsamples])
  wind_samples_prior          = G_Uz(theta_samples_prior, z=zrange)  + pdf_prior_wind_noise.sample([nsamples])
  winddir_samples_prior       = G_phi(theta_samples_prior)           + pdf_prior_winddir_noise.sample([nsamples])

  # TODO
  # - posterior uki
  concentration_samples_uki = G_c(theta_samples_uki)             + pdf_prior_conc_noise.sample([nsamples])
  wind_samples_uki          = G_Uz(theta_samples_uki, z=zrange)  + pdf_prior_wind_noise.sample([nsamples])
  winddir_samples_uki       = G_phi(theta_samples_uki)           + pdf_prior_winddir_noise.sample([nsamples])

  # -posterior emuki
  concentration_samples_emuki = G_c(theta_samples_emuki)             + pdf_conc_noise.sample([nsamples])
  wind_samples_emuki          = G_Uz(theta_samples_emuki, z=zrange)  + pdf_wind_noise.sample([nsamples])
  winddir_samples_emuki       = G_phi(theta_samples_emuki)           + pdf_winddir_noise.sample([nsamples])

  # comput vertical eddy diffusivity K_z
  kz_samples_prior = theta_samples_prior_constrained[:,-5][:,None] * zrange[None] ** theta_samples_prior_constrained[:,-3][:,None]
  kz_samples_uki   = theta_samples_uki_constrained[:,-5][:,None]  * zrange[None] ** theta_samples_uki_constrained[:,-3][:,None]
  kz_samples_emuki = theta_samples_emuki_constrained[:,-5][:,None]  * zrange[None] ** theta_samples_emuki_constrained[:,-3][:,None]

   # loop over comparison between prior and uki/emuki
  for suffix, concentration_samples_post, wind_samples_post, winddir_samples_post, kz_samples_post in zip(
    ["UKI", "EMUKI"],
    [concentration_samples_uki, concentration_samples_emuki],
    [wind_samples_uki, wind_samples_emuki],
    [winddir_samples_uki, winddir_samples_emuki],
    [kz_samples_uki, kz_samples_emuki],
  ):
    # plot the concentration est., EMA and real. and the vertical windspeed profile
    fig, axs = plt.subplots(1,4, figsize=(22,8), gridspec_kw={"wspace" : 0.3})

    # concentration
    axs[0].fill_between(
      np.arange(M),
      concentration_samples_prior.quantile(q1, dim=0),
      concentration_samples_prior.quantile(q2, dim=0),
      color="red",
      alpha=0.3,
      zorder = 1,
    )
    axs[0].plot(
      np.arange(M),
      concentration_samples_prior.quantile(0.5, dim=0),
      color="red",
      lw = 3,
      zorder = 1,
    )
    axs[0].fill_between(
      np.arange(M),
      concentration_samples_post.quantile(q1, dim=0),
      concentration_samples_post.quantile(q2, dim=0),
      color="blue",
      alpha=0.3,
      zorder = 1,
    )
    axs[0].plot(
      np.arange(M),
      concentration_samples_post.quantile(0.5, dim=0),
      color = "blue",
      lw = 3,
      zorder = 2,
    )
    axs[0].scatter(
      np.arange(M),
      measured_conc_noisy.flatten(),
      color  = "black",
      alpha  = .5,
      zorder = 3,
    )
    axs[0].set_ylim(
      0.9 * measured_conc_noisy.flatten().min(),
      1.1 * measured_conc_noisy.flatten().max(),
    )
    axs[0].set_ylabel("Concentration $[\\mathrm{mg}\\,\\mathrm{m}^{-3}]$")
    axs[0].set_xlabel("Flight time $[\\mathrm{s}]$")
    # plot wind speed profile
    fill_U_prior = axs[1].fill_betweenx(
      y = zrange,
      x1 = wind_samples_prior.quantile(q1, dim=0),
      x2 = wind_samples_prior.quantile(q2, dim=0),
      color="red", alpha=0.3,
      zorder = 1,
    )
    line_U_prior = axs[1].plot(
      wind_samples_prior.quantile(0.5,dim=0),
      zrange,
      color="red",
      lw = 3,
      zorder = 1,
    )
    fill_U = axs[1].fill_betweenx(
      y = zrange,
      x1 = wind_samples_post.quantile(q1, dim=0),
      x2 = wind_samples_post.quantile(q2, dim=0),
      color="blue", alpha=0.3,
      zorder = 1,
    )
    line_U = axs[1].plot(
      wind_samples_post.quantile(0.5,dim=0),
      zrange,
      color="blue",
      lw = 3,
      zorder = 2,
    )
    scat_U = axs[1].scatter(
      measured_windspeed_noisy.flatten(),
      zmeas_wind_all.cpu(),
      color="black",
      alpha  = .5,
      zorder = 3,
    )
    axs[1].set_ylabel("Altitude $[\\mathrm{m}]$")
    axs[1].set_xlabel("Wind speed $[\\mathrm{m} / \\mathrm{s}]$")
    axs[1].set_xlim(0,10)
    # plot the vertical eddy diffusivity K_z
    ax12 = axs[2]
    fill_Kz_prior = ax12.fill_betweenx(
      y  = zrange,
      x1 = kz_samples_prior.quantile(q1, dim=0),
      x2 = kz_samples_prior.quantile(q2, dim=0),
      color = "red", alpha=0.3,
      zorder = 1,
    )
    line_Kz_prior = ax12.plot(
      kz_samples_prior.quantile(0.5,dim=0),
      zrange,
      color="red",
      lw = 3,
      zorder = 1,
    )
    fill_Kz = ax12.fill_betweenx(
      y  = zrange,
      x1 = kz_samples_post.quantile(q1, dim=0),
      x2 = kz_samples_post.quantile(q2, dim=0),
      color = "blue", alpha=0.3,
      zorder = 1,
    )
    line_Kz = ax12.plot(
      kz_samples_post.quantile(0.5,dim=0),
      zrange,
      color="blue",
      lw = 3,
      zorder = 2,
    )
    ax12.set_ylabel("Altitude $[\\mathrm{m}]$")
    ax12.set_xlabel("Vertical eddy diffusivity $[\\mathrm{m}^2 / \\mathrm{s}]$")

    # plot the wind direction measurements and value
    indices_winddir = torch.arange(len(measured_winddir_noisy.flatten()) )
    axs[3].fill_between(
      indices_winddir,
      winddir_samples_prior.quantile(q1,dim=0),
      winddir_samples_prior.quantile(q2,dim=0),
      color = "red", alpha=0.3,
      zorder = 1,
    )
    axs[3].plot(winddir_samples_prior.quantile(0.5,dim=0), color="red", lw=3, zorder=1)
    axs[3].fill_between(
      indices_winddir,
      winddir_samples_post.quantile(q1,dim=0),
      winddir_samples_post.quantile(q2,dim=0),
      color = "blue", alpha=0.3,
      zorder = 1,
    )
    axs[3].plot(winddir_samples_post.quantile(0.5,dim=0), color="blue", lw=3, zorder=2)
    axs[3].scatter(indices_winddir, measured_winddir_noisy.cpu(), color="black", alpha=0.5, zorder=3)
    axs[3].set_ylabel("Wind dir. $[\\mathrm{rad}]$")
    axs[3].set_xlabel("Meas. index")

    # plot solutions
    axs[0].plot(
      np.arange( M ),
      meas_conc_synth_noiseless.cpu().flatten(),
      color="green",
      ls="-.",
      lw=3,
      zorder = 4,
    )
    # p and n solutions
    p_mean_sol = theta_sol_constrained[-4]
    n_mean_sol = theta_sol_constrained[-3]

    line_Usol = axs[1].plot(
      theta_sol_constrained[-6] * zrange ** p_mean_sol,
      zrange,
      color="green",
      ls   ="-.",
      lw=3,
      zorder = 4,
    )
    line_Kzsol = ax12.plot(
      theta_sol_constrained[-5] * zrange ** n_mean_sol,
      zrange,
      color="green",
      ls   ="-.",
      lw=3,
      zorder = 4,
    )
    axs[3].axhline(theta_sol_constrained[-2], color="green", ls="-.", lw=3, zorder=4)

    # add legends for all panels
    legend_elements = [
      Line2D([0], [0], color='green', ls="-.", lw=4, label='True'),
      Line2D([0], [0], marker='o', color='w', label='Raw measurements', markerfacecolor='black', markersize=15),
      Patch(facecolor='blue', edgecolor='blue', label="Posterior"),
      Patch(facecolor='red', edgecolor='red', label="Prior"),
    ]
    axs[1].legend(handles=legend_elements, ncol=len(legend_elements), loc='upper left', bbox_to_anchor=(0., 1.02, 1., .102))
    fig.savefig(os.path.join(plot_path, "predictions_" + suffix + "_" + fn_suffix + ".pdf"))

def convergence_mstep(
  log_mstep : pd.DataFrame = log_mstep
) -> None:
  fig = plt.figure(figsize=(15,5))
  # row, col convention
  gs  = mpl.gridspec.GridSpec(4,3,figure=fig, wspace=0.4, hspace=0.2)
  axs = [
    fig.add_subplot(gs[:,0]), # left column
    fig.add_subplot(gs[0,1]), # mid, row 1
    fig.add_subplot(gs[1,1]), # mid, row 2
    fig.add_subplot(gs[2,1]), # mid, row 3
    fig.add_subplot(gs[3,1]), # mid, row 4
    fig.add_subplot(gs[:,2]), # right column
  ]
  [axs[i].sharex(axs[-2]) for i in (1,2,3)]
  axs[-2].set_xlabel("SGD step")

  # plot the Q, Psi, grad Q wrt. Psi
  axs[0].set_ylabel("$-Q(\\Psi,\\Psi') - \\log p(\\Psi)$")
  log_mstep["minus type-II MAP objective"].plot(
    ax    = axs[0],
    color = "black",
    lw    = 2,
    alpha = 0.75,
    label = "All",
  )
  h, l = axs[0].get_legend_handles_labels()
  axs0_twiny = axs[0].twiny()
  axs0_twiny.set_xlabel("EM iteration")
  iterations_EM = log_mstep["EM iteration"].unique()
  axs0_twiny.plot(
    iterations_EM,
    log_mstep["minus type-II MAP objective"][log_mstep["Epoch"] + log_mstep["M-step iteration"] == 0],
    color="red",
    marker = "d",
    label = "Initial",
  )
  axs0_twiny.plot(
    iterations_EM,
    log_mstep["minus type-II MAP objective"][(log_mstep["Epoch"] == log_mstep["Epoch"].max()) & (log_mstep["M-step iteration"] == log_mstep["M-step iteration"].max())],
    color="blue",
    marker = "*",
    label = "Last",
  )
  h0, l0 = axs0_twiny.get_legend_handles_labels()
  legend_elements = h + h0
  axs0_twiny.legend(handles = legend_elements, ncol = 1, loc="upper right")
  # set zorder on black line to zorder of twin axis + 1 to have black line on top
  axs[0].set_zorder(axs0_twiny.get_zorder() + 1)
  axs[0].patch.set_visible(False)

  # set labels and plot psi and gradients
  axs[-1].set_ylabel("$\\log | \\nabla_{\\boldsymbol{\\psi}}[-Q(\\Psi,\\Psi') - \\log p(\\Psi)] |$")
  keys_psi   = [k for k in log_mstep.keys() if k[:4]=="Psi_"]
  labels_psi = [k.lower() for k in log_mstep.keys() if k[:4]=="Psi_"]
  cols       = ["black", "red", "green", "orange"]
  lab_hp     = [
    "\\mu_{\\phi}",
    "k_{\\boldsymbol{\\Sigma}}",
    "\\mu_{c_0}",
    "k_{\\boldsymbol{C}_0}",
  ]
  lab_hp_constr = [
    "\\tilde{\\mu}_{\\phi}",
    "\\tilde{k}_{\\boldsymbol{\\Sigma}}",
    "\\tilde{\\mu}_{c_0}",
    "\\tilde{k}_{\\boldsymbol{C}_0}",
  ]

  # get psi and constrained psi time-series
  psi = torch.tensor(np.array([log_mstep[keys_psi[i]].to_numpy() for i in range(len(keys_psi))]), dtype=torch.float).T
  prior_mean_psi = torch.load(os.path.join(load_dir, "prior_mean_psi.pt"), weights_only = True).detach()
  psi_constr = torch.concat([fconstraints_psi(prior_mean_psi), fconstraints_psi(psi)], dim=0)
  for i in range(len(keys_psi)):
    axs[i+1].plot(
      psi_constr[:,i],
      color = cols[i],
    )
    # set ylabel
    axs[i+1].set_ylabel("$%s$"%lab_hp_constr[i])
    """
    if i != 3:
      axs[i+1].plot(
        psi_constr[:,i],
        color = cols[i],
      )
      # set ylabel
      axs[i+1].set_ylabel("$%s$"%lab_hp_constr[i])
    else:
      axs[i+1].plot(
        psi[:,i],
        color = cols[i],
      )
      # set ylabel
      axs[i+1].set_ylabel("$%s$"%lab_hp[i])
    """
    # plot the log of the absolute value of the gradients wrt. hyperparams psi
    np.log(log_mstep["dminMAPII_dPsi_%i"%i].abs()).plot(
      ax    = axs[-1],
      color = cols[i],
    )
  # make legends on top of two last columns 
  legend_elements = [
    Line2D([0], [0], color=cols[i], label = "$\\%s = %s$"%(labels_psi[i], lab_hp[i])) for i in range(len(keys_psi))
  ]
  axs[0].legend(handles=legend_elements, ncol=len(legend_elements), loc='upper left', bbox_to_anchor=(1.2, 1.1, 1., .102))
  [ax.grid(visible=False) for ax in axs + [axs0_twiny,] ]
  fig.savefig( os.path.join(plot_path, "mstep_convergence_" + fn_suffix + ".pdf") )

def plot_Q_variance_EM_iter(
  noisy_joint_measurements = torch.concat([
    measured_winddir_noisy,
    measured_windspeed_noisy,
    measured_conc_noisy,
  ], dim = 0),
  forward_operator_joint = forward_operator_joint,
  prior_mean = prior_mean,
  prior_cov  = prior_cov,
  P_priorcov = inverse_via_cholesky(prior_cov),
  # obserr cov matrix and inverse (precision)
  cov_meas_prior_joint = Sigma_err_obs,
  Pmatrix              = inverse_via_cholesky(Sigma_err_obs),
  # hyperparm constraint function
  fconstraints_psi = fconstraints_psi,
  device = device,
):
  # define Q function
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

  # define Psi before M-step
  psi_prior_mean = torch.load(os.path.join(load_dir, "prior_mean_psi.pt"), weights_only=True).flatten().detach()
  psi_t = torch.from_numpy(np.array([log_mstep[k][log_mstep["Epoch"] + log_mstep["M-step iteration"] == 0] for k in log_mstep.keys() if k[:4]=="Psi_"]))
  psi_t = torch.concat([psi_prior_mean[:,None], psi_t], dim=1).T.to(torch.float)

  # iterate over all EM-iterations
  for i_EM in range(0, N_EM, N_EM//4):
    print("i_EM = ", i_EM)
    # instantiate UKI posterior approx
    theta_est_mean_uki  = torch.load(os.path.join(load_dir,"posterior_mean_%i.pt"%(i_EM) ),       weights_only=True)
    post_uki_covariance = torch.load(os.path.join(load_dir,"posterior_covariance_%i.pt"%(i_EM) ), weights_only=True)
    L_uki = torch.linalg.cholesky(post_uki_covariance)
    post_uki_covariance_posdef = L_uki @ L_uki.T
    post_uki = MultivariateNormal(
      loc               = theta_est_mean_uki.flatten(),
      covariance_matrix = post_uki_covariance_posdef,
    )
     
    # plot of Q with different number of samples to decide a sufficient number of samples
    # in term of the MC error
    pd_Q_nsamples = pd.DataFrame()
    theta_sampled = post_uki.expand(batch_shape=(20000,) ).sample().to(device)
    for n in np.logspace(1,2,3):
      Nsamples = int(n)
      try:
        for itheta in range(100):
          indices_mb = torch.randperm(20000)[:Nsamples]
          Qtest = Q_Psi_Psiprime(theta_sampled = theta_sampled[indices_mb], Psi=psi_t[i_EM]).cpu()
          # next row
          df_sample = pd.DataFrame({
            "Number of samples"          : Nsamples, 
            "$-Q(\\Psi=\\Psi', \\Psi')$" : Qtest.detach().cpu().item()
          }, index=[0])
          # add row
          pd_Q_nsamples = pd.concat([pd_Q_nsamples, df_sample], ignore_index=True)
          if not itheta%100:
            print("itheta ", itheta, "Nsamples ", Nsamples)

      except Exception as e: #torch.OutOfMemoryError:
        print("EXCEPTION :", e)
        #print("Out of memory for this sample size!")

    # plot violin + sina
    fig, ax = plt.subplots(1,1, figsize=(10,7))
    sns.violinplot(x="Number of samples", y="$-Q(\\Psi=\\Psi', \\Psi')$", data=pd_Q_nsamples, inner="point", ax=ax)
    ax.set_xticks(ax.get_xticks(), labels=["1e"+"%.1f"%np.log10(x) for x in pd_Q_nsamples["Number of samples"].unique()])
    fig.tight_layout()
    fig.savefig(os.path.join(config.PLOT_PATH, "EM_synth", "EM_Mstep_nsamples_minusQ_scaling_synth_iEM%i.pdf"%(i_EM) ))

def main():
  plot_measurement_residual_map()
  plot_optimisation_path() 
  #plot_optimisation_path_uq_with_quantiles()
  plot_optimerr()
  plot_predictions()
  #plot_distribution_matrix() # TODO add if you want to visalise the unconstrained and constrained distributions
  convergence_mstep()
  #plot_Q_variance_EM_iter()

if __name__ == "__main__":
  main() 

