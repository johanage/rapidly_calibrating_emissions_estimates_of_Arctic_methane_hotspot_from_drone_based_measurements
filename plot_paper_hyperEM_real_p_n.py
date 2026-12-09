# general imports
import os, sys
import matplotlib as mpl
import pandas as pd
import xarray as xr
import torch, numpy as np
from torch.distributions import MultivariateNormal, LowRankMultivariateNormal
import utm

# utilitary imports
from functools import partial
from math import prod
from tqdm import tqdm
from itertools import product 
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
tex_scale = 1.0
width = textwidth * tex_scale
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
ylim = [-110, 350]

# reload altumpt only from domain
thermal = thermal.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))
ndvi    = ndvi.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))
rgb     = rgb.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))
dem     = dem.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))

# background from predictors
nskip = 10
s_source = 10

# ------------ Load reference data ------------
df_reference = pd.read_csv(os.path.join(config.DATA_PATH, "20250826-0901_LagoonPingo_water_samples_gas_chamber_data_Geert_Hensgeens_JFA_csv_tab.csv"))
out_utm = utm.from_latlon(
  df_reference["Latitude (N)"].values,
  df_reference["Longitude (E)"].values,
)
df_reference["UTM.Easting [m]"] = out_utm[0]
df_reference["UTM.Northing [m]"] = out_utm[1]

# define filename suffix for the timeseries data
tensordir = "nonavg_xref517023_yref8685187"
fn_suffixes = [x[3:] for x in os.listdir(os.path.join(config.DATA_PATH, tensordir) ) if "ch4_" in x]
fn_suffixes = sorted(fn_suffixes)

# load tensors from path
path = os.path.join(config.DATA_PATH, tensordir)

# load measurement positions
noisy_measured_conc, noisy_measured_conc_ppm, northing, easting, h_ortho, u, v, w = (torch.tensor([], dtype=torch.float),)*8
len_file = []
# TODO clean up read files that you don't use
for ifile in [i for i in range(13)]:
  # choose specific flight
  fn_suffix   = fn_suffixes[ifile]
  print("Inverting for file: ", fn_suffix)

  # filenames
  fn_meas     = "ch4" + fn_suffix
  fn_temp     = "T_anem_degC" + fn_suffix
  fn_pressure = "P_anem_kPA" + fn_suffix
  fn_north    = "northing" + fn_suffix
  fn_east     = "easting" + fn_suffix
  fn_h_ortho  = "h_ortho" + fn_suffix

  # get northing
  northing = torch.concat(
    [northing, torch.load(os.path.join(path, fn_north), weights_only=True)],
    dim = 0,
  )
  easting  = torch.concat(
    [easting, torch.load(os.path.join(path, fn_east),  weights_only=True)],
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
  # load measurement data
  meas_ppm = torch.load(os.path.join(path, fn_meas),  weights_only=True)
  noisy_measured_conc_ppm = torch.concat(
    [noisy_measured_conc_ppm, meas_ppm],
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
  noisy_measured_conc = torch.concat(
    [noisy_measured_conc, meas_density],
    dim = 0,
  )
  len_file.append(len(noisy_measured_conc))

  # load the wind measurements
  fn_u = "u" + fn_suffix
  fn_v = "v" + fn_suffix
  fn_w = "w" + fn_suffix
  uflight, vflight, wflight = [torch.load(os.path.join(path, fn), weights_only=True) for fn in [fn_u, fn_v, fn_w]] 
  u = torch.concat(
    [u, uflight],
    dim = 0,
  )
  v = torch.concat(
    [v, vflight],
    dim = 0,
  )
  w = torch.concat(
    [w, wflight],
    dim = 0,
  )

# load log
#lseeds_string = config.lseeds_string_real_GEM_constrained_kC0_earlystopping 
lseeds_string = config.lseeds_string_real_GEM_constrained_kC0 
#lseeds_string = config.lseeds_string_real_GEM_constrained_kC0_T40_Nem10
lseeds = [int(s.split("seed_")[-1]) for s in lseeds_string.split("\n")[1:-1]]
ntot_flights = len(lseeds)
load_data_dict = {
  "Flight"   : [i for i in range(ntot_flights)],
  "Nseed"    : lseeds,
  "M"        : config.M_all,
  "Tstop"    : [config.Tstop,]      * ntot_flights, # UKI run beyond convergence
  "dt"       : [config.delta_t,]    * ntot_flights,
  "I1"       : [config.I1,]         * ntot_flights,
  "I2"       : [config.I2,]         * ntot_flights,
"uki_method" : [config.uki_version] * ntot_flights,
}
load_data_dict = pd.DataFrame(load_data_dict)
# updates on specific flights
Nflight        = int(sys.argv[1]) # choose which flight to produce plots from
flight_config  = load_data_dict[load_data_dict["Flight"]==Nflight]
dt             = flight_config["dt"].item()
Nseed          = flight_config["Nseed"].item()
M              = flight_config["M"].item()
Tstop          = flight_config["Tstop"].item()
I1             = flight_config["I1"].item()
I2             = flight_config["I2"].item()
uki_method     = flight_config["uki_method"].item()

# set plot path
subdir = "real/f%s_wEM"%Nflight
plot_path = os.path.join(config.PLOT_PATH, "uki", subdir)
if not os.path.exists(plot_path):
  os.mkdir(plot_path)

# real data log config
logdir_suffix = ""
logfile_suffix = "multisource"

# load log file
subdir_load = "real"
load_dir  = os.path.join(config.RESULTS_PATH,"uki", subdir_load, "f_%i__seed_%i%s"%(Nflight,Nseed, logdir_suffix))
fn_suffix = "hyperEM_p_n_seed%i_%s_N256_M%i_dt%s_Tstop%i__%s"%(Nseed, uki_method, M, dt, Tstop, logfile_suffix)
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
# get key for prior
key_first = (log.index == log.index[0])
# get key for UKI 
index_uki  = log[log["i_EM"] == 0].index.values[-1]
key_uki    = (log.index == index_uki)
# get key for emuki
index_last = log[log["optimerr"] == log["optimerr"].min()].index.values[-1]
key_last = (log.index == index_last)
i_EM_optim = log_mstep["EM iteration"].max().item()
# OLD
#key_typeIIMAP = log_mstep["minus type-II MAP objective"] == log_mstep["minus type-II MAP objective"].min()
#i_EM_optim = log_mstep[key_typeIIMAP]["EM iteration"].item()


# 3.) get type-II MAP hyperparameters
Psi_typeIIMAP = log_mstep.iloc[-1][[k for k in log_mstep.keys() if k[:4] == "Psi_"]].to_numpy()
Psi_typeIIMAP = torch.from_numpy(Psi_typeIIMAP).squeeze()

# ------- Construct the hyperparameter constraints -----------------
constraints_lower_psi = torch.load(os.path.join(load_dir, "constraints_lower_psi.pt"), weights_only=True)
constraints_upper_psi = torch.load(os.path.join(load_dir, "constraints_upper_psi.pt"), weights_only=True)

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

# get constrained type-II MAP hyperparameter
Psi_typeIIMAP_constrained = fconstraints_psi(Psi_typeIIMAP).squeeze()
print("type-II MAP Psi_constrained: ", Psi_typeIIMAP_constrained)

# load multidim data (arrays and tensors)
sourcemask        = torch.load(os.path.join(load_dir,"sourcemask.pt"),        weights_only=True)
constraints_lower = torch.load(os.path.join(load_dir,"constraints_lower.pt"), weights_only=True)
constraints_upper = torch.load(os.path.join(load_dir,"constraints_upper.pt"), weights_only=True)

# load prior mean constrained tensor
prior_mean             = torch.load(os.path.join(load_dir, "prior_mean_orig.pt"),   weights_only=True)
prior_covariance       = torch.load(os.path.join(load_dir, "prior_cov_orig.pt"),    weights_only=True)
prior_mean_constrained = torch.load(os.path.join(load_dir, "prior_mean_constr.pt"), weights_only=True)
prior_mean_constrained = torch.load(os.path.join(load_dir, "prior_mean_constr.pt"),    weights_only=True)

# concentration measurements
Cest              = torch.load(os.path.join(load_dir,"concentration_est.pt"), weights_only=True)
noisy_measured_conc  = torch.load(os.path.join(load_dir, "meas_real.pt"),        weights_only=True)
Mconc             = len(noisy_measured_conc.flatten())
measpos           = torch.load(os.path.join(load_dir, "meas_pos.pt"),         weights_only=True)

# wind measurements
zmeas_wind_all                  = torch.load(os.path.join(load_dir, "zmeas_wind_all.pt"),   weights_only=True)
noisy_measured_windspeed_nomask = torch.load(os.path.join(load_dir, "noisy_measured_windspeed_nomask.pt"), weights_only=True)
noisy_measured_windspeed        = noisy_measured_windspeed_nomask[~noisy_measured_windspeed_nomask.isnan()].cpu()
noisy_measured_winddir          = torch.load(os.path.join(load_dir, "noisy_measured_winddir.pt"),          weights_only=True)
M_winddir                       = len(noisy_measured_winddir.flatten())
h_ortho_nosel                   = torch.load(os.path.join(load_dir, "h_ortho_nosel.pt"), weights_only=True)

# assumed observation error covariance matrix
Sigma_err_obs         = torch.load(os.path.join(load_dir, "cov_meas_orig.pt"), weights_only=True)
Mtot                  = Sigma_err_obs.shape[0]
Sigma_err_obs_winddir = Sigma_err_obs.diag()[:M_winddir].diag()
Sigma_err_obs_wind    = Sigma_err_obs.diag()[M_winddir:(Mtot-Mconc)].diag()
Sigma_err_obs_conc    = Sigma_err_obs.diag()[-Mconc:].diag()

# surface data and source positions
surface   = torch.load(os.path.join(config.DATA_PATH, "surface_N256_xref_517023_yref_8685187.pt"), weights_only=True)
sourcepos = surface[:,sourcemask.ravel()]

# ------- Construct the constraints -----------------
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

# print estimated thetas
print("Ens. mean theta")
for k,t in zip(param_keys, theta_est_mean_constrained.flatten() ): print(k, t.item())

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

# joint forward operator
def forward_operator_joint(theta):
  Gout_winddir       = G_phi(theta)
  Gout_windspeed     = partial(G_Uz, z = zmeas_wind_all)(theta)
  Gout_concentration = partial(G_c, measpos = measpos)(theta)
  return torch.concat([Gout_winddir, Gout_windspeed, Gout_concentration], dim=1)

###################################################################
# ---------------- Plots -----------------------------------------##
####################################################################
# rgb background
# -> reduce resolution by interpolating at midvalues of downsamples coordinates
xsel = rgb.X.values[::nskip]
ysel = rgb.Y.values[::nskip]
xsel_mids = (xsel[1:] + xsel[:-1])/2
ysel_mids = (ysel[1:] + ysel[:-1])/2
rgb_f32 = rgb["RGB_lagoon_uint8"].astype(np.float32)
rgb_msel = rgb_f32.interp(X = xsel_mids, Y = ysel_mids, method="linear").values.astype(np.uint8)

# ----- Plot the birds-eye view concentration measurements and resulting source rates at source locations ----
def plot_horview_measurement_and_source_rates():
  # plot the sources and concentration, and their residuals (in synthetic exp)
  fig, ax  = plt.subplots(1,1, figsize=(7,5))
  ax.pcolormesh(
    xsel,
    ysel,
    np.swapaxes(rgb_msel.T,0,1),
    linewidth=0,
    rasterized=True,
  )

  # scatter plots of source rates and concentration measurements
  for i, (lab, x, marker, color) in enumerate( zip(["pingo", "lake", ], ind_s, ["^", "o"], ["#ff5433", "#ffba33"]) ):
    imR = ax.scatter(
      sourcepos[0].cpu()[x],
      sourcepos[1].cpu()[x],
      s      = s_source,
      marker = marker,
      color  = color,
      label  = "$R_{\\mathrm{%s}}$"%(lab),
    )

  # plot the est. measurements with in the same map as the RBG image of the domain and source rate locations
  if Nflight == 11:
    L1 = 100
    L2 = 300
  else:
    L1 = 0
    L2 = -1
  scatC = ax.scatter(
    measpos[0].cpu()[L1:L2],
    measpos[1].cpu()[L1:L2],
    s=10*noisy_measured_conc.flatten()[L1:L2],
    c=noisy_measured_conc.flatten()[L1:L2],
    cmap="hot",
    marker = "s",
  )
  plt.colorbar(scatC, ax=ax, label="$\\rho_\\mathrm{CH4} [\\mathrm{mg} \\, \\mathrm{m}^{-3}]$", pad=0.05);

  # plot wind direction +- std
  len_arrow = 20
  [ax.arrow(
    60, 120,
    len_arrow*np.sin(x.item()),
    len_arrow*np.cos(x.item()),
    width = 3,
    label=y,
    color=z,
    alpha=.5,
  ) for x,y,z in zip([
    theta_est_mean_constrained[-2], 
    post_q0_25[-2], 
    post_q0_75[-2]
  ],[
    "$\\phi_\\mathrm{median} = %i^\\circ$"%(360*theta_est_mean_constrained[-2]/2/np.pi),
    "$\\phi_\\mathrm{q_{0.25}} = %i^\\circ$"%(360*post_q0_25[-2]/2/np.pi),
    "$\\phi_\\mathrm{q_{0.75}} = %i^\\circ$"%(360*post_q0_75[-2]/2/np.pi),
  ], ["black", "red", "red"])]

  # set axes information
  ax.set_xlabel("East  $\\, [\\mathrm{m}]$")
  ax.set_ylabel("North $\\, [\\mathrm{m}]$")
  #title = "Origin at UTM $(%.1f \\, \\mathrm{E}, %.1f \\, \\mathrm{N})$"%(xref, yref)
  title = "Transect flight %i"%(1+Nflight)
  ax.set_title(title, pad=10)
  ax.set_xlim(-75, 200)
  ax.set_ylim(-50, 275)

  # generate and locate legends under x-axis
  h, l = ax.get_legend_handles_labels()
  legend_elements = [
    h[2],
    Line2D([0], [0], marker='^', color='w', label="$R_\\mathrm{pingo}$", markerfacecolor="#ff5433", markersize=15),
    h[3],
    Line2D([0], [0], marker='o', color='w', label="$R_\\mathrm{lake}$", markerfacecolor= "#ffba33", markersize=15),
    h[4],
    Line2D([0], [0], marker='s', color='w', label="$\\rho_\\mathrm{CH4}$", markerfacecolor='grey', markersize=15),
  ]
  ax.legend(
    handles=legend_elements, 
    ncol=len(legend_elements)//2, 
    loc='lower left', 
    bbox_to_anchor=(-0.2, -.45, 1., .102),
    fontsize=16,
)
  fig.savefig( os.path.join(plot_path, fn_suffix + "_fluximg.pdf") )

######################################################################################
################## Optimisation path parameters and data "############################
######################################################################################

# ------------- Alternative plot estimate and optimisation path ----------------------
logOP = log#.loc[:Tstop+1]
xOP = logOP.index.values # all steps + prior

def plot_optimisation_path():
  labels_param = ("R_1", "R_2", "c0","a", "b", "p", "n", "\\phi", "K") #"d\\sigma_y^2/dx")
  fig, axs  = plt.subplots(3, 3, figsize=(10, 8), sharex="col")
  axs = axs.flatten()
  # define palette if necessary
  paletteR = ["#cc5050","#ceb5a7",]
  palette = ["#2596be", "#a17c6b","#5b7b7a","#3c887e","#4e938a","#5e9d95","#6da69f"]

  # Plot optimisation paths means
  # plot mean optimisation paths for source rates R1 and R2
  [axs[i].plot(
    xOP, 
    box_constraints(
      torch.tensor(logOP["mean_" + key].values, dtype=torch.float),
      method = mconstraints,
      tmin   = constraints_lower.flatten()[i],
      tmax   = constraints_upper.flatten()[i],
    ).cpu(),
    label="$f_\\mathrm{constr}(\\mu_{%s})$"%label, color=paletteR[i]) for i,(key,label) in enumerate(zip(param_keys[:N_sc], labels_param[:N_sc]))
  ]
  # plot mean optimisation paths for atmospheric variables 
  # - a, b, alpha, nu, phi, dsigma_y^2/dx
  [axs[2+i].plot(
    xOP,
    box_constraints(
      torch.tensor(logOP["mean_" + key].values, dtype=torch.float),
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
        xOP,
        box_constraints(
          torch.tensor( (logOP["mean_" + key] - logOP["std_" + key]).values, dtype=torch.float),
          method = mconstraints,
          tmin   = constraints_lower.flatten()[itheta],
          tmax   = constraints_upper.flatten()[itheta],
        ).cpu(),
        box_constraints(
          torch.tensor( (logOP["mean_" + key] + logOP["std_" + key]).values, dtype=torch.float),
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
  [axs[i].hlines(tsol, xmin=0, xmax = xOP[-1], label="Prior : $c(\\mu_{%s})$"%label, ls="--", color=paletteR[i] ) for i, (key,tsol,label) in enumerate(zip(param_keys[:N_sc], prior_mean_constrained.cpu().flatten()[:N_sc], labels_param[:N_sc] )) ]
  [axs[2+i].hlines(tsol, xmin=0, xmax = xOP[-1], label="Prior: $c(\\mu_{%s})$"%label, ls="--", color=palette[i] ) for i, (key,tsol, label) in enumerate(zip(param_keys[N_sc:], prior_mean_constrained.cpu().flatten()[N_sc:], labels_param[N_sc:] )) ]

  # set legends
  dummyline_dashed = Line2D([0,1], [0,1], ls="--", color="grey", label="Prior $m_i^j$")
  dummyline = Line2D([0,1], [0,1], ls="-",         color="grey", label="$m_i^j$")
  dummyfill = axs[0].fill_between([], [], [],      color="grey", label="$\\pm\\mathrm{diag}(C_i)^j$", alpha=0.3)
  legend_elements = [dummyline_dashed, dummyline, dummyfill]
  axs[0].legend(handles=legend_elements, ncol=len(legend_elements), loc='upper left', bbox_to_anchor=(0., 1.4, 1., .102)) 

  # fix axes
  [ax.grid(False) for ax in axs.flatten()]
  axs[7].set_xlabel("UKI step")
  plt.subplots_adjust(hspace=0.2, wspace=0.5)
  #plt.show()
  fig.savefig( 
    os.path.join(plot_path, "alt_optim_path_" + fn_suffix + ".pdf", ), 
    bbox_inches='tight',
  )

# Plot optimisation error of the equivalent nonlinear leas-squares problem
def plot_optimerr():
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
  posterior_covariance = torch.load(os.path.join(load_dir,"posterior_covariance_%i.pt"%(1 + i_EM_optim) ), weights_only=True)
  # Enforce pos. def. for sampling of MV-Gaussian using product of Chol decomp is used rather than C
  L = torch.linalg.cholesky(posterior_covariance)
  posterior_covariance_posdef = L@L.T
  posterior_mean_emuki = torch.load(os.path.join(load_dir, "posterior_mean_%i.pt"%(1 + i_EM_optim)), weights_only=True)
  # sample theta from emuki posterior
  posterior_emuki     = MultivariateNormal(
    loc               = posterior_mean_emuki.squeeze(), 
    covariance_matrix = posterior_covariance_posdef,
  )
  theta_samples_emuki = posterior_emuki .sample([nsamples])

  # compute the constrained samples
  theta_samples_prior_constrained = fconstraints(theta_samples_prior)
  theta_samples_uki_constrained   = fconstraints(theta_samples_uki)
  theta_samples_emuki_constrained = fconstraints(theta_samples_emuki)

  # - define height vector across all relevant heights not only measured heights
  zrange = torch.logspace(0,torch.log10(zmeas_wind_all.max()+1), 100)-1

  # sample measurement noise prior
  pdf_prior_conc_noise = MultivariateNormal(
    loc               = 0*Sigma_err_obs_conc.diag(),  
    covariance_matrix = Sigma_err_obs_conc
  )
  pdf_prior_wind_noise = MultivariateNormal(
    loc = 0*zrange,
    covariance_matrix = Sigma_err_obs_wind.diag().unique()*torch.eye(*zrange.shape*2)
  )
  pdf_prior_winddir_noise = MultivariateNormal(
    loc               = 0*Sigma_err_obs_winddir.diag(), 
    covariance_matrix = Sigma_err_obs_winddir
  )
  
  # sample measurement noise type-II MAP estimate posterior 
  pdf_conc_noise      = MultivariateNormal(
    loc               = 0*Sigma_err_obs_conc.diag(),    
    covariance_matrix = Psi_typeIIMAP_constrained[1] * Sigma_err_obs_conc
  )
  pdf_wind_noise      = MultivariateNormal(
    loc               = 0*zrange,
    covariance_matrix = Psi_typeIIMAP_constrained[1] * Sigma_err_obs_wind.diag().unique()*torch.eye(*zrange.shape*2),
  )
  pdf_winddir_noise   = MultivariateNormal(
    loc               = 0*Sigma_err_obs_winddir.diag(), 
    covariance_matrix = Psi_typeIIMAP_constrained[1] * Sigma_err_obs_winddir,
  )

  # get samples of concentration, wind speed, wind direction, and eddy diffusivity from samples
  # -prior
  concentration_samples_prior = G_c(theta_samples_prior)           + pdf_prior_conc_noise.sample([nsamples])
  wind_samples_prior          = G_Uz(theta_samples_prior, z=zrange) + pdf_prior_wind_noise.sample([nsamples])
  winddir_samples_prior       = G_phi(theta_samples_prior)           + pdf_prior_winddir_noise.sample([nsamples])

  # - posterior uki
  concentration_samples_uki = G_c(theta_samples_uki)           + pdf_prior_conc_noise.sample([nsamples])
  wind_samples_uki          = G_Uz(theta_samples_uki, z=zrange) + pdf_prior_wind_noise.sample([nsamples])
  winddir_samples_uki       = G_phi(theta_samples_uki)           + pdf_prior_winddir_noise.sample([nsamples])

  # -posterior emuki
  concentration_samples_emuki = G_c(theta_samples_emuki)           + pdf_conc_noise.sample([nsamples])
  wind_samples_emuki          = G_Uz(theta_samples_emuki, z=zrange) + pdf_wind_noise.sample([nsamples])
  winddir_samples_emuki       = G_phi(theta_samples_emuki)           + pdf_winddir_noise.sample([nsamples])
  
  # comput vertical eddy diffusivity K_z
  kz_samples_prior = theta_samples_prior_constrained[:,-5][:,None] * zrange[None] ** theta_samples_prior_constrained[:,-3][:,None]
  kz_samples_uki   = theta_samples_uki_constrained[:,-5][:,None]  * zrange[None] ** theta_samples_uki_constrained[:,-3][:,None]
  kz_samples_emuki = theta_samples_emuki_constrained[:,-5][:,None]  * zrange[None] ** theta_samples_emuki_constrained[:,-3][:,None]


  # loop over comparison between prior and uki/emuki
  for suffix, concentration_samples_post, wind_samples_post, winddir_samples_post, kz_samples_post in zip(
    ["UKI",                     "EMUKI"],
    [concentration_samples_uki, concentration_samples_emuki],
    [wind_samples_uki,          wind_samples_emuki],
    [winddir_samples_uki,       winddir_samples_emuki],
    [kz_samples_uki,            kz_samples_emuki],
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
      zorder=2,
    )
    axs[0].scatter(
      np.arange(M),
      noisy_measured_conc.flatten(),
      color="black",
      alpha=.5,
      zorder=3,
    )
    axs[0].set_ylim(
      0.9 * noisy_measured_conc.flatten().min(),
      1.1 * noisy_measured_conc.flatten().max(),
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
      zorder=2,
    )
    scat_U = axs[1].scatter(
      noisy_measured_windspeed.cpu(),
      zmeas_wind_all.cpu(),
      color="black",
      alpha=.5,
      zorder=3,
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
    indices_winddir = torch.arange(len(noisy_measured_winddir.flatten()) )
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
    axs[3].scatter(indices_winddir, noisy_measured_winddir.cpu(), color="black", alpha=0.5, zorder=3)
    axs[3].set_ylabel("Wind dir. $[\\mathrm{rad}]$")
    axs[3].set_xlabel("Meas. index")

    # add legends for all panels
    legend_elements = [
      Line2D([0], [0], marker='o', color='w', label='Raw measurements', markerfacecolor='black', markersize=15),
      Patch(facecolor='blue', edgecolor='blue', label="Posterior"),
      Patch(facecolor='red', edgecolor='red', label="Prior"),
    ]
    axs[1].legend(handles=legend_elements, ncol=len(legend_elements), loc='upper left', bbox_to_anchor=(0., 1.02, 1., .102))
    fig.savefig(os.path.join(plot_path, "predictions_" + suffix + "_" + fn_suffix + ".pdf"))

######################################################################################################################################
############################# Plot source rate distribution and flight transect map with real conc. measurements #####################
######################################################################################################################################

# prior distribution before constraints
def plot_distribution_matrix():
  sns_param_keys = ["$%s$"%x for x in ("R_1", "R_2", "c0", "a", "b", "p", "n", "\\phi", "d\\sigma_y/dx")]
  posterior_covariance = torch.load(os.path.join(load_dir,"posterior_covariance.pt"), weights_only=True)
  L = torch.linalg.cholesky(posterior_covariance)
  Cposdef = L@L.T
  assert (posterior_covariance - Cposdef).norm(2) / posterior_covariance.norm(2) < 1e-5
  assert (posterior_covariance - Cposdef).norm("fro") / posterior_covariance.norm("fro") < 1e-5
  posterior = MultivariateNormal(loc = theta_est_mean.squeeze(), covariance_matrix = Cposdef)
  sample_post = posterior.sample([10000])
  """
  df_post_sampled = pd.DataFrame(
    sample_post.cpu().numpy(),
    columns = sns_param_keys,
  )
  g = sns.PairGrid(df_post_sampled)
  g.map_upper(sns.histplot)
  g.map_lower(sns.kdeplot, fill=True)
  g.map_diag(sns.histplot, kde=True)
  g.savefig(os.path.join(config.PLOT_PATH, "uki", subdir, "posterior_pairwise_distributions_%s.png"%fn_suffix))
  """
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
  g.savefig(os.path.join(config.PLOT_PATH, "uki", subdir, "posterior_constrained_pairwise_distributions_%s.png"%fn_suffix))
  #plt.show()

######################################################################################################################################
############################# Plot source rate distribution and flight transect map with real conc. measurements #####################
######################################################################################################################################
def plot_1Dsource_rate_distributions_flight_hor_flight_path_map(width=width, height=height, ind_s=ind_s, load_data_dict = load_data_dict):
  # The relevant areas to compute the absolute methane emissions from the pingo and lake
  A_tile  = 0.7  # m^2
  rates_ch4_df = pd.DataFrame()
  # ------------------------------------------- Set background and other plot components ----------------------
  fig, axs = plt.subplots(2,2, figsize=(2*width, 2*height), gridspec_kw={"hspace" : 0.3, "wspace" : 0.3})
  fig.subplots_adjust(bottom=0.2, right=0.8)
  title = "Empirical distribution of source rates \n Origin at UTM (East, North) = (%.1f, %.1f)"%(xref, yref)
  fig.suptitle(title, y=0.975)
  # (left, bottom, width, height)
  cbar_ax = fig.add_axes([0.83, 0.15, 0.025, 0.7])
  rect_upper = plt.Rectangle(
      # (lower-left corner), width, height
      (0.05, 0.52), 0.77, 0.38, fill=False, color="k", lw=2,
      zorder=1000, transform=fig.transFigure, figure=fig
  )
  fig.patches.extend([rect_upper])
  rect_lower = plt.Rectangle(
      # (lower-left corner), width, height
      (0.05, 0.13), 0.77, 0.38, fill=False, color="grey", lw=2, ls="--",
      zorder=1000, transform=fig.transFigure, figure=fig
  )
  fig.patches.extend([rect_lower])
  ax = axs[0,1]
  for a in [ax, axs[1,1]]:
    a.pcolormesh(
      xsel,
      ysel,
      np.swapaxes(rgb_msel.T,0,1),
      linewidth=0,
      rasterized=True,
    )

  # scatter plots of source rates and concentration measurements
  for j, (x, marker, color) in enumerate( zip(ind_s, ["^", "o"], ["#ff5433", "#ffba33"]) ):
    for a in [ax, axs[1,1]]:
      imR = a.scatter(
        sourcepos[0].cpu()[x],
        sourcepos[1].cpu()[x],
        s      = s_source,
        marker = marker,
        color  = color,
      )
  # ----------------------------------------------- Load data config ------------------------------------


  # ------------------------------------------------ Load data ----------------------------------------
  legend_elements = []
  for i in range(len(lseeds)):
    # real data log config
    Nseed    = load_data_dict["Nseed"][i]
    M        = load_data_dict["M"][i]
    Nflight  = load_data_dict["Flight"][i]
    Tstop    = load_data_dict["Tstop"][i]
    dt       = load_data_dict["dt"][i]
    ls       = "-"
    col      = "black"
    xtext    = "ytext"
    ytext    = "xtext"

    # load log file
    load_dir  = os.path.join(config.RESULTS_PATH,"uki", subdir_load, "f_%i__seed_%i%s"%(Nflight, Nseed, logdir_suffix))
    fn_suffix = "hyperEM_p_n_seed%i_UKI2_N256_M%i_dt%s_Tstop%i__%s"%(Nseed, M, dt, Tstop, logfile_suffix)
    log       = xr.open_dataset(os.path.join(load_dir, "log_%s.nc"%fn_suffix))

    # instantiate variables
    Tstop_log = log.attrs["stopping_time"]
    assert Tstop == Tstop_log
    N_sc         = log.attrs["Nsource_classes"]
    nsources     = log.attrs["Nsources"]
    Ns_hot       = log.attrs["Nsources_hot"]
    Ns_cold      = log.attrs["Nsources_cold"]
    inds_sources = torch.arange(nsources)
    ind_s        = [inds_sources[:Ns_cold], inds_sources[Ns_cold:] ]
    assert len(ind_s[1]) == Ns_hot
    mconstraints = log.attrs["method_constraints"]
    param_keys   = log.attrs["param_keys"]

    # load multidim data (arrays and tensors)
    noisy_measured_windspeed_nomask = torch.load(os.path.join(load_dir, "noisy_measured_windspeed_nomask.pt"), weights_only=True)
    noisy_measured_winddir          = torch.load(os.path.join(load_dir, "noisy_measured_winddir.pt"),          weights_only=True)
    prior_mean_constrained          = torch.load(os.path.join(load_dir, "prior_mean_constr.pt"),               weights_only=True)
    sourcemask                      = torch.load(os.path.join(load_dir, "sourcemask.pt"),                      weights_only=True)
    constraints_lower               = torch.load(os.path.join(load_dir, "constraints_lower.pt"),               weights_only=True)
    constraints_upper               = torch.load(os.path.join(load_dir, "constraints_upper.pt"),               weights_only=True)
    noisy_measured_conc             = torch.load(os.path.join(load_dir, "meas_real.pt"),                       weights_only=True)
    ema_measurement                 = torch.load(os.path.join(load_dir, "meas_EMA.pt"),                        weights_only=True)
    measpos                         = torch.load(os.path.join(load_dir, "meas_pos.pt"),                        weights_only=True)
    zmeas_wind_all                  = torch.load(os.path.join(load_dir, "zmeas_wind_all.pt"),                  weights_only=True)
    h_ortho_nosel                   = torch.load(os.path.join(load_dir, "h_ortho_nosel.pt"),                   weights_only=True)

    # ------- Construct the constraints -----------------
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

    # get original prior mean
    prior_mean       = torch.load(os.path.join(load_dir, "prior_mean_orig.pt"), weights_only=True)
    prior_covariance = torch.load(os.path.join(load_dir, "prior_cov_orig.pt"),  weights_only=True)

    # load the EM-UKI parameters
    # -> get the last EM iteration index
    i_EM_optim = log_mstep["EM iteration"].max().item()

    # get EM-UKI posterior mean
    theta_est_mean = torch.load(os.path.join(load_dir, "posterior_mean_%i.pt"%(i_EM_optim + 1)), weights_only=True)
    # -> get the constrained mean
    theta_est_mean_constrained = theta_est_mean.clone()
    theta_est_mean_constrained = fconstraints(theta_est_mean[None])
    theta_est_mean_constrained = theta_est_mean_constrained.cpu().flatten()
    # get EM-UKI posterior covariance
    theta_est_cov  = torch.load(os.path.join(load_dir, "posterior_covariance_%i.pt"%(i_EM_optim + 1)), weights_only=True)
    

    # -----------------------------------------------------------   Stop load data ------------------------------------------------------------------
    # plot the estimates for SE source in axs[1,1]
    if load_data_dict["Flight"][i] in [7,]:
      a = axs[1,1]
      bax = axs[1,0]
    # plot the estimates for NW source in ax = axs[0,1]
    elif load_data_dict["Flight"][i] in [11,]:#[6,11,12]:
      a = ax
      bax = axs[0,0]
    else:
      continue
    
    # Prior histograms of constrained parameters
    prior = MultivariateNormal(
      loc               = prior_mean, 
      covariance_matrix = prior_covariance,
    )
    samples_prior = prior.sample([10000])
    samples_prior_constrained = fconstraints(samples_prior)


    # Posterior histograms of constrained parameters
    post_uki = MultivariateNormal(
      loc = theta_est_mean, 
      covariance_matrix = theta_est_cov,
    )
    samples_postuki = post_uki.sample([10000])
    samples_postuki_constrained = fconstraints(samples_postuki)

    # plot the histogram for the sources for the different flights
    # - prior
    bax.hist(samples_prior_constrained[:,0].flatten(), color="black", linestyle=ls, lw=2,bins=30, histtype="step", facecolor=col, density=True)
    bax.hist(samples_prior_constrained[:,1].flatten(), color="grey", linestyle=ls, lw=2, bins=30, histtype="step", facecolor=col, density=True)
    # - EM-UKI posterior
    bax.hist(samples_postuki_constrained[:,0].flatten(), color="#ff5433", linestyle=ls, lw=2, bins=30, histtype="step", facecolor=col, density=True)
    bax.hist(samples_postuki_constrained[:,1].flatten(), color="#ffba33", linestyle=ls, lw=2, bins=30, histtype="step", facecolor=col, density=True)

    # legends and labels historgrams
    bax.set_ylabel("Empirical density")
    bax.set_xlabel("Source rate $[\\mathrm{mg} \\, \\mathrm{s}^{-1}]$")

    # scatter plot of drone transects
    scatC = a.scatter(
      measpos[0].cpu(),
      measpos[1].cpu(),
      s=5,
      c=noisy_measured_conc.flatten(),
      cmap="hot",
      vmin = 1.2, vmax=1.6,
      marker = "s",
      alpha=0.5,
    )
    if not scatC.colorbar:
      fig.colorbar(
        scatC, 
        cax=cbar_ax,
        label="Methane density $[\\mathrm{mg} \\, \\mathrm{m}^{-3}]$", 
      )

    # plot wind direction +- std
    len_arrow = 15
    [a.arrow(
      60, 120,
      len_arrow*np.sin(x.item()),
      len_arrow*np.cos(x.item()),
      width = 2,
      color = z,
    ) for x,z in zip([theta_est_mean_constrained[-2],], [col,])]
    # plot the dissolved methane concentrations
    for a in [ax, axs[1,1]]:
      # configure the plot
      a.set_xlim(0, 200)
      a.set_ylim(0, 200)
      a.set_xlabel("East $[\\mathrm{m}]$")
      a.set_ylabel("North $\\, [\\mathrm{m}]$")

  # add legends for all panels
  legend_elements = [
    Patch(edgecolor="black", facecolor='w', label="F12"),
    Patch(edgecolor="grey", facecolor='w', label="F6", ls="--"),
    Line2D([0], [0], label="Prior pingo", color="black"),
    Line2D([0], [0], label="Post. pingo", color="#ff5433"),
    Line2D([0], [0], label="Prior lake", color="grey"),
    Line2D([0], [0], label="Post. lake", color="#ffba33"),
    Line2D([0], [0], marker='^', color='w', label='Source pingo', markerfacecolor="#ff5433", markersize=15),
    Line2D([0], [0], marker='o', color='w', label="Source lake", markerfacecolor="#ffba33", markersize=15),
    Patch(facecolor='black', label="Wind dir."),
    Line2D([0], [0], marker='s', color='w', label="Meas. conc.", markerfacecolor="grey", markersize=15),
  ]
  axs[1, 0].legend(handles=legend_elements, ncol=len(legend_elements)//2, loc='lower left', bbox_to_anchor=(-0.25, -.57, 1., .102))
  fig.savefig( os.path.join(plot_path, fn_suffix + "_main_results.pdf") )

def convergence_mstep(
  log_mstep : pd.DataFrame = log_mstep
) -> None:
  #fig, axs = plt.subplots(1,3, figsize=(15,5), gridspec_kw={"hspace" : 0.2, "wspace" : 0.4})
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
    #if i != 3:
    axs[i+1].plot(
      psi_constr[:,i],
      color = cols[i],
    )
    # set ylabel
    axs[i+1].set_ylabel("$%s$"%lab_hp_constr[i])
    """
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
    noisy_measured_winddir,
    noisy_measured_windspeed,
    noisy_measured_conc,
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
    fig.savefig(os.path.join(config.PLOT_PATH, "EM_real", "EM_Mstep_nsamples_minusQ_scaling_real_iEM%i.pdf"%(i_EM) ))

def main():
  plot_horview_measurement_and_source_rates()
  #plot_optimisation_path()
  #plot_optimerr()
  #plot_predictions()
  #plot_distribution_matrix()
  #plot_1Dsource_rate_distributions_flight_hor_flight_path_map()
  #convergence_mstep()
  #plot_Q_variance_EM_iter()

if __name__ == "__main__":
  main()
