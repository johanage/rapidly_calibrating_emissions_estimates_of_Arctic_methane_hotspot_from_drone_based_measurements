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
from typing import List

# alg and computational tools import
from constraints import box_constraints, inv_box_constraints
from comptools import Gaussian_Q_joint, inverse_via_cholesky, var_gaussian_mixture
from forward import (
  conversion_concentration_density, 
  ADEstation_zdep_transfields_forward_model,
  G_phi,
  G_Uz,
  G_c,
)
from particle_filter import particle_filter_w_BIS 
import torch_crps

# plotting libs
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm
from matplotlib import colors
from matplotlib import colormaps
from plot_tools import predictors_source_locations
from copy import copy
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
import seaborn as sns

# Helper functions
def parse_float_to_tex(f : float):
  s_1_1ex_split_e = ("%1.1e"%(f) ).split("e")
  factor = s_1_1ex_split_e[0] # string
  exponent = int(s_1_1ex_split_e[1]) # int
  out = "$%s \\times 10^{%i}$"%(factor, exponent)
  return out

def acrpss_decomposed_rolling_average(
  yhat       : torch.tensor, 
  y          : torch.tensor, 
  suffix     : str,
  M_phi      : int,
  M_wind     : int,
  M_conc     : int,
  crps_prior : list = None,
  window_size: int = 1,
) -> dict:
  # rolling average function with window size = window_size
  # -> moving the window 1 step at a time
  f_rolling_average = torch.nn.AvgPool1d(kernel_size=window_size, stride=1)
  if False:
    plt.plot(f_rolling_average(yhat[:,-M_conc:])[0], label="Rolling"); 
    plt.plot(yhat[0, -M_conc:], label="yhat"); 
    plt.plot(y[-M_conc:], label="meas."); 
    plt.legend()
    plt.show()
  
  # compute the mean of the crps of rolling averages
  # -> wind direction
  phi_hat_rollavg = f_rolling_average(yhat[:,:M_phi])
  phi_rollavg     = f_rolling_average(y[:M_phi][None]).flatten()
  crps_winddir    = torch_crps.ensemble.crps_ensemble(phi_hat_rollavg.T, phi_rollavg).mean()

  # -> windspeed
  windspeed_hat_rollavg = f_rolling_average( yhat[:,M_phi:(M_phi + M_wind)] )
  windspeed_rollavg     = f_rolling_average( y[M_phi:(M_phi+M_wind)][None] ).flatten()
  crps_windspeed        = torch_crps.ensemble.crps_ensemble(windspeed_hat_rollavg.T, windspeed_rollavg).mean()

  # -> concentration
  conc_hat_rollavg  = f_rolling_average(yhat[:,-M_conc:])
  conc_rollavg      = f_rolling_average(y[-M_conc:][None]).flatten()
  crps_conc         = torch_crps.ensemble.crps_ensemble(conc_hat_rollavg.T, conc_rollavg).mean()

  if crps_prior is None:
    crps_prior = [crps_winddir.item(), crps_windspeed.item(), crps_conc.item()]
  
  # store the skill scores of mean CRPSs
  crpss_winddir       = 1 - crps_winddir.item()   / crps_prior[0] 
  crpss_windspeed     = 1 - crps_windspeed.item() / crps_prior[1]
  crpss_concentration = 1 - crps_conc.item() / crps_prior[2]
  dict_acrps      = {
    "$\\phi_{%s}$"%suffix          : "%.2f"%crpss_winddir,
    "$U_{%s}$"%suffix              : "%.2f"%crpss_windspeed,
    "$c_{%s}$"%suffix              : "%.2f"%crpss_concentration,
    "$\\mathrm{Tot.}_{%s}$"%suffix : "%.2f"%( (crpss_winddir + crpss_windspeed + crpss_concentration) / 3 ),
  }
  return dict_acrps, [crps_winddir.item(), crps_windspeed.item(), crps_conc.item()]


# ----- load configuration -----
import config  # isort:skip
# ----- global configuration -----
mpl.use("qt5agg")
# set device
device = torch.device("cpu")

# load common configurations
subdir_load = sys.argv[1]
if subdir_load == "synth":
  #lseeds_string = config.lseeds_string_synth_GEM_constrained_kC0_T40_Nem10
  lseeds_string = config.lseeds_string_synth_GEM_constrained_kC0
  #lseeds_string = config.lseeds_string_synth_GEM_constrained_kC0_earlystopping
  
if subdir_load == "real":
  subdir_load = "real"
  #lseeds_string = config.lseeds_string_real_GEM_constrained_kC0_T40_Nem10
  lseeds_string = config.lseeds_string_real_GEM_constrained_kC0
  #lseeds_string = config.lseeds_string_real_GEM_constrained_kC0_earlystopping

# make list of directory content into seeds
lseeds = [int(s.split("seed_")[-1]) for s in lseeds_string.split("\n")[1:-1]]
ntot_flights = len(lseeds)
load_data_dict = {
  "Flight"     : [i for i in range(ntot_flights)],
  "Nseed"      : lseeds,
  "M"          : config.M_all,
  "Tstop"      : [config.Tstop,]      * ntot_flights,
  "dt"         : [config.delta_t,]    * ntot_flights,
  "I1"         : [config.I1,]         * ntot_flights,
  "I2"         : [config.I2,]         * ntot_flights,
  "uki_method" : [config.uki_version] * ntot_flights,
}
load_data_dict = pd.DataFrame(load_data_dict)

# set plot path
plot_path = os.path.join(config.PLOT_PATH, "uki", subdir_load)
if not os.path.exists(plot_path):
  os.mkdir(plot_path)

# real data log config
logdir_suffix = ""
logfile_suffix = "multisource"

# load log file
load_dir  = os.path.join(config.RESULTS_PATH,"uki", subdir_load)

# Forward model for the wind direction
G_phi = partial(
  G_phi,
  fconstraints = lambda x : x,
)

# Forward model for the vertical wind profile
G_Uz = partial(
  G_Uz,
  fconstraints = lambda x : x,
)

# Forward model for atmospheric concentration
G_c = partial(
  G_c,
  fconstraints = lambda x : x,
  device       = device,
)

def make_table_source_rates():
  # The relevant areas to compute the absolute methane emissions from the pingo and lake
  A_tile  = 0.7  # m^2
  rates_ch4_df = pd.DataFrame()
  # Up-/downwind from sources
  updownwind_lake  = {
    0 : "down", 
    1 : "up",
    2 : "down",
    3 : "down",
    4 : "down",
    5 : "up",
    6 : "down",
    7 : "down",
    8 : "down",
    9 : "down",
    10 : "down",
    11 : "down",
    12 : "down",
  }
  updownwind_pingo = {
    0 : "down",
    1 : "up",
    2 : "down",
    3 : "up",
    4 : "up",
    5 : "down",
    6 : "down",
    7 : "down",
    8 : "down",
    9 : "up",
    10 : "up",
    11 : "up",
    12 : "up",
  }
  # particles to sample from to compute the objectives and evaluation metrics
  N_particles         = 1000
  # ------------------------------------------------ Load data and compute log probabilities ----------------------------------------
  for i in range(len(lseeds)):
    # real data log config
    Nseed    = load_data_dict["Nseed"][i]
    M        = load_data_dict["M"][i]
    Nflight  = load_data_dict["Flight"][i]
    Tstop    = load_data_dict["Tstop"][i]
    dt       = load_data_dict["dt"][i]
    uki_method = load_data_dict["uki_method"][i]

    # load log file
    load_dir  = os.path.join(config.RESULTS_PATH,"uki", subdir_load, "f_%i__seed_%i%s"%(Nflight, Nseed, logdir_suffix))
    if subdir_load == "real":
      fn_suffix = "hyperEM_p_n_seed%i_%s_N256_M%i_dt%s_Tstop%i__%s"%(Nseed, uki_method, M, dt, Tstop, logfile_suffix)
    if subdir_load == "synth":
      fn_suffix = "hyperEM_p_n_seed%i_%s_N256_M%i_dt%s_Tstop%i_%s"%(Nseed, uki_method, M, dt, Tstop, logfile_suffix)
      theta_sol = torch.load(os.path.join(load_dir, "theta_sol.pt"), weights_only=True)
      
    # open UKI log
    log       = xr.open_dataset(os.path.join(load_dir, "log_%s.nc"%fn_suffix))
    log_mstep = pd.read_pickle(os.path.join(load_dir, "log_mstep_%s.pkl"%fn_suffix))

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

    # load prior mean constrained tensor
    prior_mean_orig           = torch.load(os.path.join(load_dir, "prior_mean_orig.pt"), weights_only=True)
    prior_cov_orig            = torch.load(os.path.join(load_dir, "prior_cov_orig.pt"),  weights_only=True)
    cov_meas_prior_joint_orig = torch.load(os.path.join(load_dir, "cov_meas_orig.pt"),   weights_only=True)

    # load multidim data (arrays and tensors)
    constraints_lower = torch.load(os.path.join(load_dir, "constraints_lower.pt"), weights_only=True)
    constraints_upper = torch.load(os.path.join(load_dir, "constraints_upper.pt"), weights_only=True)

    # ------- Construct the constraints -----------------
    fconstraints = partial(
      box_constraints,
      method = mconstraints,
      tmin   = constraints_lower,
      tmax   = constraints_upper,
    )
    if subdir_load == "synth":
      theta_sol_constr = fconstraints(theta_sol.flatten()[None]).flatten()
      print("Solution theta synthetic case: ",  theta_sol_constr)
      print("Solution lake source rate [gh^(-1)]: ", 3.6 * Ns_hot * theta_sol_constr[1]) 
      print("Solution pingo source rate [gh^(-1)]: ", 3.6 * Ns_cold * theta_sol_constr[0]) 

    finv_constraints = partial(
      inv_box_constraints,
      method = mconstraints,
      tmin   = constraints_lower,
      tmax   = constraints_upper,
    )

    # Load unconstrained and cosntrained theta and std_theta from prior and posterior 
    log = log.to_dataframe()
    # add EM iteration to the log
    log["i_EM"] = np.arange(len(log.index)//(Tstop+1) ).repeat(Tstop+1)
    log["step"] = log["step"].astype(int)

    # get the hyperparameters that correspond to the minimised negative type-II MAP objective 
    i_EM_optim = log_mstep["EM iteration"].max().item() 
    
    # get prior, UKI posterior, EM-UKI posterior
    post_GEMUKI_mean = torch.load(os.path.join(load_dir,"posterior_mean_%i.pt"%(1 + i_EM_optim) ), weights_only=True)
    post_GEMUKI_covariance = torch.load(os.path.join(load_dir,"posterior_covariance_%i.pt"%(1 + i_EM_optim) ), weights_only=True)
    # Enforce pos. def. for sampling of MV-Gaussian using product of Chol decomp is used rather than C
    L = torch.linalg.cholesky(post_GEMUKI_covariance)
    post_GEMUKI_covariance_posdef = L@L.T
    post_GEMUKI = MultivariateNormal(
      loc               = post_GEMUKI_mean.flatten(),
      covariance_matrix = post_GEMUKI_covariance_posdef,
    )
    samples_post_GEMUKI = post_GEMUKI.sample([N_particles])
    # constrain samples
    samples_post_GEMUKI_constrained = fconstraints(samples_post_GEMUKI)
   
    # --------- compute the methane emissions from the lake ------------
    theta_constr_q0_5 = samples_post_GEMUKI_constrained.quantile(0.5, dim=0)
    theta_constr_q0_25 = samples_post_GEMUKI_constrained.quantile(0.25, dim=0)
    theta_constr_q0_75 = samples_post_GEMUKI_constrained.quantile(0.75, dim=0)
    # total emission lake : 1e-6 kg s^-1 = mg s^-1 = 3.6 g h^-1
    rate_ch4_lake_tiles_low  = 3.6 * theta_constr_q0_25[1] * int(Ns_hot)
    rate_ch4_lake_tiles      = 3.6 * theta_constr_q0_5[1]  * int(Ns_hot)
    rate_ch4_lake_tiles_high = 3.6 * theta_constr_q0_75[1] * int(Ns_hot)
    dRlake_tiles_high        = (rate_ch4_lake_tiles - rate_ch4_lake_tiles_high).abs()
    dRlake_tiles_low         = (rate_ch4_lake_tiles - rate_ch4_lake_tiles_low).abs()
    
    # flux lake : g m^-2 h^-1
    Fch4_lake_low   =  3.6 *theta_constr_q0_25[1]/ A_tile
    Fch4_lake       =  3.6 *theta_constr_q0_5[1]/  A_tile 
    Fch4_lake_high  =  3.6 *theta_constr_q0_75[1]/ A_tile
    dFch4_lake_high = (Fch4_lake_high - Fch4_lake).abs()
    dFch4_lake_low  = (Fch4_lake_low - Fch4_lake).abs()

    
    # --------- compute the methane emissions from the pingo ----------
    rate_ch4_pingo_tiles_low  = 3.6 * theta_constr_q0_25[0] * int(Ns_cold)
    rate_ch4_pingo_tiles      = 3.6 * theta_constr_q0_5[0]  * int(Ns_cold)
    rate_ch4_pingo_tiles_high = 3.6 * theta_constr_q0_75[0] * int(Ns_cold)
    dRpingo_tiles_high        = (rate_ch4_pingo_tiles_high - rate_ch4_pingo_tiles).abs()
    dRpingo_tiles_low         = (rate_ch4_pingo_tiles_low  - rate_ch4_pingo_tiles).abs()

    # flux pingo : g m^-2 h^-1
    Fch4_pingo_low   =  3.6 * theta_constr_q0_25[0]/ A_tile
    Fch4_pingo       =  3.6 * theta_constr_q0_5[0]/ A_tile 
    Fch4_pingo_high  =  3.6 * theta_constr_q0_75[0]/ A_tile
    dFch4_pingo_high = (Fch4_pingo_high - Fch4_pingo).abs()
    dFch4_pingo_low  = (Fch4_pingo_low - Fch4_pingo).abs()
    
    # make latex table from pandas dataframe
    rates_ch4_dict = {
      "Flight" : [Nflight+1,],
      "$F_{L} \\, [\\mathrm{g}\\, \\mathrm{m}^{-2} \\, \\mathrm{h}^{-1}]$"  : ["$%.1f \\, (%.1f,%.1f)$"%(Fch4_lake, Fch4_lake_low, Fch4_lake_high) ],
      "$R_L \\,[\\mathrm{g} \\, \\mathrm{h}^{-1}]$"                         : ["$%.1f \\, (%.1f,%.1f)$"%(rate_ch4_lake_tiles.item(), rate_ch4_lake_tiles_low.item(), rate_ch4_lake_tiles_high.item())],
      "$F_{P} \\, [\\mathrm{g}\\, \\mathrm{m}^{-2} \\, \\mathrm{h}^{-1}]$"  : ["$%.1f \\, (%.1f,%.1f)$"%(Fch4_pingo, Fch4_pingo_low, Fch4_pingo_high)],
      "$R_P \\,[\\mathrm{g} \\, \\mathrm{h}^{-1}]$"                         : ["$%.1f \\, (%.1f,%.1f)$"%(rate_ch4_pingo_tiles.item(), rate_ch4_pingo_tiles_low.item(), rate_ch4_pingo_tiles_high.item())],
      "L/P up-/downwind"  : "%s/%s"%(updownwind_lake[Nflight], updownwind_pingo[Nflight]),
    }
    rates_ch4_df = pd.concat([rates_ch4_df, pd.DataFrame(rates_ch4_dict, index=[0])], ignore_index=True, sort=False)

  # make caption 
  caption = "Methane emissions and flux estimates for the lake an the pingo inferred from measurements taken during each flight. The uncertainties of these estimates are given by $\\tilde{\\boldsymbol{\\theta}}_{q_{0.5}} (+ |\\tilde{\\boldsymbol{\\theta}}_{q_{0.75}} - \\tilde{\\boldsymbol{\\theta}}_{q_{0.5}}|, - |\\tilde{\\boldsymbol{\\theta}}_{q_{0.5}} - \\tilde{\\boldsymbol{\\theta}}_{q_{0.25}}|)$ as the approximate posterior of the constrained parameters is not symmetric. The last column distinguishes between flights where measurement were taken up- or downwind with respect the lake (L) and pingo (P)."
  if subdir_load == "synth":
    # compute the true emission rates and fluxes
    # - lake
    rate_ch4_lake_true  = 3.6 * theta_sol_constr[1].item() * int(Ns_hot)
    flux_ch4_lake_true  = 3.6 * theta_sol_constr[1].item() / A_tile
    # - pingo
    rate_ch4_pingo_true = 3.6 * theta_sol_constr[0].item() * int(Ns_cold)
    flux_ch4_pingo_true  = 3.6 * theta_sol_constr[0].item() / A_tile
    
    # update the caption to inform on the true source rates and fluxes
    caption = caption + " The true source rate for the lake $R_L^\\mathrm{true} = %.1f \\, [\\mathrm{g} \\, \\mathrm{h}^{-1}]$ and the pingo $R_P^\\mathrm{true} = %.1f \\, [\\mathrm{g} \\, \\mathrm{h}^{-1}]$, and the true lake and pingo flux $F_L^\\mathrm{true} = %.1f \\, [\\mathrm{g} \\, \\mathrm{h}^{-1}]$ and $F_P^\\mathrm{true} %.1f \\, [\\mathrm{g} \\, \\mathrm{h}^{-1}]$."%(rate_ch4_pingo_true, rate_ch4_lake_true, flux_ch4_lake_true, flux_ch4_pingo_true)

    # make label
    tab_label = "tab:final_methane emissions_synth"

  if subdir_load == "real":
    # make label
    tab_label = "tab:final_methane emissions_real"

  #... and store as latex code
  latex_code = rates_ch4_df.set_index("Flight").to_latex(
    index=True, # Do not include DataFrame index in LaTeX table
    caption=caption,
    label=tab_label,
    position="H",
    column_format="c"*len(list(rates_ch4_dict.keys())), # LaTeX column format (left, center, right)
  )

  # You can save it to a .tex file
  with open(os.path.join(plot_path, "final_emission_estimates_table_%s.tex"%(subdir_load)), "w") as f:
    f.write(latex_code)

def crps_typeIIMAP_table(subdir = subdir_load):
  # init dataframe for storing table
  metrics_df = pd.DataFrame()
  # particles used in sampling
  N_particles = 1000

  # ------------------------------------------------ Load data and compute log probabilities ----------------------------------------
  for i in range(len(lseeds)):
    # real data log config
    Nseed    = load_data_dict["Nseed"][i]
    M        = load_data_dict["M"][i]
    Nflight  = load_data_dict["Flight"][i]
    Tstop    = load_data_dict["Tstop"][i]
    dt       = load_data_dict["dt"][i]
    uki_method = load_data_dict["uki_method"][i]

    # load log file
    load_dir  = os.path.join(config.RESULTS_PATH,"uki", subdir, "f_%i__seed_%i%s"%(Nflight, Nseed, logdir_suffix))
    if subdir_load == "real":
      fn_suffix = "hyperEM_p_n_seed%i_%s_N256_M%i_dt%s_Tstop%i__%s"%(Nseed, uki_method, M, dt, Tstop, logfile_suffix)
    if subdir_load == "synth":
      fn_suffix = "hyperEM_p_n_seed%i_%s_N256_M%i_dt%s_Tstop%i_%s"%(Nseed, uki_method, M, dt, Tstop, logfile_suffix)

    log       = xr.open_dataset(os.path.join(load_dir, "log_%s.nc"%fn_suffix))
    log_mstep = pd.read_pickle(os.path.join(load_dir, "log_mstep_%s.pkl"%fn_suffix))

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

    # load prior mean constrained tensor
    prior_mean_orig           = torch.load(os.path.join(load_dir, "prior_mean_orig.pt"), weights_only=True)
    prior_cov_orig            = torch.load(os.path.join(load_dir, "prior_cov_orig.pt"),  weights_only=True)
    cov_meas_prior_joint_orig = torch.load(os.path.join(load_dir, "cov_meas_orig.pt"),   weights_only=True)

    # coordinate measurements
    zmeas_wind_all = torch.load(os.path.join(load_dir, "zmeas_wind_all.pt"),   weights_only=True)
    measpos        = torch.load(os.path.join(load_dir, "meas_pos.pt"), weights_only=True)
    h_ortho_nosel  = torch.load(os.path.join(load_dir, "h_ortho_nosel.pt"), weights_only=True)
    
    # read measurements
    if subdir_load == "real":
      noisy_measured_concentration    = torch.load(os.path.join(load_dir, "meas_real.pt"),                       weights_only=True)
      noisy_measured_windspeed_nomask = torch.load(os.path.join(load_dir, "noisy_measured_windspeed_nomask.pt"), weights_only=True)
      noisy_measured_winddir          = torch.load(os.path.join(load_dir, "noisy_measured_winddir.pt"),          weights_only=True)

    if subdir_load == "synth":
      noisy_measured_concentration    = torch.load(os.path.join(load_dir, "noisy_measurement_synth.pt"),        weights_only=True)
      noisy_measured_windspeed_nomask = torch.load(os.path.join(load_dir, "noisy_measured_windspeed_synth.pt"), weights_only=True)
      noisy_measured_winddir          = torch.load(os.path.join(load_dir, "noisy_measured_winddir_synth.pt"),   weights_only=True)
    
    # surface data and source positions
    sourcemask = torch.load(os.path.join(load_dir,"sourcemask.pt"),        weights_only=True)
    surface    = torch.load(os.path.join(config.DATA_PATH, "surface_N256_xref_517023_yref_8685187.pt"), weights_only=True)
    sourcepos  = surface[:,sourcemask.ravel()]

    # joint measurements
    y_joint = torch.concat([
      # wind direction
      noisy_measured_winddir, 
      # wind speed
      noisy_measured_windspeed_nomask[~noisy_measured_windspeed_nomask.isnan()], 
      # concentration
      noisy_measured_concentration,
    ], dim=0)
    M_phi  = len(noisy_measured_winddir.flatten())
    M_wind = len(noisy_measured_windspeed_nomask[~noisy_measured_windspeed_nomask.isnan()].flatten())
    M_conc = len(noisy_measured_concentration.flatten())

    # Make the joint forward operator
    def forward_operator_joint(theta):
      # get the number of wind direction measurements
      Mphi               = len(noisy_measured_winddir.flatten())
      Gout_winddir       = partial(G_phi, Mphi=Mphi)(theta)
      Gout_windspeed     = partial(G_Uz, z = zmeas_wind_all)(theta)
      Gout_concentration = partial(G_c, measpos = measpos, sourcepos=sourcepos, ind_s=ind_s)(theta)
      return torch.concat([Gout_winddir, Gout_windspeed, Gout_concentration], dim=1)

    # load multidim data (arrays and tensors)
    constraints_lower = torch.load(os.path.join(load_dir, "constraints_lower.pt"), weights_only=True)
    constraints_upper = torch.load(os.path.join(load_dir, "constraints_upper.pt"), weights_only=True)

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

    # box-constraints with scale to determine shape of resulting distribution
    constraints_lower_psi = torch.load(os.path.join(load_dir, "constraints_lower_psi.pt"), weights_only=True) 
    constraints_upper_psi = torch.load(os.path.join(load_dir, "constraints_upper_psi.pt"), weights_only=True)
    # Define constraints functions using only theta as args
    mconstraints = "logit"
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

    # Load unconstrained and cosntrained theta and std_theta from prior and posterior 
    log = log.to_dataframe()
    # add EM iteration to the log, repeat Tstop + 1 to include the appended prior each EM-iteration
    log["i_EM"] = np.arange( (len(log.index) - len(log.index)%(Tstop+1))//(Tstop+1) ).repeat(Tstop+1)
    N_EM        = int(log["i_EM"].max())
    log["step"] = np.tile(np.concat([np.array([0]), np.arange(Tstop)]), N_EM+1)

    # Compute the updatet measurement error covariance matrix from the hyperparamters for the respective EM-iteration
    # get the hyperprior mean, aka Psi_0
    prior_mean_psi      = torch.load(os.path.join(load_dir, "prior_mean_psi.pt"),      weights_only=True)
    prior_cov_psi       = torch.load(os.path.join(load_dir, "prior_cov_psi.pt"),       weights_only=True)
    prior_precision_psi = torch.load(os.path.join(load_dir, "prior_precision_psi.pt"), weights_only=True)

    # get the type-II MAP hyperparameters
    key_psi = log_mstep["M-step iteration"] == log_mstep["M-step iteration"].max()
    psi = torch.tensor(log_mstep[key_psi][[x for x in log_mstep.keys() if x[:4] == "Psi_"]].values)
    
    # get the hyperparameters that correspond to the minimised negative type-II MAP objective
    i_EM_optim = log_mstep["EM iteration"].max().item()
    psi_optim  = psi[-1]
    # scale parameter measurement error covariance matrix 
    k_Sigma_optim  = fconstraints_psi(psi_optim)[1]
    # update joint covariance matrix wrt. inferred scale parameter
    cov_meas_joint_GEMUKI = cov_meas_prior_joint_orig * k_Sigma_optim
    
    # get prior, UKI posterior, EM-UKI posterior
    # - prior
    prior_mean       = torch.load(os.path.join(load_dir, "prior_mean_orig.pt"), weights_only=True)
    prior_covariance = torch.load(os.path.join(load_dir, "prior_cov_orig.pt"),  weights_only=True)
    prior_distribution = MultivariateNormal(
      loc               = prior_mean.flatten(),
      covariance_matrix = prior_covariance,
    )
    samples_prior = prior_distribution.sample([N_particles])
    pdf_meas_joint_prior = MultivariateNormal(
      loc               = cov_meas_prior_joint_orig.diag() * 0,
      covariance_matrix = cov_meas_prior_joint_orig,
    )
    samples_prior_constr = fconstraints(samples_prior)
    yhat_prior = forward_operator_joint(samples_prior_constr) + pdf_meas_joint_prior.sample([N_particles])

    # - UKI
    theta_est_mean_uki  = torch.load(os.path.join(load_dir,"posterior_mean_0.pt"), weights_only=True)
    post_uki_covariance = torch.load(os.path.join(load_dir,"posterior_covariance_0.pt"), weights_only=True)
    L_uki               = torch.linalg.cholesky(post_uki_covariance)
    post_uki_covariance_posdef = L_uki @ L_uki.T
    post_uki = MultivariateNormal(
      loc               = theta_est_mean_uki.flatten(),
      covariance_matrix = post_uki_covariance_posdef,
    )
 
    samples_post_uki   = post_uki.sample([N_particles])
    pdf_meas_joint_uki = MultivariateNormal(
      loc               = cov_meas_prior_joint_orig.diag() * 0,
      covariance_matrix = cov_meas_prior_joint_orig,
    )
    samples_post_uki_constr = fconstraints(samples_post_uki)
    yhat_uki = forward_operator_joint(samples_post_uki_constr) + pdf_meas_joint_uki.sample([N_particles])

    # - GEM-UKI
    post_GEMUKI_mean       = torch.load(os.path.join(load_dir,"posterior_mean_%i.pt"%(1 + i_EM_optim) ), weights_only=True)
    post_GEMUKI_covariance = torch.load(os.path.join(load_dir,"posterior_covariance_%i.pt"%(1 + i_EM_optim) ), weights_only=True)
    # Enforce pos. def. for sampling of MV-Gaussian using product of Chol decomp is used rather than C
    L = torch.linalg.cholesky(post_GEMUKI_covariance)
    post_GEMUKI_covariance_posdef = L@L.T

    post_GEMUKI = MultivariateNormal(
      loc               = post_GEMUKI_mean.flatten(),
      covariance_matrix = post_GEMUKI_covariance_posdef,
    )
    samples_post_GEMUKI             = post_GEMUKI.sample([N_particles])
    # get pdf measurement type-II map measurement noise
    pdf_meas_joint_GEMUKI = MultivariateNormal(
      loc               = cov_meas_joint_GEMUKI.diag() * 0,
      covariance_matrix = cov_meas_joint_GEMUKI,
    )
    samples_post_GEMUKI_constr = fconstraints(samples_post_GEMUKI)
    yhat_GEMUKI = forward_operator_joint(samples_post_GEMUKI_constr) + pdf_meas_joint_GEMUKI.sample([N_particles])
    # compute crps estimates
    # - prior
    dict_acrps_prior, crps_dec_prior = acrpss_decomposed_rolling_average(yhat_prior, y_joint, "prior", M_phi, M_wind, M_conc)
    # - uki
    dict_acrps_uki, crps_dec_uki     = acrpss_decomposed_rolling_average(yhat_uki, y_joint, "0", M_phi, M_wind, M_conc, crps_dec_prior)
    # - emuki
    dict_acrps_emuki, crps_dec_emuki = acrpss_decomposed_rolling_average(yhat_GEMUKI, y_joint, "N_\\mathrm{EM}", M_phi, M_wind, M_conc, crps_dec_prior)

    # compute type-II MAP estimates
    # make a function that only takes in the new Psi and Psi' through the samples of theta from post_UKI
    P_meas_prior = inverse_via_cholesky(cov_meas_prior_joint_orig).to(torch.float)
    P_priorcov   = inverse_via_cholesky(prior_cov_orig).to(torch.float)
    l_map2 = partial(
      Gaussian_Q_joint,
      y                = y_joint,
      forward_op       = forward_operator_joint,
      prior_mean       = prior_mean.flatten(),
      Sigma_0          = prior_cov_orig,
      Sigma_0_inv      = P_priorcov,
      Sigma_eta        = cov_meas_prior_joint_orig,
      Sigma_eta_inv    = P_meas_prior,
      fconstraints_psi = fconstraints_psi,
      device           = device,
    )

    # - prior
    l_map2_prior = l_map2(
      theta_sampled = samples_prior_constr,
      Psi           = prior_mean_psi.flatten(),
    )
    # - uki
    l_map2_post_uki = l_map2(
      theta_sampled = samples_post_uki_constr,
      Psi           = prior_mean_psi.flatten(),
    )
    # - emuki
    l_map2_post_emuki = l_map2(
      theta_sampled = samples_post_GEMUKI_constr.to(torch.float),
      Psi           = psi_optim.flatten().to(torch.float),
    )

    # make latex table from pandas dataframe
    metrics_dict = {
      "F#"                                              : [Nflight+1,],
      "$\\ell(p_0, \\boldsymbol{\\psi}_0)$"             : [parse_float_to_tex( l_map2_prior.item() )],
      "$\\ell(q_1, \\boldsymbol{\\psi}_0)$"               : [parse_float_to_tex( l_map2_post_uki.item() )],
      "$\\ell(q_{N_\\mathrm{EM}}, \\boldsymbol{\\psi}_{N_\\mathrm{EM}})$" : [parse_float_to_tex( l_map2_post_emuki.item() )],
    }
    #metrics_dict.update(dict_acrps_prior)
    metrics_dict.update(dict_acrps_uki)
    metrics_dict.update(dict_acrps_emuki)
    metrics_df = pd.concat([metrics_df, pd.DataFrame(metrics_dict, index=[0])], ignore_index=True, sort=False)

  # make caption and store as latex code
  metrics_df = metrics_df.set_index("F#")
  ncols_df = metrics_df.shape[-1]
  metrics_df.columns = [
    ["Neg. type-II MAP objective",]*3 + ["CRPSS",]*8, 
    ["Prior", "UKI", "GEM-UKI"] + ["UKI",]*4 + ["GEM-UKI",]*4,
    metrics_df.columns,
  ] 
  
  # make caption
  if subdir_load == "real":
    caption = "\\textbf{Evaluation metric and scores for real cases}. The negative type-II MAP objective $\\ell(q, \\boldsymbol{\\psi})$ for sampling distribution $q$ and hyperparameters $\\bpsi$, and the skill score of the mean continuous ranked probability score (CRPSS) for the rolling average of all flights comparing prior, UKI- and EM-UKI posterior scores for each modality separately and for all modalities combined (Tot.). The window size was set to 10."
    label_tex = "tab:crpss_typeiimap_real"
  if subdir_load == "synth":
    caption = "\\textbf{Evaluation metric and scores for synthetic cases}. The negative type-II MAP objective $\\ell(q, \\boldsymbol{\\psi})$ for sampling distribution $q$ and hyperparameters $\\bpsi$, and the skill score of the mean continuous ranked probability score (CRPSS) for the rolling average of all flights comparing prior, UKI- and GEM-UKI posterior scores for each modality separately and all modalities combined (Tot.). The window size was set to 10."
    label_tex = "tab:crpss_typeiimap_synth"

  # write df to latex code
  latex_code = metrics_df.to_latex(
    index=True, # Do not include DataFrame index in LaTeX table
    caption=caption,
    label=label_tex,
    position="H",
    column_format="c"*len(list(metrics_dict.keys())), # LaTeX column format (left, center, right)
    multicolumn = True,
    multicolumn_format = "c",
  )

  # You can save it to a .tex file
  with open(os.path.join(plot_path, f"crps_typeIIMAP_table_{subdir_load}.tex"), "w") as f:
    f.write(latex_code)

def main():
  make_table_source_rates()
  crps_typeIIMAP_table()

if __name__ == "__main__":
  main()
