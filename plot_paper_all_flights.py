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
from comptools import var_gaussian_mixture
from forward import conversion_concentration_density, ADEstation_zdep_transfields_forward_model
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
from matplotlib.ticker import LinearLocator

# ----- load configuration -----
import config  # isort:skip
# ----- global configuration -----
mpl.use("qt5agg")
plt.style.use(["science", "grid"])
# set font
mpl.rcParams['font.family']        = "sans-serif"
mpl.rcParams['font.size']          = 18
plt.rcParams['mathtext.fontset']   = "cm"


# try to configure figure measures s.t. figure font match the latex font size
textwidth_pt = 503.61377
textwidth    = textwidth_pt / 72.27
aspect_ratio = 6/8
scale        = 1.0
width        = textwidth * scale
height       = width * aspect_ratio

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
xlim = [-60, 200]
ylim = [-20, 230]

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
pressure, measurement_real, measurement_real_ppm, northing, easting, h_ortho, u, v, w = (torch.tensor([], dtype=torch.float),)*9
len_file = []
Nmeas_file = []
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
  measurement_real_ppm = torch.concat(
    [measurement_real_ppm, meas_ppm],
    dim = 0,
  )
  pressure_atmos = torch.load(os.path.join(path, fn_pressure), weights_only=True)
  pressure       = torch.concat(
    [pressure, pressure_atmos],
    dim = 0,
  )
  temperature    = torch.load(os.path.join(path, fn_temp), weights_only=True)
  meas_density   = conversion_concentration_density(
    concentration = meas_ppm,
    pressure      = pressure_atmos,
    temperature   = temperature,
  )
  # concat the density measurements to the measurment_real tensor used later as observations in inference
  measurement_real = torch.concat(
    [measurement_real, meas_density],
    dim = 0,
  )
  len_file.append(len(measurement_real))
  Nmeas_file.append(len(meas_density))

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
  

  # Plot each flight timeseries that is used in the inversion
  plot_timeseries_dronedata = False
  if plot_timeseries_dronedata:
    fig = plt.figure(figsize=(width, height))
    ax11 = fig.add_subplot(221, projection="3d")
    ax11.view_init(azim=45)
    ax11.set_xlabel("x [m]"); ax11.set_ylabel("y [m]"); ax11.set_zlabel("z [m]");
    zmax = 50 #h_ortho[~h_ortho.isnan()].max().item()
    ax11.set_zlim(0,zmax)
    ax11.quiver(
      200, 120, zmax,
      0, 100, 0,
      color="red",
      arrow_length_ratio=0.2,
    )
    ax11.text(300, 80, zmax,"N", color='red', fontsize=18)
    Cscatter = ax11.scatter(
      easting,
      northing,
      h_ortho,
      c=measurement_real_ppm,
    )
    cbar = plt.colorbar(Cscatter, ax=ax11, shrink=0.6)
    cbar.set_label("$c_\\mathrm{CH4}$ [ppm]")
    ax12 = fig.add_subplot(222)
    ax12.set_ylabel("$T [C^\\circ]$")
    ax12.yaxis.set_label_position("right")
    ax12.yaxis.tick_right()
    ax12.plot(temperature)
    ax21 = fig.add_subplot(223)
    ax21.set_ylabel("$p$ [mbar]")
    ax21.plot(pressure)
    ax22 = fig.add_subplot(224)
    ax22.set_ylabel("Wind component [m/s]")
    ax22.yaxis.set_label_position("right")
    ax22.yaxis.tick_right()
    [ax22.plot(x, label=l) for x,l in zip( (uflight, vflight, wflight), ("u","v","w") )]
    ax22.legend()
    [ax.set_xlabel("Time from takeoff [s]") for ax in (ax12, ax21, ax22)]
    fig.tight_layout()
    fig.savefig(os.path.join(config.PLOT_PATH, "timeseries", "flight_%i.pdf"%ifile ), dpi=90)
    plt.show()

# add zero to len_file
len_file = [0,] + len_file

# plot timeseries of all flights using the closed-path gas analyser
df_datetime = pd.read_csv(os.path.join(config.DATA_PATH, "datetime_all_flights.csv") )
df_datetime_nonan = df_datetime[~df_datetime["datetime"].isna()]
# get start date and time in str
datetime_start = [df_datetime_nonan[df_datetime_nonan["flight"] == i]["datetime"].iloc[0] for i in range(len(Nmeas_file))]
datetime_flights = pd.concat([pd.date_range(datetime_start[i], periods=Nmeas_file[i], freq="1s").to_series() for i in range(len(Nmeas_file))])
inds_time = torch.arange(len(measurement_real))

# Rough wind direction for all flights
winddir_rough     = {0 : "W", 1 : "NW", 2 : "NW", 3 : "NW", 4 : "NW", 5 : "SE", 6 : "SE", 7 : "SE", 8 : "SE", 9 : "NW", 10 : "NW", 11 : "NW", 12 : "NW"}
# I : horizontal lawnmower, II : vertical lawnmower, III: random sampling, IV : vertical profile
sampling_strategy = {0 : "I+IV", 1 : "I", 2 : "I", 3 : "III", 4 : "IV", 5 : "III", 6 : "III", 7 : "I", 8 : "I", 9 : "I", 10 : "I", 11 : "II", 12 : "II"}

def plot_concentration_ts_grid(width=width, height=height):
  fig, ax1 = plt.subplots(7,2,figsize=(1.75*width, 4 * height),)
  [plt.delaxes(a) for a in ax1.flatten()[[-1]] ]
  [a.grid(False) for a in ax1.flatten()]
  ax2 = np.array([a.twinx() for a in ax1.flatten()[:-1]])  # instantiate a second Axes that shares the same x-axis
  [a.grid(False) for a in ax2]

  # plot dry air mixing ratio
  [ax1.flatten()[i].plot(
    inds_time[len_file[i]:len_file[i+1]], 
    measurement_real_ppm[len_file[i]:len_file[i+1]], 
    color="blue"
  ) for i in range(len(len_file)-1)]
  fig.supylabel("Methane concentration \\, $[\\mathrm{ppm}]$", color="blue", x=0.04, fontsize=22)

  # plot methane density
  [ax2.flatten()[i].plot(
    inds_time[len_file[i]:len_file[i+1]], 
    measurement_real[len_file[i]:len_file[i+1]], 
    color="red"
  ) for i in range(len(len_file)-1)]

  # set xticks and -labels at start and end of time series
  for i in range(len(len_file)-1):
    ax1.flatten()[i].set_xticks(
      inds_time[len_file[i]:len_file[i+1]][[0,-1]], 
      datetime_flights[len_file[i]:len_file[i+1]].dt.strftime('%m/%d %H:%M').iloc[[0,-1]], 
      rotation=0, 
    )

  
  [ax1.flatten()[i].set_title(f"F{i+1} $\\phi = {winddir_rough[i]}$ FP : {sampling_strategy[i]}") for i in range(len(len_file)-1)]
  # Set ylabel twinplot
  fig.text(0.96, 0.5,
    "Methane density \\, $[\\mathrm{mg} \\, \\mathrm{m}^{-3}]$", 
    color="red",
    va='center', ha='center', rotation='vertical', fontsize=22,
  )
  fig.subplots_adjust(hspace = 0.4, wspace = 0.5, left=0.1)
  fig.savefig(os.path.join(config.PLOT_PATH, "concentration_measurements_all_flights_grid.pdf"))

def plot_flightpattern():
  print(len_file)
  fig, axs = plt.subplots(2,4, figsize=(1.5*width, height))
  fig.supxlabel("$x \\, [\\mathrm{m}]$", y=0.05)
  [ax.tick_params(axis="x", labelbottom=False) for ax in axs[0]]
  axs[0,0].set_ylabel("$y\\, [\\mathrm{m}]$")
  axs[1,0].set_ylabel("$z\\, [\\mathrm{m}]$")
  axtitles = (
    "Horizontal transects \n (F8)", 
    "Vertical transects \n (F12)", 
    "Random sampling \n (F7)", 
    "Vertical profile \n (F5)",
  )
  
  # for common colorbar
  norm = colors.Normalize(
    vmin = 1.95,  
    vmax = 2.3, 
  )
  for i, iflight in enumerate( (7, 11, 6, 4) ):
    mindices = np.arange(len_file[iflight+1]-len_file[iflight])
    axs[0, i].set_title(axtitles[i], fontsize=18)
    axs[0, i].scatter(
      easting[len_file[iflight]:len_file[iflight+1]],
      northing[len_file[iflight]:len_file[iflight+1]],
      c    = measurement_real_ppm[len_file[iflight]:len_file[iflight+1]],
      cmap = "viridis",
      norm = norm,
    )
    splot = axs[1,i].scatter(
      easting[len_file[iflight]:len_file[iflight+1]],
      h_ortho[len_file[iflight]:len_file[iflight+1]],
      c    = measurement_real_ppm[len_file[iflight]:len_file[iflight+1]],
      cmap = "viridis",
      norm = norm,
    )
    if iflight == 4:
      axs[0,i].set_ylim(40, 50)
      axs[0,i].set_xlim(128.5, 130)
      axs[1,i].set_xlim(128.5, 130)

  fig.tight_layout()
  cbar = fig.colorbar(splot, ax=axs, orientation="vertical", fraction=.1, label="Concentration \\, $[\\mathrm{ppm}]$")
  fig.savefig(os.path.join(config.PLOT_PATH, "flight_patterns.pdf"), dpi=90)

def main():
  plot_concentration_ts_grid()
  #plot_flightpattern()

if __name__ == "__main__":
  main()

