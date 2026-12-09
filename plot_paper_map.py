# general imports
import os, sys
import matplotlib as mpl
import pandas as pd
import xarray as xr
import torch, numpy as np

# plotting libs
from matplotlib import pyplot as plt, image as mpimg
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.colors import LogNorm
from matplotlib import colors
from matplotlib import colormaps
from plot_tools import predictors_source_locations
import geopandas as gpd
from shapely.geometry import Polygon
from matplotlib.colors import LightSource
import scienceplots
# geotools
import utm

# ----- load configuration -----
import config  # isort:skip
# ----- global configuration -----
#mpl.use("qt5agg")
plt.style.use(["science", "grid"])
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
# set font
mpl.rcParams['font.family'] = "sans-serif"
mpl.rcParams['font.size'] = 18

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

# make x and y ticks and labels
xticks = [-50, 0 , 50, 100, 150]
yticks = [0, 50, 100, 150, 200]

# reload altumpt only from domain
thermal = thermal.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))
ndvi    = ndvi.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))
rgb     = rgb.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))
dem     = dem.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))

# set plot path
plot_path = os.path.join(config.PLOT_PATH, "maps")

# load log file
lseeds_string = config.lseeds_string_real_GEM_constrained_kC0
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
Nflight        = 11 # choose which flight to produce plots from
flight_config  = load_data_dict[load_data_dict["Flight"]==Nflight]
dt             = flight_config["dt"].item()
Nseed          = flight_config["Nseed"].item()
M              = flight_config["M"].item()
Tstop          = flight_config["Tstop"].item()
I1             = flight_config["I1"].item()
I2             = flight_config["I2"].item()
uki_method     = flight_config["uki_method"].item()

# real data log config
logdir_suffix = ""
logfile_suffix = "multisource"
# load log file
subdir_load = "real"
load_dir  = os.path.join(config.RESULTS_PATH,"uki", subdir_load, "f_%i__seed_%i%s"%(Nflight,Nseed, logdir_suffix))
fn_suffix = "hyperEM_p_n_seed%i_%s_N256_M%i_dt%s_Tstop%i__%s"%(Nseed, uki_method, M, dt, Tstop, logfile_suffix)
log       = xr.open_dataset(os.path.join(load_dir, "log_%s.nc"%fn_suffix))

# instantiate variables
N_sc         = log.attrs["Nsource_classes"]
nsources     = log.attrs["Nsources"]
Ns_hot       = log.attrs["Nsources_hot"]
Ns_cold      = log.attrs["Nsources_cold"]
inds_sources = torch.arange(nsources)
ind_s        = [inds_sources[:Ns_cold], inds_sources[Ns_cold:] ]
assert len(ind_s[1]) == Ns_hot

# load multidim data (arrays and tensors)
sourcemask        = torch.load(os.path.join(load_dir,"sourcemask.pt"),        weights_only=True)
# surface data and source positions
surface   = torch.load(os.path.join(config.DATA_PATH, "surface_N256_xref_517023_yref_8685187.pt"), weights_only=True)
sourcepos = surface[:,sourcemask.ravel()]

#######################################
# water + ebullition sample locations #
#######################################
df_reference = pd.read_csv(os.path.join(config.DATA_PATH, "20250826-0901_LagoonPingo_water_samples_gas_chamber_data_Geert_Hensgeens_JFA_csv_tab.csv"))
out_utm = utm.from_latlon(
  df_reference["Latitude (N)"].values,
  df_reference["Longitude (E)"].values,
)
df_reference["UTM.Easting [m]"] = out_utm[0]
df_reference["UTM.Northing [m]"] = out_utm[1]

# rgb background
nskip = 10
xsel = rgb.X.values[::nskip]
ysel = rgb.Y.values[::nskip]
xsel_mids = (xsel[1:] + xsel[:-1])/2
ysel_mids = (ysel[1:] + ysel[:-1])/2
rgb_f32 = rgb["RGB_lagoon_uint8"].astype(np.float32)
rgb_msel = rgb_f32.interp(X = xsel_mids, Y = ysel_mids, method="linear").values.astype(np.uint8)

def plot_water_ebullition_sample_locations():
  # plot the sources and concentration, and their residuals (in synthetic exp)
  #"""
  fig, ax  = plt.subplots(1,1, figsize=(7,7))
  ax.pcolormesh(
    xsel,
    ysel,
    np.swapaxes(rgb_msel.T,0,1),
    linewidth=0,
    rasterized=True,
  )

  # scatter plots of source rates and concentration measurements
  for i, (x, marker, color) in enumerate( zip(ind_s, ["^", "o"], ["#ff5433", "#ffba33"]) ):
    imR = ax.scatter(
      sourcepos[0].cpu()[x],
      sourcepos[1].cpu()[x],
      s      = s_source,
      marker = marker,
      color  = color,
      label  = "$R_%i$"%(i+1),
    )

  # plot the ebullition locations and measurments
  ax.scatter(45, 150, marker="d", color="green")
  ax.text(45, 150, "EB1-2", fontsize=15, weight="bold")

  # plot the dissolved methane concentrations
  ch4_dissolved_pingo_lake = {"L1" : 0.39, "L2" : (14.31 + 0.66 + 0.63)/3, "P1" : (1688.65 + 1885.63)/2, "P2" : (7369.58 + 8057.46)/2, "P3" : 5524.72, "P3" : 4097.30}#, "P-1" : 1885.63, "P-2" : 8057.46}
  ax.scatter(df_reference["UTM.Easting [m]"] - xref, df_reference["UTM.Northing [m]"] - yref, color="purple")
  
  [ax.text(e - xref, n - yref - 10, t, fontsize=15, fontweight="semibold") for e, n, t in zip(df_reference["UTM.Easting [m]"][:-1], df_reference["UTM.Northing [m]"][:-1], df_reference["Site ID"][:-1])]
  [ax.text(e - xref - 10, n - yref - 10, t, fontsize=15, fontweight="semibold") for e, n, t in zip(df_reference["UTM.Easting [m]"][-1:], df_reference["UTM.Northing [m]"][-1:], df_reference["Site ID"][-1:])]

  # mark the pingo and the lake
  ax.text(100, 50, "Pingo", color="#6b2214", fontsize=18, fontweight="bold", bbox=dict(facecolor='grey', edgecolor='black', alpha=1.0, boxstyle='round'))
  ax.text(50, 190, "Lake", color="#ffba33",  fontsize=18, fontweight="bold", bbox=dict(facecolor='grey', edgecolor='black', alpha=1.0, boxstyle='round'))

  # configure the plot
  ax.set_xlim(20,None)
  ax.set_xlabel("East  $\\, [\\mathrm{m}]$")
  ax.set_ylabel("North $\\, [\\mathrm{m}]$")
  title_left = "Water sample and ebullition measurment locations \n Origin at UTM = $(%.1f \\, \\mathrm{E}, %.1f \\, \\mathrm{N})$"%(xref, yref)
  ax.set_title(title_left, pad=10)
  ax.legend(markerscale=2.0)
  ax.grid(False)
  fig.tight_layout()
  fig.savefig( os.path.join(plot_path, "water_sample_ebullition_measurement_locations.pdf"), format="pdf", bbox_inches='tight', pad_inches=0  )
  plt.show();



############# show map of predictors ###########################
nskip = 10
s_source = 10
# define predictor filename suffix
fn_suffix = "map_Ngrid256"

# Thermal predictor source location plot
def plot_surface_temp():
  # Surface temp as predictor
  divnorm = colors.Normalize(
    vmin    = thermal["thermal_zarr_test"].min(), 
    vmax    = thermal["thermal_zarr_test"].max())
  predictors_source_locations(
    da_background  = thermal["thermal_zarr_test"],
    sourcepos      = sourcepos,
    nskip          = 2*nskip,
    s_source       = s_source,
    ind_s          = ind_s,
    label_bkgd     = "$T_\\mathrm{surf} [\\mathrm{C}^\\circ] $",
    fn_suffix      = fn_suffix,
    fn_prefix      = "thermal_",
    cmap           = "hot",
    norm           = divnorm,
    xticks         = xticks,
    yticks         = yticks,
    colour_markers = ["#a8dee0","#037bfc"],#["#ff5433", "#ffba33"],
  )

def plot_ndvi():
  divnorm = colors.Normalize(
    vmin    = ndvi["NDVI-lagoon"].min(), 
    vmax    = ndvi["NDVI-lagoon"].max(),
  )
  # NDVI predictor source location plot
  predictors_source_locations(
    da_background = ndvi["NDVI-lagoon"],
    sourcepos     = sourcepos,
    nskip         = 2*nskip,
    s_source      = s_source,
    ind_s         = ind_s,
    label_bkgd    = "NDVI [-]",
    fn_suffix     = fn_suffix,
    fn_prefix     = "ndvi_",
    cmap          = "RdYlGn",
    xticks        = xticks,
    yticks        = yticks,
    norm          = divnorm,
    colour_markers = ["#a8dee0","#037bfc"],#["#ff5433", "#ffba33"],
  )

# Define polygon vertices as a list of (x, y) tuples
polygon_northwest_pond_coords = [(40, 142), (30, 152), (30, 165), (39, 180), (60, 181), (66, 161), (42, 144)]
polygon_southeast_pond_coords = [(141, 23), (140, 24), (140, 25), (145, 29), (148, 28), (149, 25), (145,22)]

# Create a Shapely Polygon object
polygon_northwest_pond = Polygon(polygon_northwest_pond_coords)
polygon_southeast_pond = Polygon(polygon_southeast_pond_coords)

# Extract the x and y coordinates of the polygon's exterior
xs_NW, ys_NW = polygon_northwest_pond.exterior.xy
xs_SE, ys_SE = polygon_southeast_pond.exterior.xy

# Calculate the area
area_northwest_pond = polygon_northwest_pond.area
area_southeast_pond = polygon_southeast_pond.area

def plot_rgb():
  # RGB
  fig, ax = plt.subplots(1,1, figsize = (5,5),)
  im_rgb = rgb["RGB_lagoon_uint8"].plot.imshow(
    xlim = (0,None),
    ylim = (0,None),
    ax   = ax, 
  )
  im_rgb.axes.set_xlabel("East  $\\, [\\mathrm{m}]$") #("$x [\\mathrm{m}]$") 
  im_rgb.axes.set_ylabel("North $\\, [\\mathrm{m}]$") #("$y [\\mathrm{m}]$")
  
  # insert the source locations
  for i, (x, marker, color) in enumerate( zip(ind_s, ["^", "o"], ["#ff5433", "#ffba33"]) ):
    ax.scatter(
      sourcepos[0].cpu()[x],
      sourcepos[1].cpu()[x],
      s = s_source,
      marker = marker,
      facecolors = "none",
      edgecolor=color,
      label = "$R_%i$"%(i+1),
      alpha = 0.7,
    )
 
  # add polygons to the plot
  #ax.fill(xs_NW, ys_NW, color="#ffba33", alpha=0.5, label="$A_{R_2} =  %.1f \\mathrm{m}^2$"%(area_northwest_pond) )
  #ax.fill(xs_SE, ys_SE, color="#ff5433", alpha=0.5, label="$A_{R_1} = %.1f \\mathrm{m}^2$"%(area_southeast_pond) )
  # set legends and tight layout, and save fig
  ax.legend(markerscale=2.0)
  # set ticks
  ax.xaxis.set_label_position("top")
  ax.xaxis.tick_top()
  ax.set_xticks(xticks) #tick post
  ax.set_xticklabels(xticks) # tick label (same as pos)
  ax.set_yticks(yticks) #tick post
  ax.set_yticklabels(yticks) # tick label (same as pos)
  ax.grid(False)
  fig.tight_layout()
  fig.set_size_inches(5, 5, forward=True)
  fig.savefig(os.path.join(config.PLOT_PATH, "maps", "rgb_lagoon.pdf"), format="pdf", bbox_inches='tight', pad_inches=0 )
  plt.show() 

def plot_dem():    
  # DEM
  dx = 0.05 #dem["DSM-lagoon"].X.diff("X")
  dy = 0.05 #dem["DSM-lagoon"].Y.diff("Y")
  ls = LightSource(azdeg=315, altdeg=45)
  cmap = plt.cm.gist_earth
  divnorm = colors.Normalize(
    0, 
    vmax=dem["DSM-lagoon"].max()-32.388
  )

    # make figure and axes
  fig, ax = plt.subplots(1,1, figsize=(5,5,))#, layout = "constrained")
  hillshade_dsm = ls.shade(dem["DSM-lagoon"].values-32.388, blend_mode="soft", vert_exag=1, dx=0.05, dy=0.05, cmap=cmap)
  # plot dem as shaded image
  im = ax.imshow(
    hillshade_dsm,
    extent = xlim + ylim,    
    cmap=cmap, norm=divnorm, 
  )
  div = make_axes_locatable(ax)
  cax = div.append_axes("bottom", size="5%", pad=0.05)
  plt.colorbar(im, cax=cax, orientation="horizontal", label="Elevation $[\\mathrm{m}]$")

  # source locations
  for i, (x, marker, color) in enumerate( zip(ind_s, ["^", "o"], ["#ff5433", "#ffba33"]) ):
    ax.scatter(
      sourcepos[0].cpu()[x],
      sourcepos[1].cpu()[x],
      s = s_source,
      marker = marker,
      facecolors = "none",
      edgecolor=color,
      label = "$R_%i$"%(i+1),
      alpha = 0.5,
    )
  ax.set_xlabel("East  $\\, [\\mathrm{m}]$")
  ax.set_ylabel("North $\\, [\\mathrm{m}]$")
  ax.xaxis.set_label_position("top")
  ax.xaxis.tick_top()
  ax.set_xlim(*xlim)
  ax.set_ylim(*ylim)
  ax.set_xticks(xticks) #tick post
  ax.set_xticklabels(xticks) # tick label (same as pos)
  ax.set_yticks(yticks) #tick post
  ax.set_yticklabels(yticks) # tick label (same as pos)
  ax.grid(False)
  plt.show()
  fig.tight_layout()
  fig.set_size_inches(5, 5, forward=True)
  fig.savefig(os.path.join(plot_path, "hillshade_lagoon.pdf"), format="pdf", bbox_inches='tight', pad_inches=0)
  
# ------------- plot transect data starting with rgb background ----------------------------
# get utm transect start
latlon_transect_start = (78.240644, 15.750616)
UTM_E_transect_start, UTM_N_transect_start, zone_number, zone_letter = utm.from_latlon(*latlon_transect_start)
xtransect_start = UTM_E_transect_start - xref
ytransect_start = UTM_N_transect_start - yref

# get utm transect end
latlon_transect_end = (78.240666, 15.749626)
UTM_E_transect_end, UTM_N_transect_end, zone_number, zone_letter = utm.from_latlon(*latlon_transect_end)
xtransect_end = UTM_E_transect_end - xref
ytransect_end = UTM_N_transect_end - yref

# get direction of transect
dx_transect  = xtransect_end - xtransect_start
dy_transect  = ytransect_end - ytransect_start
dir_transect = np.arctan2(dx_transect, dy_transect)
distance_from_start_to_water = 5
x_T = xtransect_start + distance_from_start_to_water*np.sin(dir_transect)
y_T = ytransect_start + distance_from_start_to_water*np.cos(dir_transect)
print("T: ", x_T + xref, y_T + yref)

# get transects from T
distance_along_transect = np.array([2, 4.3, 7, 8.9, 4.1], dtype=float)
dist_x = distance_along_transect * np.sin(dir_transect)
dist_y = distance_along_transect * np.cos(dir_transect)
#xtrans = xtransect_start + dist_x
xtrans = x_T + dist_x
#ytrans = ytransect_start + dist_y
ytrans = y_T + dist_y

def plot_transect():
# RGB
  fig, ax = plt.subplots(1,1, figsize = (7,7),)
  im_rgb = rgb["RGB_lagoon_uint8"].plot.imshow(
    xlim = (0,None),
    ylim = (0,None),
    ax   = ax,
  )
  im_rgb.axes.set_xlabel("East  $\\, [\\mathrm{m}]$") #("$x [\\mathrm{m}]$") 
  im_rgb.axes.set_ylabel("North $\\, [\\mathrm{m}]$") #("$y [\\mathrm{m}]$")

  # plot start and end
  ax.scatter(x_T, y_T, marker="d", label="T")
  ax.scatter(xtransect_start, ytransect_start, marker="x", color="orange", label="Transect Start")
  ax.scatter(xtransect_end, ytransect_end, marker="X", color="blue", label="Transect End")
  
  # add transects
  text_transects = ["LT1", "LT2", "LT3", "LT4", "Hotspot"]
  colors = ("green",)*4 + ("red",)
  markers = ("^", "d", "s", "o") + ("X",)
  [ax.scatter(x, y, label=s, color=c, marker=m) for x,y,s,c,m in zip(xtrans, ytrans, text_transects, colors, markers)]

  # ax config
  ax.grid(False)
  ax.set_xlim(20,70)
  ax.set_ylim(140,190)
  ax.legend(markerscale=2.0)
  #ax.set_title("Floating flux chamber transects \n Origin at UTM = $(%.1f \\, \\mathrm{E}, %.1f \\, \\mathrm{N})$"%(xref, yref), pad=10 ) 
  ax.set_title("Floating flux chamber transects") 
  fig.tight_layout()
  fig.savefig(os.path.join(plot_path, "transect_floating_flux_chamber.pdf"), format="pdf", bbox_inches='tight', pad_inches=0 )
  plt.show() 

def main():
  #plot_water_ebullition_sample_locations()
  #plot_surface_temp()
  #plot_ndvi()
  #plot_rgb()
  #plot_dem()
  plot_transect()

if __name__ == "__main__":
  main() 
