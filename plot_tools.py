# plotting libs
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm
from matplotlib import colors
from matplotlib import colormaps

import xarray as xr 
import torch
from typing import List
import config
import os

# set plotting setttings
import matplotlib as mpl
import scienceplots
mpl.rcParams['font.family'] = "sans-serif"
mpl.rcParams['font.size'] = 14  
plt.style.use(["science", "grid"])

def predictors_source_locations(
  da_background : xr.DataArray,
  sourcepos     : torch.tensor,
  nskip         : int,
  s_source      : int,
  ind_s         : List,
  label_bkgd    : str,
  fn_suffix     : str,
  fn_prefix     : str,
  cmap          : str,
  xticks        : List,
  yticks        : List,
  norm          : colors.TwoSlopeNorm = None, 
  alpha         : float = 0.7,
  # axin xy-lim
  x1            : float = 142,
  x2            : float = 148,
  y1            : float = 20,
  y2            : float = 30,
  colour_markers: List = ["#ff5433", "#ffba33"],
) -> None : 
  fig, ax  = plt.subplots(1,1, figsize=(5,5))
  # axins
  axins = ax.inset_axes([0.75, 0.3, 0.2, 0.2])
  # background
  da_sel = da_background[::nskip,::nskip]
  if norm is None:
    pcmesh = da_sel.plot(
      ax = ax, 
      cmap=cmap, 
      linewidth=0,
      rasterized=True,
      vmin = da_sel.min()*.9,
      vmax = da_sel.max()*1.1
    )
  else:
    pcmesh = da_sel.plot(
      ax         = ax, 
      cmap       = cmap, 
      linewidth  = 0,
      rasterized = True,
      norm       = norm,
    )
  div = make_axes_locatable(ax)
  cax = div.append_axes("bottom", size="5%", pad=0.05)
  ax.collections[0].colorbar.remove()
  plt.colorbar(pcmesh, cax=cax, orientation="horizontal", label=label_bkgd)
  
  # background for axin
  da_sel.plot(ax = axins, cmap=cmap, norm=norm, rasterized=True)
  axins.collections[0].colorbar.remove()

  # source locations
  for a in (ax, axins,):
    for i, (x, marker, color) in enumerate( zip(ind_s, ["^", "o"], colour_markers) ):
      a.scatter(
        sourcepos[0].cpu()[x],
        sourcepos[1].cpu()[x],
        s = s_source,
        marker = marker,
        #color=color,
        facecolors = "none",
        edgecolor=color,
        label = "$R_%i$"%(i+1),
        alpha = alpha,
      )
  
  # axis inset config
  axins.set_xlabel("")
  axins.set_ylabel("")
  axins.set_xlim(x1, x2)
  axins.set_ylim(y1, y2)
  axins.set_xticks([])
  axins.set_yticks([])
  axins.grid(False)
  ax.grid(False)
  # ax config
  ax.indicate_inset_zoom(axins, edgecolor="black")
  ax.xaxis.set_label_position("top")
  #ax.xaxis.tick_top()
  #ax.set_xlabel("East  $\\, [\\mathrm{m}]$")
  ax.set_xlabel("")
  ax.set_ylabel("North $\\, [\\mathrm{m}]$")
  ax.set_xticks(xticks) #tick post
  ax.set_xticklabels(xticks) # tick label (same as pos)
  ax.set_yticks(yticks) #tick post
  ax.set_yticklabels(yticks) # tick label (same as pos)
  ax.legend(markerscale=2.0)
  plt.show()
  fig.tight_layout()
  fig.set_size_inches(5, 5, forward=True)
  fig.savefig( os.path.join(config.PLOT_PATH, "maps", fn_prefix + fn_suffix + ".pdf"), format="pdf", bbox_inches='tight', pad_inches=0)
  return fig, ax
