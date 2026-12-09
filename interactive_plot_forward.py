import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np
import torch 
import xarray as xr
import os
import config
from functools import partial
# Forward function imports
from seminar_UNN_geoinv.forward import ADEstation_zdep_transfields_forward_model
from seminar_UNN_geoinv.constraints import box_constraints, inv_box_constraints
import matplotlib

# set matplotlib backend
#matplotlib.use('TkAgg')
matplotlib.use('Qt5Agg')
plt.rcParams['font.size'] = 16

# set device
device = torch.device("cpu")

##########################################################################################
##########################  Set script params         ####################################
##########################################################################################
scale = 0.25

###########################################################################################
############ Get source positions #########################################################
###########################################################################################
# Masking for predetermined source locations
# - thermal cold spot
sourcepos_coldspot = torch.load(os.path.join(config.DATA_PATH, "coldspot_sourcepos_f11_xref_517023_yref_8685187.pt"), weights_only=True)
sourcemask_coldspot = torch.load(os.path.join(config.DATA_PATH, "coldspot_sourcemask_N256_f11_xref_517023_yref_8685187.pt"), weights_only=True )
Ns_cold = sourcemask_coldspot.sum().item()

# - thermal hot spot
sourcepos_hotspot = torch.load(os.path.join(config.DATA_PATH, "hotspot_sourcepos_f11_xref_517023_yref_8685187.pt"),weights_only=True)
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
# choosing a subset of sources from the original source location set 
sm = torch.zeros(nsources).type(torch.bool)
for isource in ind_s:
    # generate image of sourcemask to plot
    sm[isource] = True
    sm_img = sourcemask.clone()
    sm_img[sourcemask] = sm.clone()

    # Visualise where the source subset ends up
    plt.title("Sourcemask subset")
    plt.imshow(sm_img, origin="lower", interpolation="none")
    plt.show()
    plt.close()

# ------------ 3D coordinates of the surface : from the digiat elevation model ------------ 
surface   = torch.load(os.path.join(config.DATA_PATH, "surface_N256_xref_517023_yref_8685187.pt"),weights_only=True)

# update source index subset split according to the curr. nr. of true elements in the subset
sourcepos   = surface[:,sourcemask.ravel()]
assert (sourcepos - torch.cat([sourcepos_coldspot, sourcepos_hotspot], dim=1)).sum() == 0


###########################################################################################
############ Stop get source positions ####################################################
###########################################################################################

###########################################################################################
############ Define forward function with constraints on params ###########################
###########################################################################################
# ---- Apply box constraints to get parameter-values in transformed space ----
# Turn on or off constraints on each of the parameters (some parameters might have an infinite physical range)
mask_constraints = torch.ones((1,8), dtype=torch.bool).flatten()

# box-constraints with scale to determine shape of resulting distribution
constraints_lower = torch.cat([
  torch.tensor([ 0,    0,]), # R_1, R_2 
  torch.tensor([ 0,    0]),   # a, b 
  torch.tensor([ 1e-3, 1e-3]), # p, n 
  torch.tensor([ 0,    1e-2])       # phi, d sigmay/dx
]).to(device)[None]

constraints_upper = torch.cat([
  50*torch.tensor([1, 1]), # R_1, R_2 
  torch.tensor([10., 2.]),                 # a, b
  torch.tensor([1., 1.]),                  # p, n 
  torch.tensor([2*np.pi, 2])               # phi, d sigmay/dx
]).to(device)[None]

# Define constraints functions using only theta as args
# TODO figure out how to avoid errors in T^{-1}(T(x))
fconstraints = partial(
  box_constraints,
  method = "logit",
  tmin   = constraints_lower,
  tmax   = constraints_upper,
  scale  = scale,
)

finv_constraints = partial(
  inv_box_constraints,
  method = "logit",
  tmin   = constraints_lower,
  tmax   = constraints_upper,
  scale  = scale,
)

def OpA(
  theta    : torch.Tensor,
  measpos  : torch.Tensor,
  cbg      : torch.Tensor,
  sourcepos: torch.Tensor = sourcepos.to(device),
  ind_s    : list = ind_s,
  device   : torch.device = device,
  maskC    : torch.tensor = mask_constraints,
) -> torch.Tensor :
    """
    Forward operator is the analytical solution to a simplified 
    advection-diffusion equation from Vergassola et al "Infotaxis"-paper 

    dim(theta) = (nensemble, dim_theta)

    theta : the parameters of interest in the ensemble Kalman sampler
    nensemble : number of ensemble members
    dim_theta : number of parameters
    """
    # apply constraints
    (nens, dthet) = theta.shape
    theta_constr = theta.clone()
    theta_constr[:,maskC] = fconstraints(theta_constr[:,maskC])
    assert theta_constr.shape == (nens, dthet)
    # source location(s)
    pos_source = sourcepos[:,:,None].repeat(1,1,nens)
    # source rate(s)
    R = theta_constr[:,:N_sc].T

    # wind velocity in xhat, yhat and zhat
    a    = theta_constr[:,-6]
    p    = theta_constr[:,-4]
    Udir = theta_constr[:,-2]

    # diffusion coeff.
    b = theta_constr[:,-5]
    n = theta_constr[:,-3]
    dsigmay_dx = theta_constr[:,-1]

    # compute the approximated measurements
    f_theta = torch.zeros(measpos[0][None].repeat(nens,1).shape).to(device)
    
    for i, isource in enumerate(ind_s):
        f_theta_i = ADEstation_zdep_transfields_forward_model(
          pos               = measpos,
          rates             = R[i],
          source_loc        = pos_source[:,isource],
          a                 = a,
          p                 = p,
          b                 = b,
          n                 = n,
          f_sigmay          = lambda x : dsigmay_dx[:,None] * abs(x),
          winddir           = Udir,
          device            = device,
          cbg               = 0*cbg,
          plot              = False,
        )
        f_theta += f_theta_i
    return f_theta + cbg
###########################################################################################
############ STOP : Define forward function with constraints on params ####################
###########################################################################################

###########################################################################################
############ SART : 3D plot forward function ##############################################
###########################################################################################
# set measurment grid
horgrid = torch.linspace(0,350, 700).to(device) 
xmeas, ymeas = torch.meshgrid(horgrid, horgrid, indexing="xy")
#zs = [0, 0.1, 0.2, 0.4, 0.8, 1.5, 2.0, 4.0, 6.0, 8.0, 10.0]
zs = np.logspace(-1,np.log10(30), 20) 
measpos3d = torch.zeros((len(zs), 3,) + xmeas.flatten().shape, dtype=torch.float)
conc3d = torch.zeros((len(zs),) + xmeas.flatten().shape, dtype=torch.float)
R1_0 = 10.; R2_0 = 10.; a0 = 4.5; b0 = .5; p0 = .1; n0 = .1; phi0 = np.pi / 2; dsigma2dx0 = .15;
c_background = torch.tensor(1.35, dtype=torch.float) # kg m^-3
theta0_constr = torch.tensor([R1_0, R2_0, a0, b0, p0, n0, phi0, dsigma2dx0], dtype=torch.float).to(device)
theta0 = finv_constraints(theta0_constr).flatten()
for i, z0 in enumerate(zs):
  measpos = torch.stack([xmeas.flatten(), ymeas.flatten(), z0 + 0*xmeas.flatten()]).to(device)
  measpos3d[i] = measpos
  yhat = OpA(theta0[None], measpos, c_background, sourcepos = sourcepos[:,:1].to(device), ind_s=[[0,]])
  conc3d[i] = yhat

# init figure
#"""
conc3d = (conc3d - c_background) / (R1_0 + R2_0)
from matplotlib.colors import LogNorm, Normalize
from matplotlib.cm import magma, ScalarMappable
mask_3d = (conc3d > 1e-3) & (conc3d < 1.2e-3)
fig = plt.figure()
#ax = fig.add_subplot(projection='3d')
ax2= fig.add_subplot()
y_centerline = sourcepos[1,:1].item()
mask_centerline = (measpos3d[0,1] - y_centerline).abs() == (measpos3d[0,1]-y_centerline).abs().min()
cmap = magma
z_cols = cmap.resampled(len(zs))
for i, z in enumerate(zs):
  ax2.plot(measpos3d[i, 0][mask_centerline] - sourcepos[0,:1].item(), conc3d[i,mask_centerline], color=z_cols(i) )
  icmax = conc3d[i,mask_centerline].argmax()
  ax2.scatter(measpos3d[i, 0][mask_centerline][icmax] - sourcepos[0,:1].item(), conc3d[i,mask_centerline][icmax], color=z_cols(i), marker="o" )
ax2.set_xlabel("$x - x_s \\, [\\mathrm{m}]$")
ax2.set_ylabel("$[c(x,y=y_s, z) - c_0]/ c(x_s, y_s, z_s)  \\, [-]$")
norm = Normalize(vmin=measpos3d[:,2].min().item(), vmax=measpos3d[:,2].max().item())
fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax2, label="$z [\\mathrm{m}]$")
"""
scat = ax.scatter(
    measpos3d[:,0][mask_3d].flatten(), 
    measpos3d[:,1][mask_3d].flatten(), 
    measpos3d[:,2][mask_3d].flatten(), 
    c=conc3d[mask_3d].flatten(), 
    cmap="plasma",
    norm=LogNorm(),
)
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
plt.colorbar(scat, ax=ax)
"""
#ax2.legend()
ax2.set_yscale("log")
ax2.set_xlim(-5, None)
ax2.set_title("Point source downwind concentration")
fig.tight_layout()
plt.show()
#"""

# plotly 3d concentration isosurface
import plotly.graph_objects as go
#mask_3d = (conc3d > 1e-3) & (conc3d < 1.2e-3)
fig_3d= go.Figure(data=go.Isosurface(
  x=measpos3d[:,0].flatten()- sourcepos[0,:1].item(),
  y=measpos3d[:,1].flatten()- sourcepos[1,:1].item(),
  z=measpos3d[:,2].flatten(),
  value=conc3d.flatten(),
  isomin=1e-3,
  isomax=.1,
  opacity=0.6,
  surface_count = 5,
  caps = dict(x_show=False, y_show=False),
))
fig_3d = fig_3d.update_xaxes(range=[0, 120])
fig_3d.update_layout(
  margin=dict(l=0, r=0, b=0, t=0), # Set margins to 0
  scene=dict(
    camera=dict(
        eye=dict(x=1.5, y=1.5, z=0.5) # Adjust camera view
    )
  )
)
fig_3d.show()
breakpoint()

##########################################################################################
############ STOP : 3D plot forward function #############################################
##########################################################################################



###########################################################################################
############ START : Interactive plot of forward function #################################
###########################################################################################
# background map
# load background maps
rgb     = xr.open_dataset(os.path.join(config.MAP_PATH, "RGB_lagoon_uint8.zarr"))

# define map origin
xref = 517023.33490992
yref = 8685187.60295743

# set origin rgb
rgb["X"] = rgb["X"] - xref
rgb["Y"] = rgb["Y"] - yref

# define domain bounds for shifted coordinate system
xlim = [-60, 200]
ylim = [-20, 230]

# reload altumpt only from domain
rgb     = rgb.sel(X=slice(*tuple(xlim)), Y=slice(*tuple(ylim[::-1])))

# set measurment grid
horgrid = torch.linspace(0,250, 250).to(device)
xmeas, ymeas = torch.meshgrid(horgrid, horgrid, indexing="xy")
# make logspace height to show vertical profiles of horizontal wind speed and vertical eddy diffusivity
zrange = torch.logspace(0,torch.log10(torch.tensor(20, dtype=torch.float)+1), 100)-1
#plt.scatter(xmeas.flatten(), ymeas.flatten(), c=xmeas.flatten()); plt.colorbar(); plt.show()
#plt.scatter(xmeas.flatten(), ymeas.flatten(), c=ymeas.flatten()); plt.colorbar(); plt.show()
z0 = 2.
measpos = torch.stack([xmeas.flatten(), ymeas.flatten(), z0 + 0*xmeas.flatten()]).to(device)
R1_0 = 5.; R2_0 = 5.; a0 = 2.; b0 = .2; p0 = .2; n0 = .5; phi0 = 2.; dsigma2dx0 = .125;
c_background = torch.tensor(1.3, dtype=torch.float) # mg m^-3
theta0_constr = torch.tensor([R1_0, R2_0, a0, b0, p0, n0, phi0, dsigma2dx0], dtype=torch.float).to(device) 
theta0 = finv_constraints(theta0_constr).flatten()
yhat = OpA(theta0[None], measpos, c_background)-c_background
yhat = yhat / (len(ind_s[0]) * R1_0 + len(ind_s[1]) * R2_0)

# init figure
matplotlib.rcParams["font.size"] = 18
fig, axs = plt.subplots(1,2, figsize=(20,10))
# ax for the 2D hor projection of the concentration field as scatter plot
ax   = axs[0]
# make the twin graph so that hor wind speed and vertical eddy diffusivity an axis each
axs[1].set_ylabel("$z \\, [\\mathrm{m}]$")
axs[1].set_xlabel("$U(z) = a z^p \\, [\\mathrm{m}\\mathrm{s}^{-1}]$", color="orange")
ax12 = axs[1].twiny()
ax12.set_xlabel("$K_z(z) = b z^n \\, [\\mathrm{m}^2\\mathrm{s}^{-1}]$", color="green")
# make room in the figure for the sliders
plt.subplots_adjust(left=0.25, bottom=0.35)

# plot background RGB map
im_rgb = rgb["RGB_lagoon_uint8"].plot.imshow(
  xlim = (0,None),
  ylim = (0,None),
  ax   = ax,
)
ax.set_title("$ \\frac{c(x,y,z_\\mathrm{fixed}) - c_0}{\\sum_i R_i\\delta(r-r_s)} = \\sum_{i}\\frac{1}{R_i \\delta(r-r_s)}\\sum_{i}\\frac{R_i}{\\sqrt{2\\pi}\\sigma_y}\\frac{\\alpha}{a\\Gamma(1-\\nu)}\\left( \\frac{a}{b\\alpha^2 (x-x_s^{(i)})}\\right)^{1-\\nu} \\exp\\left(-\\frac{(y-y_s^{(i)})^2}{2\\sigma_y^2}\\right) \\exp\\left(-\\frac{a(z-z_s^{(i)})^\\alpha}{b\\alpha^2(x-x_s^{(i)})}\\right)$ \n $\\alpha = 2 + p - n > 0 \\quad \\vee \\quad \\nu = (1 - n)/\\alpha$", fontsize=14)
ax.set_xlabel("$x \\, [\\mathrm{m}]$")
ax.set_ylabel("$y \\, [\\mathrm{m}]$")

# plot the initial concentration field
scat = ax.scatter(xmeas.flatten().cpu(), ymeas.flatten().cpu(), c=yhat.flatten().cpu(), cmap="hot", alpha=0.025, edgecolors=None)
cbar = plt.colorbar(scat, ax=ax, label="$\\rho \\, [\\mathrm{mg} \\, \\mathrm{m}^{-3}]$")
cbar.solids.set(alpha=1)

# plot the initial vertical profiles
axs[1].plot(a0 * zrange ** p0, zrange, color="orange")
ax12.plot(b0 * zrange ** n0, zrange, color="green")
axs[1].scatter(theta0_constr[2] * z0 ** theta0_constr[4], z0, marker="x", color="black")
ax12.scatter(  theta0_constr[3] * z0 ** theta0_constr[5], z0, marker="x", color="grey")

# set height slider axes and properties
vshift_saxes = 0.15
# plt.axes([left, bottom, width, height])
ax_z = plt.axes([0.25, 0.1 + vshift_saxes, 0.65, 0.03])
slider_z = Slider(ax_z, 'z', 0.5, 20.0, valinit=z0)
# set slider axes and properties for forward model params
constraints_lower = constraints_lower.flatten()
constraints_upper = constraints_upper.flatten()
ax_R1 = plt.axes([0.25, 0.07 + vshift_saxes, 0.65, 0.03])
slider_R1 = Slider(ax_R1, 'R1', constraints_lower[0], constraints_upper[0], valinit=R1_0)
ax_R2 = plt.axes([0.25, 0.04 + vshift_saxes, 0.65, 0.03])
slider_R2 = Slider(ax_R2, 'R2', constraints_lower[1], constraints_upper[1], valinit=R2_0)
ax_a = plt.axes([0.25, 0.01 + vshift_saxes, 0.65, 0.03])
slider_a = Slider(ax_a, 'a', constraints_lower[2], constraints_upper[2], valinit=a0)
ax_p = plt.axes([0.25, -0.02 + vshift_saxes, 0.65, 0.03])
slider_p = Slider(ax_p, 'p', constraints_lower[-4], constraints_upper[-4], valinit=p0)
ax_b = plt.axes([0.25, -0.05 + vshift_saxes, 0.65, 0.03])
slider_b = Slider(ax_b, 'b', constraints_lower[3], constraints_upper[3], valinit=b0)
ax_n = plt.axes([0.25, -0.08 + vshift_saxes, 0.65, 0.03])
slider_n = Slider(ax_n, 'n', constraints_lower[-3], constraints_upper[-3], valinit=n0)
ax_phi = plt.axes([0.25, -0.11 + vshift_saxes, 0.65, 0.03])
slider_phi = Slider(ax_phi, 'phi', constraints_lower[-2], constraints_upper[-2], valinit=phi0)
ax_dsigma = plt.axes([0.25, -0.14 + vshift_saxes, 0.65, 0.03])
slider_dsigma = Slider(ax_dsigma, 'dsigma', constraints_lower[-1], constraints_upper[-1], valinit=dsigma2dx0)

def update(val):
  # set z val to slider value
  zmeas = slider_z.val
  # update measurement position with z slider value
  measpos[2] = zmeas

  # define constrained parameters from sliders
  theta0_constr = torch.tensor([slider_R1.val, slider_R2.val, slider_a.val, slider_p.val, slider_b.val, slider_n.val, slider_phi.val, slider_dsigma.val], dtype=torch.float)
  # calculate unconstrained parameters using the inverse constraint function
  theta0 = finv_constraints(theta0_constr).flatten()

  # get the forward model output
  yhat = OpA(theta0[None], measpos, c_background) - c_background
  yhat = yhat / (len(ind_s[0]) * R1_0 + len(ind_s[1]) * R2_0)
  # update the colors in the scatter plot
  ax.collections[0].set_array(yhat.flatten())

  # update the vertical profiles
  axs[1].lines[0].set_data(theta0_constr[2] * zrange ** theta0_constr[3], zrange)
  ax12.lines[0].set_data(theta0_constr[4] * zrange ** theta0_constr[5], zrange)
 
  # update the heihght (point) on the vertical profiles we plot the concentration from
  axs[1].collections[0].set_offsets(np.c_[theta0_constr[2] * zmeas ** theta0_constr[3], zmeas])
  ax12.collections[0].set_offsets(np.c_[theta0_constr[4] * zmeas ** theta0_constr[5], zmeas])
  axs[1].set_xlim(0,15)
  ax12.set_xlim(0,10)
  # update figure drawings
  fig.canvas.draw_idle()

[s.on_changed(update) for s in [slider_z, slider_R1, slider_R2, slider_a, slider_p, slider_b, slider_n, slider_phi, slider_dsigma]]
plt.show()


###########################################################################################
############ STOP : Interactive plot of forward function #################################
###########################################################################################
