# Script with all forward models
import torch
from matplotlib import pyplot as plt
import numpy as np
from typing import Callable

# Forward model for the wind direction
def G_phi(
  theta        : torch.Tensor,
  Mphi         : int,
  fconstraints : Callable, 
) -> torch.tensor :
  """
  Forward wind direction operator:
   
    phi(theta) = theta_phi + epsilon_phi, epsilon_phi ~ N(0, Sigma_phi)
  
  Args:
    - theta : input parameters, theta[-2] = wind direction parameter
    - Mphi  : number of wind direction measurements, the wind direction measurements are noisy because phi = arctan(Ux / Uy)
    - fconstraints : [theta] parameter constraint function

  Out:
   - phi : estimated wind direction
  """
  # apply constraints
  (nens, dthet) = theta.shape
  theta_constr = theta.clone()
  theta_constr = fconstraints(theta_constr)
  assert theta_constr.shape == (nens, dthet)

  # wind direction
  phi = theta_constr[:,-2][:,None].repeat(1, Mphi)
  return phi

# Forward model for the vertical wind profile
def G_Uz(
  theta        : torch.Tensor,
  z            : torch.Tensor,
  fconstraints : Callable,
) -> torch.tensor :
  """
  Forward wind profile operator is the assumed wind profile in the ADE
  for the gas concentration for a ground-level point source with
   - vertical wind profile
   - vertical profile of vertical eddy diffusivity
   - crosswind dispersion dependent on windspeed and std of profile as function of downwind distance

  Args:
    - theta       : input parameters, theta[-2] = wind direction parameter
    - z           : height vector, z-component of the measurement locations 
   - fconstraints : [theta] parameter constraint function

  Out:
    - U : estimated wind speed
  """
  # apply constraints
  (nens, dthet) = theta.shape
  theta_constr = theta.clone()
  theta_constr = fconstraints(theta_constr)
  assert theta_constr.shape == (nens, dthet)

  # wind velocity in xhat, yhat and zhat
  a = theta_constr[:,-6]
  p = theta_constr[:,-4]
  # compute the vertical wind profile
  U = a[:,None] * z[None] ** p[:,None]
  return U

def G_c(
  theta        : torch.Tensor,
  measpos      : torch.Tensor,
  sourcepos    : torch.Tensor,
  device       : torch.device,
  fconstraints : Callable,
  ind_s        : list,
) -> torch.Tensor :
  """
  TODO
  """
  # apply constraints
  (nens, dthet) = theta.shape
  theta_constr = theta.clone()
  theta_constr = fconstraints(theta_constr)
  assert theta_constr.shape == (nens, dthet)
  # source location(s)
  pos_source = sourcepos[:,:,None].repeat(1,1,nens)
  # source rate(s)
  N_sc = len(ind_s)
  R    = theta_constr[:,:N_sc].T

  # wind velocity in xhat, yhat and zhat
  cbg  = theta_constr[:,-7][:,None]
  a    = theta_constr[:,-6]
  b    = theta_constr[:,-5]
  Udir = theta_constr[:,-2]

  # computing the transport exponents : p, n from alpha, nu
  p = theta_constr[:,-4]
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
      f_sigmay          = lambda x : dsigmay_dx[:,None] * x,
      winddir           = Udir,
      device            = device,
      cbg               = 0*cbg,
    )
    f_theta += f_theta_i

  # NOTE beware if you edit here the indent is VERY important
  return f_theta + cbg

def conversion_concentration_density(
  concentration : torch.tensor,
  pressure      : torch.tensor,
  temperature   : torch.tensor,
) -> torch.tensor :
  """
  Considering air as an ideal gas this converts ppm measurements of 
  a gas to the density of the gas. The point is that the concentration measurements
  will correspond to a source defined as a mass rate 
  - [R] = kg/s as [c] = kg m^-3 
  OR 
  - [R] = mg/s as [c] = mg m^-3
  
  rho_gas = c_meas p M_{CH4} / Rgas T
   - [p]      = Pa
   - [Rgas]   = J K^-1 mol^-1
   - [T]      = K
   - [c_meas] = ppm (dry air molar mixing ratio)

  Dimensional analysis
    [rho_gas] = ppm Pa kg mol^-1 J^-1 K mol K^-1
              = ppm J m^-3 kg J^-1
              = 10^-6 kg m^-3
              = mg m^-3
  Ballpark scale using:
   - p      = 100000 Pa = 100 kPa
   - T      = 283 K (ca. 10 deg Celcius)
   - M_CH4  = 16.043 * 10^-3 kg mol^-1
   - c_meas = 2 ppm 
  -> rho_gas = 2 * 100000 * 16.043 * 10^-3 / (8.31446 * 283) mg m^-3
             ≃ 1.364 mg m^-3

  Args:
   - concentration : (M,), measured dry air mole fraction of methane [ppm]
   - pressure      : (M,), measured absolute pressure [milibar = 100 Pa = 1hPa] 
   - temperature   : (M,), measured absolute temperature [celcius]

  """
  # molar mass of dry air kg mol^-1
  #Mdry_air = 0.0289652 # source : https://en.wikipedia.org/wiki/Density_of_air
  M_CH4 = 16.043e-3 # source : https://pubchem.ncbi.nlm.nih.gov/compound/Methane
  # gas constant
  R = 8.31446261815324 # J K^-1 mol^-1
  Tabs = temperature + 273.15 # source : https://snl.no/kelvin
  # NOTE: pressure in hPa = 100 Pa
  p_Pa = pressure * 100 # Pa = J m⁻3 (pressure interpreted as energy density)
  # gas density : kg m^-3 = ppm * 1e-6 J m^-3 kg mol^-1/ J K^-1 mol^-1 K
  # -> NOTE computationally unstable to use SI units therefore we represent the concentration measurements in units 10^-6 kg m^-3 = mg m^-3
  # -> this means that c_CH4 ~ 1-10 mg m^-3
  #rho_gas = concentration * p_Pa * Mdry_air / R / Tabs # from mass mixing ratio (assuming mass fraction is done wrt. dry air)
  rho_gas = concentration * p_Pa * M_CH4 / R / Tabs # from molar mixing ratio (not accounting for humidity)
  return rho_gas

def ADEstation_zdep_transfields_forward_model(
  pos               : torch.tensor,
  rates             : torch.tensor,
  source_loc        : torch.tensor,
  a                 : torch.tensor,
  p                 : torch.tensor,
  b                 : torch.tensor,
  n                 : torch.tensor,
  f_sigmay          : callable,
  winddir           : torch.tensor,
  device            : torch.device = torch.device("cuda:0"),
  cbg               : torch.tensor = 2.0,
  pi                : float = 3.141592653589793,
  log_concentration : bool = False,
  plot              : bool = False,
) -> torch.Tensor:
  """
  Same ADE as above forward model.

  Parametrisation of the advective and diffusive fileds taken from (Park et al. 2008)
  https://www.sciencedirect.com/science/article/pii/S1352231008008431 from Eq. 23 
 
    c(r) = (R/sqrt(2*pi)*sigma_y) * (alpha / a*Gamma(1 - nu) ) * (a / b*alpha^2*x)^(1-nu) 
          * exp(- (y-y_s)^2 / 2*sigma_y) * exp(-a*z^alpha / b * alpha^2 * x)

    where (x,y,z) is the wind-aligned coordinates, i.e. x is along the wind direction from the source and
    y is the cross-wind direction. z is the vertical direction (so it's only a rotation in the horisontal plane
    if the vertical wind component is assumed zero).

    alpha = 2 + p - n > 0
    nu    = (1 - n) / alpha

    and the transport fields

    (wind speed)       : u(z)   = a * z^p
    (eddy diffusivity) : K_z(z) = b * z^n 

  Key assumptions
   - the vertical dependence of the transport fields can be represented using a simple polynomial (this is the only functional form that allows for an analytical solution to the PDE).
   - wind is horizontally homogeneous
   - wind direction is stationary
   - source rates are stationary
   - concentration signal is a result of a sum of point sources
   - lateral eddy diffusivity can be represented by K_y(z) = (1/2) * u(z) d sigma_y^2(x) / dx (Taylors hypothesis)

  Inputs:
   - pos               : (3, Npos)  measurement positions # = Npos
   - rates             : (N_s, J)   source rates where N_s is the number of sources
   - source_loc        : (3,N_s, J) source locations in R^3
   - a                 : (J)        the constant in the z-dep wind speed
   - p                 : (J)        the exponent in the z-dep wind speed
   - b                 : (J)        the constant in the z-dep eddy diffusivity
   - n                 : (J)        the exponent in the z-dep eddy diffusivity
   - sigmay            : func(xrot) function of y-dir std in winddir-aligned coords, i.e. how much the plume spreads 
                                    in the cross-wind direction wrt. along wind-distance (measure of cross-wind width of the plume)
   - winddir    : (J)        ensemble median wind direction
   - device            : cpu or gpu (CUDA)
   - cbg               : float      background concentration
  
  J is the # ensemble members.
  
  Out:
   - concentration     : (J,Npos)   concentration at measurement position corr. second index   
  """
  # assert all inputs at correct device
  assert pos.device        == device
  assert rates.device      == device
  assert source_loc.device == device
  assert winddir.device  == device

  # common variables
  nsources  = source_loc.shape[1]
  nmeas     = pos.shape[1]
  nensemble = len(n) 
  shape = (3, nmeas, nsources, nensemble)
  
  #### windirection transform ###
  # rotate the horisontal measurement coordinates, s.t. x is aligned with winddir
  rotangle = winddir - pi/2 # for x>=0 if winddir > pi/2 CCW rotation, if not CW rotation
  xrot = pos[0][None]*torch.cos(rotangle[:,None]) - pos[1][None]*torch.sin(rotangle[:,None])
  yrot = pos[0][None]*torch.sin(rotangle[:,None]) + pos[1][None]*torch.cos(rotangle[:,None])

  # rotate the horisontal source locations coord
  xsrot = source_loc[0]*torch.cos(rotangle) - source_loc[1]*torch.sin(rotangle)
  ysrot = source_loc[0]*torch.sin(rotangle) + source_loc[1]*torch.cos(rotangle)
  
  if plot:
    # plot the winddir in the orig coord system
    xvec_winddir = torch.tensor([150, 150 + 20*torch.sin(winddir).item()], dtype=torch.float)
    yvec_winddir = torch.tensor([150, 150 + 20*torch.cos(winddir).item()], dtype=torch.float)

    # make wind vector from winddir in the rotated coord system, should be 90 deg.
    xvec_winddir_rot = torch.tensor([150, 150 + 20*torch.sin(winddir - rotangle).item()], dtype=torch.float)
    yvec_winddir_rot = torch.tensor([150, 150 + 20*torch.cos(winddir - rotangle).item()], dtype=torch.float)
    plt.plot(
      xvec_winddir, yvec_winddir, 
      marker = "o", color="black",
      label="Wind direction in orig coords",
    )
    plt.plot(
      xvec_winddir_rot, yvec_winddir_rot, 
      marker = "o", color="grey",
      label="Wind direction in rot. coords",
    )
    # plot the measurment and source locations in orig and rotated coord system
    plt.scatter(pos[0].cpu(), pos[1].cpu(), label="Meas. pos.")
    plt.scatter(xrot.cpu(), yrot.cpu(), label="Rot. meas. pos.")
    plt.scatter(source_loc[0].cpu(), source_loc[1].cpu(), label="Orig. source locations")
    plt.scatter(xsrot.cpu(), ysrot.cpu(), label="Rotated source locations")
    #plt.scatter( (xrot - xsrot).cpu(), (yrot - ysrot).cpu(), c = torch.log(xrot-xsrot), cmap="gray", label="$\\log(x_r - x_{r,s})$")
    plt.legend()
    plt.show()

  ### Transport fields ###
  windspeed = a[:,None] * pos[2] ** p[:,None]
  Kz        = b[:,None] * pos[2] ** n[:,None]

  ### Solution params ###
  alpha = 2. + p[:,None] - n[:,None]
  if not (alpha > 0).sum() == len(alpha.flatten()):
    breakpoint()
  assert (alpha > 0).sum() == len(alpha.flatten()), "alpha : " + ("{.2f}"*len(alpha.squeeze())).format(*alpha.to_list()) 
  nu = (1. - n[:,None])/alpha
  
  # compute the downwind distance from the source to the measurment location
  dx = xrot - xsrot[:,:,None]
  # compute the crosswind distance from the source to the measurment location
  dy = yrot - ysrot[:,:,None]

  ### Mean concentration field ###
  # OLD: sigmay2 = f_sigmay(dx)**2
  # sigma_y^2(x) = Kx, f_sigmay(x) = Kx
  sigmay2 = f_sigmay(dx)

  # R / sqrt(2pi) sigma_y
  term1 = rates[:,None] / (2 * pi)**.5 / sigmay2**.5

  # exp(-(y - ys)^2/2sigma_y^2)
  logterm2 = -dy**2 / 2 / sigmay2

  # exp(-az^alpha/(b alpha^2 x) )
  dz = pos[2][None] - 0*source_loc[2][:,:,None] # TODO remove mult. with 0 when the altitude data is fixed
  logterm3 = -a[:,None]*dz**alpha  / (b[:,None]*alpha**2 *dx)
  logterm3[dz < 0] = -torch.inf


  # From siplifying lim h->0 (zh)^{(1-n)/2} / (b alpha x) * I_{-nu}(chi(h) ), chi = 2a(zh)^(alpha/2) / (b alpha^2 x)
  #                                                                               = alpha * 1/(b alpha^2 x)^(1 - nu) a^(-nu) (Gamma(1 - nu))^(-1)
  # NOTE torch.lgamma takes log(|Gamma(arg)|)
  mask_nonpositive = (xrot - xsrot[:,:,None]) <= 0
  logterm4 = torch.log(alpha) - nu*torch.log(a[:,None]) - torch.lgamma(1-nu) + (nu-1) * torch.log( b[:,None]*alpha**2 *dx)
  logterm4[mask_nonpositive] = -torch.inf
  
  # compute the concentration, sum over all sources
  c_sources = term1 * torch.exp(logterm2 + logterm3 + logterm4)
  
  # make a mask where the abs val of term1 is inf and the exponential term i zero
  # and set concentration to 0 as the exponential term exp(1/sigma_y^2) goes faster to zero than 1/sigma_y when sigma_y = 0
  # which it is for sigma_y(x-x_s) propto (x-x_s)^factor when x - x_s = 0; first try is factor = 1
  c_sources[mask_nonpositive] = 0
  concentration = c_sources.sum(dim=0)
  return concentration
