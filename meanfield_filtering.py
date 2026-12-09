# Script containtig (artificial) mean-field dynamical system + filtering methods to approx. filter distributions
# resulting from partial observation of the system
# from the work of Huang et al. 2022 : Efficient derivative-free Bayesian inference methods
from typing import Tuple, Union, List, Callable 
import torch, numpy as np, pandas as pd
from matplotlib import pyplot as plt, use
use("qtagg")
from tqdm import tqdm 
from scipy.linalg import sqrtm
from torch.distributions import MultivariateNormal
from functools import partial
from math import sqrt
from torch.autograd.functional import hessian, jacobian

# imports from local
from comptools import inverse_via_cholesky, nearest_pos_def_mat, D_KL_gaussian

def cov_prediction(
  delta_t          : float,
  cov_theta_cond_Y : torch.tensor,
) -> torch.tensor:
  assert (delta_t < 1) & (delta_t > 0), "delta_t is not in (0,1)"
  factor = delta_t / (1 - delta_t)
  cov = factor * cov_theta_cond_Y
  return cov

def cov_analysis(
  delta_t   : float, 
  cov_meas  : torch.tensor,
  cov_prior : torch.tensor,
  device          : torch.device,
) -> torch.tensor:
  assert (delta_t < 1) & (delta_t > 0), "delta_t is not in (0,1)"
  factor = 1 / delta_t
  # get dimensions
  (M,M,) = cov_meas.shape
  (dim_theta, dim_theta,) = cov_prior.shape
  cov = factor * torch.block_diag(cov_meas, cov_prior)
  assert cov.shape == (M + dim_theta,)*2
  return cov

def INtheta_UKI1(
  dim_theta : int,
) -> torch.tensor :
  a = dim_theta / 4 / (dim_theta + 1)
  # UKI-1 assumes J = Ntheta + 2 where J : # sigma points
  # and INtheta in (Ntheta x J-1) = (Ntheta x Ntheta + 1)
  INtheta = torch.zeros((dim_theta, dim_theta + 1) )
  for d in reversed(range(dim_theta)):
    if d == 0:
      f1 = 1/ sqrt(2*a)
      INtheta[d,:d+2] = torch.tensor([-f1,f1]) 
    else:
     factor = 1 / sqrt(a * (d+1) * (d+2) )
     INtheta[d, :d+1] = factor
     INtheta[d, d+1] = - d * factor 
  return INtheta, a

def INtheta_UKI2(
  dim_theta : torch.tensor,
) -> torch.tensor :
  a = max([1/8, 1 / 2 / dim_theta])
  factor = 1 / sqrt(2*a)
  # UKI-1 assumes J = 2Ntheta + 1 where J : # sigma points
  # and INtheta in (Ntheta x J -1) = (Ntheta x 2*Ntheta)
  INtheta = torch.zeros((dim_theta, 2*dim_theta) )
  INtheta.diagonal(0)[:]         += factor
  INtheta.diagonal(dim_theta)[:] -= factor
  return INtheta, a

def joint_modified_UKI_step(
  forward_op   : Callable, 
  y            : torch.tensor,
  cov_meas     : torch.tensor,
  mean_prior   : torch.tensor,
  cov_prior    : torch.tensor,
  m            : torch.tensor,
  C            : torch.tensor,
  delta_t      : float,
  method       : str,
  device       : torch.device,
  eps_chol     : float = 1e-2,
  thr_float    : float = 1e-6
) -> Tuple[torch.tensor, torch.tensor, pd.DataFrame]:
  """
  Args:
    - forward_op : forward operator as a concatenation of outputs from individual forward operators
    - y          : concatenated measurmeents
    - cov_meas   : measurment covariance matrix
    - mean_prior : prior mean
    - cov_prior  : prior covraiance matrix
    - m          : current posterior mean
    - C          : current posterior covariance
    - delta_t    : step size of artifical dynamics
    - method     : which UKI method to use (different quadrature rules)
    - device     : cpu or gpu
    - eps_chol   : jitter factor to force approximated conditional joint covariance Chat of R.V. {theta_n+1, x_n+1} | Y_n 

  Modified uncented Kalman inversion as described in Huang et al 2022 (2.4.1)
   
  Considering the stochastic dynamical system
    Evolution   : theta_n+1 = r + alpha(theta_n - r) + omega_n+1, omega_n+1 ~ N(0, Sigma_omega)
    Observation : x_n+1     = F(theta_n+1) + nu_n+1,            , nu_n+1 ~ N(0, Sigma_nu) 
   
   Note that alpha in [0,1]

   In this algorith we have chosen
   - alpha = 1
  
  """
  # get dims
  dim_theta = len( mean_prior.flatten() )
  
  # make the x variable x = [y, r0] as given in Eq. 17
  x = torch.cat([y, mean_prior])

  # get the number of sigma points (J) based on method choice
  if method == "UKI1":
    J = dim_theta + 2
    fINtheta = INtheta_UKI1
  if method == "UKI2":
    J = 2 * dim_theta + 1
    fINtheta = INtheta_UKI2

  # Prediction step
  mhat = m.clone()

  # NOTE that C + Sigma_omega = C + dt/(1-dt)C = C/(1-dt)
  # -> increase the covariance as 0 < 1-delta_t < 1
  Chat = C / ( 1 - delta_t)

  # Compute the Cholesky factor
  try:
    chol_Chat = torch.linalg.cholesky(Chat)
  except Exception as e: #torch._C._LinAlgError:
    print("EXCEPTION ", e)
    Chat = nearest_pos_def_mat(Chat)
    try:
      chol_Chat = torch.linalg.cholesky(Chat)
    except:
      print("Could not do cholesky decomp of nearest posdef matrix")
      breakpoint()

  # Set Chat = L L^T to increase numerical stability
  Chat = chol_Chat @ chol_Chat.T

  # Generate sigma points
  INtheta, a = fINtheta(dim_theta = dim_theta)
  INtheta    = INtheta.to(device) 
  assert INtheta.shape == (dim_theta, J-1)

  # Fill particle values
  theta_hat        = torch.zeros((dim_theta, J), dtype=torch.float ).to(device)
  theta_hat[:,0]  += mhat
  theta_hat[:,1:] += mhat[:,None].repeat(1,J-1) + chol_Chat @ INtheta
 
  # Analysis step
  Gtheta = forward_op(theta_hat.T).T
  M      = len(Gtheta.flatten())
  xhat_j = torch.cat([Gtheta, theta_hat]).to(device)
  xhat   = xhat_j[:,0].clone()

  # compute cov matrices
  diff_sigma_mean = (theta_hat[:,1:].T - mhat).T
  diff_xhat       = xhat_j[:,1:] - xhat[:,None]
  Chat_theta_x    = a * (diff_sigma_mean @ diff_xhat.T)
  
  # get Sigma_nu
  Sigma_nu = cov_analysis(
    cov_meas  = cov_meas,
    cov_prior = cov_prior,
    delta_t   = delta_t,
    device    = device,
  )
  Adiffxhat = a * (diff_xhat @ diff_xhat.T)
  # create mask to set mumber below floating point precision to zero
  mask_zeros = torch.logical_and( (Adiffxhat.abs() < thr_float), (Adiffxhat.abs() > 0) )
  # set all numbers under absolute threshold (thr_float) to zero
  Adiffxhat[mask_zeros] = 0
  Chat_xx = Adiffxhat  + Sigma_nu 
  # Compute the inverse of the augmented error covariance matrix
  try:
    Chat_xx_inv = inverse_via_cholesky(Chat_xx)
  except Exception as e: # torch._C._LinAlgError:
    print("EXCEPTION : ", e)
    Chat_xx_posdef = nearest_pos_def_mat(Chat_xx) 
    Chat_xx_inv = inverse_via_cholesky(Chat_xx_posdef)

  mnext = mhat + Chat_theta_x @ Chat_xx_inv @ (x - xhat)
  Cnext = Chat - Chat_theta_x @ Chat_xx_inv @ Chat_theta_x.T
  if (Cnext.diag() < 0).sum() > 0:
    # add diagonal regularization constant
    Cnext += 1e-3 * torch.eye(*Cnext.shape).to(device)
    try:
      Lnext = torch.linalg.cholesky(Cnext)
      Cnext = Lnext @ Lnext.T
    except Exception as e: # torch._C._LinAlgError:
      print("EXCEPTION : ", e)
      Cnext = nearest_pos_def_mat(Cnext)
   
  return mnext, Cnext
