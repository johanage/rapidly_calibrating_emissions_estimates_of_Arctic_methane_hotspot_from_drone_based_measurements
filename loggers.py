import torch
import pandas as pd
from typing import Callable, Tuple, List 
from comptools import inverse_via_cholesky, nearest_pos_def_mat, D_KL_gaussian

def compute_diagnostics_UKI(
  y          : torch.tensor,
  forward_op : Callable,
  cov_meas   : torch.tensor,
  mean_prior : torch.tensor,
  cov_prior  : torch.tensor,
  mnext      : torch.tensor,
  Cnext      : torch.tensor,
  m          : torch.tensor,
  C          : torch.tensor,
  device     : torch.device,
  str_var    : str,
) -> dict[str, float]:
  # sample measurement noise
  pdf_meas = torch.distributions.MultivariateNormal(
    loc = cov_meas.diag()*0,
    covariance_matrix = cov_meas,
  )
  noise_meas = pdf_meas.sample().to(device)
  # compute loss according to Eq. 1.5 in EKS paper
  yhat          = forward_op(mnext[None]).flatten() + noise_meas
  dy            = y - yhat
  #cov_meas_inv  = torch.linalg.solve(cov_meas, torch.eye(*cov_meas.shape).to(device))
  cov_meas_inv  = inverse_via_cholesky(cov_meas)
  yloss         = .5 * ( dy @ cov_meas_inv @ dy )
  #cov_prior_inv = torch.linalg.solve(cov_prior, torch.eye(*cov_prior.shape).to(device))
  cov_prior_inv = inverse_via_cholesky(cov_prior)
  mean_loss     = .5 * (mnext - mean_prior) @ cov_prior_inv @ (mnext - mean_prior)

  # include the log-posterior in Eq. 9 Huang et al. 2022
  # NOTE turn off for sequential
  optim_err = (yloss + mean_loss)

  # compute KL divergence between...
  # ... prior and current distribution
  dkl_prior_curr = D_KL_gaussian(mnext, Cnext, mean_prior, cov_prior, device = device)
  # .. prev and current distribution
  dkl_prev_curr = D_KL_gaussian(mnext, Cnext, m, C, device = device)

  # append to log
  dlog = {
    "yloss" + str_var : yloss.item(),
    "loss_reg"        : mean_loss.item(),
    "optimerr"        : optim_err.item(),
    "DKL_P0_Pt"       : dkl_prior_curr.item(),
    "DKL_Pt-1_Pt"     : dkl_prev_curr.item(),
    "frobC"           : Cnext.norm(p="fro").item(),    
  }
  return dlog 

def logger_UKI(
  y          : torch.tensor,
  forward_op : Callable,
  cov_meas   : torch.tensor,
  mean_prior : torch.tensor,
  cov_prior  : torch.tensor,
  mnext      : torch.tensor,
  Cnext      : torch.tensor,
  m          : torch.tensor,
  C          : torch.tensor,
  device     : torch.device,
  log        : pd.DataFrame,
  str_var    : str,
  varnames   : List[str],
) -> pd.DataFrame :
  """
  IN PROGRESS : specific for wind and concentration measurments
  TODO        : 
    1. Generalise to arbitrary number of forward models and measurements etc.
    2. After generalisation log each component separately and the sum 
    2a. Add specific keys to each component for easy identification of the components
  """
  # get the computed part of log row 
  dlog = compute_diagnostics_UKI(
    y,
    forward_op,
    cov_meas,
    mean_prior,
    cov_prior,
    mnext,
    Cnext,
    m,
    C,
    device,
    str_var,
  )
   
  # add means to log
  dmeans = {"mean_%s"%name : mean.item() for name, mean  in zip(varnames, mnext)}
  dlog.update(dmeans)
  # add diagonal of C_{n+1} to log
  dvars  = {"Cdiag_%s"%name : var.item() for name, var  in zip(varnames, Cnext.diag() )}
  dlog.update(dvars)
  # add sqrt of diagonal of C_{n+1}
  dstds  = {"std_%s"%name : torch.sqrt(var).item() for name, var  in zip(varnames, Cnext.diag())}
  dlog.update(dstds)

  # add temp log to complete log
  app_log = pd.DataFrame(dlog, index = [0])
  log     = pd.concat([log, app_log], ignore_index=True, sort=False)
  return log
