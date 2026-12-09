import torch 
from typing import Tuple, Callable
from torch.distributions import MultivariateNormal
import numpy as np

def inverse_via_cholesky(M : torch.tensor):
  """
  Take the inverse of a matrix M using Cholesky decomposition and the cholesky inverse function torch.cholesky_inverse
  exception: torch.linalg.solve
  """
  try:
    L    = torch.linalg.cholesky(M)
  except Exception as e:
    print("Exception inverse_via_cholesky :", e)
    device  = M.device
    Mposdef = nearest_pos_def_mat(M)
    L       = torch.linalg.cholesky(Mposdef)
    #Minv = torch.linalg.solve(Mposdef, torch.eye(*M.shape).to(device) )
  Minv    = torch.cholesky_inverse(L)
  return Minv

def joint_flight_estimation_importance_sampling():
  return 0

def Gaussian_Q_joint(
  theta_sampled   : torch.tensor,
  y               : torch.tensor,
  forward_op      : Callable,
  prior_mean      : torch.tensor, # = r_0
  Sigma_0         : torch.tensor, # prior covariance matrix
  Sigma_0_inv     : torch.tensor, # prior precision matrix
  Sigma_eta       : torch.tensor, # joint measurement covariance matrix
  Sigma_eta_inv   : torch.tensor, # joint measurement precision matrix
  Psi             : torch.tensor, # the hyperparameter vector
  fconstraints_psi: Callable,     # hyperparameter constraint function
  device          : torch.device,
  yhat            : torch.tensor = None, # if we subsample a batch of predictions each SGD step
) -> torch.tensor:
  """
  Here we implement the computation required in the E-step of the 
  Expectation-Maximisation (EM) alg.

  This is the Free energy functional, i.e.
    
    E_{p(theta | y, Psi')}[log p(theta, y | Psi)]

  where
   - theta is the vector of the parameters of interest in the inverse problem
   - y is the measurement vector
   - Psi' is the initial/previous guess on the hyperparameter to be optimised in the EM-agl.
   - p(theta | y, Psi') is the distribution resulting from solving the Bayesian inversion problem, i.e. the posterior
   - p(theta, y | Psi) is the joint probability distribution of the parameters and measurements given an arbitrary set of hyperparameters Psi
  
  in practice
    
    E_{p(theta | y, Psi')}[log p(theta, y | Psi)] ≃ Sum_i log p(theta_i, y | Psi) = Sum_i log[p(y_i | theta, Psi)p(theta_i | Psi)]

  where theta_i ~ p(theta | y, Psi').

  For the particular choice of p(theta | y, Psi') that the expectation is taken wrt. (and not an arbitrary distribution q(theta))
  the expression 
  
    E_{p(theta | y, Psi')}[log p(theta, y | Psi)] = Q(Psi, Psi')

  i.e. the Q-function.

  For Gaussian likelihood and prior (assumed for the e.g. the UKI method)

    Q(Psi, Psi') = Sum_i -(1/2)|| y - G(theta_i)||^2_{Sigma_eta} - (1/2)||theta_i - r_0||^2_{Sigma_0}

  which is the negative objective function considering the Bayesian inversion problem as a nonlinear least square problem.

  Output: -Q(Psi, Psi')
  """
  # NOTE in this function the hyperparameter vector is specifically the scale of the prior covariance matrix, and a factor of the mean wind direction
  # NOTE theta = {R1, R2, a, p, b, n, phi dsigma_y_dx}
  Nsamples, dim_theta = theta_sampled.shape

  # get the output of the forward models
  if yhat is None:
    yhat = forward_op(theta_sampled)
  assert yhat.shape[0] == Nsamples

  # estimate the integral of the log likelihood
  res = y - yhat
  # constraint kSigma
  Psi_constr         = fconstraints_psi(Psi).squeeze()
  kSigma             = Psi_constr[1]
  log_likelihood     = -0.5*res.shape[1]*np.log(2*np.pi) -0.5*torch.logdet(kSigma * Sigma_eta) -0.5*torch.einsum("ij, jk, ik -> i", res, Sigma_eta_inv / kSigma, res) 

  # estimate integral of log prior
  # Psi[0] : prior mean wind direction
  # Psi[2] : prior mean background concentration
  mu0            = torch.concat([prior_mean[:2], Psi[2][None], prior_mean[3:7], Psi[0][None], prior_mean[8][None]])
  res_mean       = theta_sampled - mu0
  #log_prior      = -0.5*res_mean.shape[1]*np.log(2*np.pi) - 0.5 * torch.logdet(Psi[3]**2 * Sigma_0) - 0.5 * torch.einsum("ij, jk, ik -> i", res_mean, Sigma_0_inv / Psi[3]**2, res_mean) 
  log_prior      = -0.5*res_mean.shape[1]*np.log(2*np.pi) - 0.5 * torch.logdet(Psi_constr[3] * Sigma_0) - 0.5 * torch.einsum("ij, jk, ik -> i", res_mean, Sigma_0_inv / Psi_constr[3], res_mean) 

  # Compute expectation E[log p(y | theta, psi) p(theta | psi)] ≃ 1/S Sum_i=1^S log p(y | theta_i, psi) p(theta_i | psi)  
  Q = (log_likelihood + log_prior).mean()

  # we want argmax_Psi Q(Psi, Psi'), which is equivalent to gradient ascent on Q(Psi, Psi')
  # the optimiser objects in pytorch does gradient descent by default, so
  # we do gradient DESCENT on -Q (minus Q) which is equiv of argmax_Psi Q(Psi, Psi')
  # i.e. argmax_Psi Q(Psi, Psi') = argmin_Psi (-1)*Q(Psi, Psi')
  return -Q

def marginal_likelihood_gaussian_post_IS(
  y          : torch.tensor,
  G          : Callable,
  mean_post  : torch.tensor,
  Sigma_post : torch.tensor,
  Sigma_eta  : torch.tensor,
  r0         : torch.tensor,
  Sigma0     : torch.tensor,
  Nsamples   : int,
  device     : torch.device,
) -> Tuple[torch.tensor]:
  """

  M (the model) is (minimally)* defined by the tuple (G, mu_eta, Sigma_eta) where G is the forward model, 
  and mu_eta and Sigma_eta is the mean and covariance matrix of the noise model.  
  - *) usually there is a lot of hyperparameters that also defines the model M

  Importance sampling for 
  1. Computing the marginal likelihood p(y | M) = int_theta p(y | theta, M) p_0(theta) d_theta
  2. Improve the posterior with the new normalization constant p(y | M).

  Z = p(y | M) ≃ 1/N_s sum_i^N_s q(theta_i) p(y | theta_i, M) p_0(theta_i) / q(theta_i)
               = 1/N_s sum_i^N_s wtilde_i

  logZ = log sum_i^N_s wtilde_i / N_s = log sum_i^N_s exp{ log(wtilde_i) - log(N_s) } | use logsumexp function  
  """
  # get number of measurments
  M = len(y.flatten())

  # Sample from the posterior
  post_est      = MultivariateNormal(mean_post, Sigma_post)
  theta_sample  = post_est.expand(batch_shape=(Nsamples,)).sample()

  # Evaluate post. with sampled from post.
  # NOTE that the estimated posterior is the proposal distribution
  #Sigma_post_inv = torch.linalg.solve(Sigma_post, torch.eye(*Sigma_post.shape).to(device))
  Sigma_post_inv = inverse_via_cholesky(Sigma_post)
  res_theta_post = theta_sample - mean_post

  # Evaluate prior with samples from post.
  res_prior  =  theta_sample - r0
  #Sigma0_inv = torch.linalg.solve(Sigma0, torch.eye(*Sigma0.shape).to(device))
  Sigma0_inv = inverse_via_cholesky(Sigma0)

  # Evaluate likelihood with samples from post.
  res_meas       = y - G(theta_sample)
  #Sigma_eta_inv  = torch.linalg.solve(Sigma_eta, torch.eye(*Sigma_eta.shape).to(device))
  Sigma_eta_inv  = inverse_via_cholesky(Sigma_eta)

  # compute the non-normalised probs.
  log_post = torch.zeros(Nsamples).to(device)
  log_prior = torch.zeros(Nsamples).to(device)
  log_likelihood= torch.zeros(Nsamples).to(device)
  for i in range(Nsamples):
    log_post[i]       = -0.5 * res_theta_post[i] @ Sigma_post_inv @ res_theta_post[i] 
    log_prior[i]      = -0.5 * res_prior[i]      @ Sigma0_inv     @ res_prior[i]
    log_likelihood[i] = -0.5 * res_meas[i]       @ Sigma_eta_inv  @ res_meas[i] 

  # normalize the probs and back to log
  log2pi = torch.log( torch.tensor(2 * np.pi) )
  # compute the log of the determinant
  sign_logdet_post, logdet_post             = torch.linalg.slogdet(Sigma_post)
  sign_logdet_prior, logdet_prior           = torch.linalg.slogdet(Sigma0) 
  sign_logdet_likelihood, logdet_likelihood = torch.linalg.slogdet(Sigma_eta)

  # compute the log normalisation constants
  logC_post       = .5 * (Nsamples * log2pi + sign_logdet_post       * logdet_post)
  logC_prior      = .5 * (Nsamples * log2pi + sign_logdet_prior      * logdet_prior)
  logC_likelihood = .5 * (      M  * log2pi + sign_logdet_likelihood * logdet_likelihood)

  # compute the IS weights
  logwIS = log_likelihood + log_prior - log_post - (logC_likelihood + logC_prior - logC_post)
  """
  for l, x in zip(["log_likelihood", "log_prior", "log_post", "logC_likelihood", "logC_prior", "logC_post"], [log_likelihood, log_prior, log_post, logC_likelihood, logC_prior, logC_post]):
    print(l, "min", x.min(), "max", x.max() )
  """
  # compute the log of the partition function (statistical mechanics), i.e. the 
  # log of the marginal likelihood p(y | M) = int_theta p(y | theta, M) p(theta) 
  logZ = torch.logsumexp( logwIS - torch.log(torch.tensor(Nsamples)), dim=0)
  return logZ

def var_gaussian_mixture(
  mean_vec : torch.tensor,
  var_vec  : torch.tensor,
) -> torch.tensor:
  """
  Calculates the mean and variance of the Nepoch element set of 
  means and covariances outputed form running Nepoch UKI using mini-batches
  of measurments (subsets). Each mean and covariance represents a Gaussian distribution
  of the parameters given the subset of the flight measurements, thus forming a
  Gaussian mixture representing the parameter distribution of over all sampos subsets.

  We find the mean and variance (now asusming diagonal covar matrix) by
    
    Var(theta) = 1/N sum_i sigma_i^2 + 1/N sum_i mu_i^2 - ( sum_i mu_i/N )^2

  where mu_i and sigma_i is the mean and covariance of the i'th set element associated with
  the estimated approximate parameter distribution of one epoch (one subset of the measurements).

  Args:
   - mean_vec : (Nepoch, Ntheta), the set of means from Nepoch runs of UKI associated with
                                  Nepoch subsets of the flight measurements
   - var_vec : (Nepoch, Ntheta), the set of variances from Nepoch runs of UKI associated with
                                  Nepoch subsets of the flight measurements
  """
  Nepoch, Ntheta = mean_vec.shape
  t1 = var_vec.mean(dim=0)
  t2 = mean_vec.pow(2).mean(dim=0)
  t3 = mean_vec.mean(dim=0).pow(2)
  return t1 + t2 - t3

def closest_indices_2Dsurf(
  easting : torch.tensor,
  northing : torch.tensor,
  N        : int,
  x_mg     : torch.tensor = None,
  y_mg     : torch.tensor = None,
) -> Tuple[torch.tensor]:
  """
  Computes the indices of the measurement positions closest to the 
  grid points of the 2D discretised domain (horisontal plane at a fixed alt.).

  Args
   - easting  : (M,), measurement easting positions
   - northing : (M,), measurement northing positions
   - N        :  -  , resolution of the discretised domain
   - x_mg     : (N,N), x positions of discretised domain 
   - y_mg     : (N,N), y positions of discretised domain 
  """
  if x_mg is None and y_mg is None: 
    x_dom = torch.linspace(easting.min(), easting.max(), N)
    y_dom = torch.linspace(northing.min(), northing.max(), N)
    x_mg, y_mg = torch.meshgrid(
      x_dom, y_dom,
      indexing = "xy",
    )
  dx  = x_mg.flatten()[:,None] - easting[None]
  dy  = y_mg.flatten()[:,None] - northing[None]
  dist_xy = (dx**2 + dy**2)**.5

  # compute indices in the 2D hor plane for meas. pos. that is closest to the 2D NxN grid pos 
  indices_closest = torch.argmin(dist_xy, dim=0)
  # keep the counts to do avg of degenerate indices
  unique_i, icount = indices_closest.unique(dim=0, return_counts=True)
  # make a mask based on the indices to plot the flight pattern with imshow
  measmask = torch.zeros((N,N)).type(torch.bool)
  measmask.flatten()[indices_closest] = True
  return indices_closest, unique_i, icount, measmask


def D_KL_gaussian(
  mu1    : torch.tensor, 
  Sigma1 : torch.tensor, 
  mu2    : torch.tensor, 
  Sigma2 : torch.tensor,
  device : torch.device,
) -> torch.tensor:
  """
  Kullback-Leibler divergence for multivariate Gaussian distributions
  - proof: https://statproofbook.github.io/P/mvn-kl.html
  - also in: https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence
    -> under Examples
  """
  dmu = (mu2 - mu1)[:,None]
  n   = len(dmu.flatten())
  #inv_Sigma2 = torch.linalg.solve(Sigma2, torch.eye(*Sigma2.shape).to(device) )
  inv_Sigma2 = inverse_via_cholesky(Sigma2)
  det_Sigma1 = torch.det(Sigma1)
  det_Sigma2 = torch.det(Sigma2)
  term1 = dmu.T @ inv_Sigma2 @ dmu
  term2 = torch.trace(inv_Sigma2 @ Sigma1)
  term3 = torch.log(det_Sigma1/det_Sigma2)
  return 0.5 * (term1 + term2 - term3 - n)


def data_scaling(
  y : torch.tensor,
  method : str = "standardization",
) -> torch.tensor:
  if method == "standardization":
    yscaled = (y - y.mean()) / y.std()

def nearest_pos_def_mat(
  M      : torch.tensor,
  method : str = "frob",
  thresh : float = 1e-6,
) -> torch.tensor :
  """
  method == "frob" finds the nearest PD matrix in terms of the Frobenius norm.
   - from : https://nhigham.com/2021/01/26/what-is-the-nearest-positive-semidefinite-matrix/ 
   - also mentioned : https://scicomp.stackexchange.com/questions/30631/how-to-find-the-nearest-a-near-positive-definite-from-a-given-matrix

  """
  device      = M.device
  if method == "frob":
    Msym        = .5*(M + M.T)
    Q, D, QT    = torch.linalg.svd(Msym)
    Dplus       = torch.maximum(D, thresh*torch.ones(D.shape).to(device))
    Mpd_closest = Q @ Dplus.diag() @ Q.T
  Mpd_sym = (Mpd_closest + Mpd_closest) / 2
  return Mpd_sym

def power_transform(y, power_param):
  gm = torch.exp( torch.log(y).mean() )
  if power_param == 0:
    out = gm * torch.log(y)
  else:
    out = (y.pow(power_param) - 1) / (power_param * gm.pow(power_param-1))
  return out

def box_cox_single_param(y, lmbda):
  if lmbda == 0:
    out = torch.log(y)
  else:
    out = (y.pow(lmbda) - 1) / lmbda
  return out

def box_cox_double_param(y, l1, l2):
  if l1 == 0:
    out = torch.log(y + l2)
  else:
    out = ( (y + l2).pow(l1) - 1) / l1
  return out

def inv_box_cox_double_param(z, l1, l2):
  if l1 == 0:
    out = torch.exp(z) - l2
  else:
    out = (l1*z + 1).pow(1/l1) - l2
  return out
