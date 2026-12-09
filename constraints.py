from typing import Tuple, Union, List, Callable 
import torch, numpy as np, pandas as pd
from matplotlib import pyplot as plt
import matplotlib
matplotlib.use("qt5agg")
def box_constraints(
  theta   : torch.tensor,
  method  : str = "logit",
  tmin    : torch.tensor = None,
  tmax    : torch.tensor = None,
  scale   : float = 0.5,
) -> torch.tensor:
  """
  For:

  0 ⩽ θ or θmin ⩽ θ ⩽ θmax
  
  we have:

  ϕ(θ) = exp(θ) or ϕ(θ) = θ_min + (θ_max − θ_min)/(1 + exp(-θ))
  """
  if method == "exp":
    theta_trans = torch.exp(scale * theta)
  if method == "maxmin":
    theta_trans = tmin + (tmax - tmin) / (1 + torch.exp(-scale * theta)) 
  if method == "logit":
    theta_trans = tmin + (tmax - tmin) / (1 + torch.exp(-theta)) 
  return theta_trans

def inv_box_constraints(
  theta   : torch.tensor,
  method  : str = "logit",
  tmin    : torch.tensor = None,
  tmax    : torch.tensor = None,
  scale   : float = None,
) -> torch.tensor:
  """
  For:

  0 ⩽ θ or θmin ⩽ θ ⩽ θmax
  
  we have:

  ϕ(θ) = exp(θ) or ϕ(θ) = θ_min + (θ_max − θ_min)/(1 + exp(-θ))
  """
  if method == "exp":
    theta_trans = torch.log(theta) / scale
  if method == "maxmin":
    theta_trans = torch.log( (theta - tmin) / (tmax - theta) ) / scale
  if method == "logit":
    theta_trans = torch.log( (theta - tmin)/(tmax - theta) )
  return theta_trans

# Plot the effect of the constraint transform
"""
domain_normal = torch.randn(10000)
#trans_domain  = box_constraints(domain_normal, method="maxmin", tmin=-2, tmax=2, scale=0.5)
fig, ax = plt.subplots(1,2)
fig.suptitle("Distribution and transformed distribution")
ax[0].hist(domain_normal, bins=100, density=True)
for s in torch.linspace(0.5, 1, 5):
  trans_domain  = box_constraints(domain_normal, method="maxmin", tmin=-1, tmax=1, scale=s.item())
  ax[1].hist(trans_domain.flatten(), bins=100, density=True, label="scale : %f"%s.item())
plt.legend()
plt.show()
fig.show()
#"""

