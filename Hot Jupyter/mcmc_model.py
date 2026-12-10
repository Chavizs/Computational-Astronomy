#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

np.random.seed(1223)

df_rv = pd.read_csv("rv_clean.csv")
df_params = pd.read_csv("rv_fit_params.csv")

t_rv = df_rv["rjd"].values     
rv = df_rv["vrad"].values
err_rv = df_rv["svrad"].values  
phase = df_rv["RV_PH"].values

gamma = df_params["gamma"].values[0]
K = df_params["K"].values[0]
T0 = df_params["T0"].values[0]
P = df_params["P"].values[0]

# 1. Passar t_rv explicitamente em vez de phase
def log_likelihood(theta, t, rv, err_rv):
    gamma, K, T0, P = theta
    model = gamma - K * np.sin(2 * np.pi * (t - T0) / P)
    sigma2 = err_rv**2 
    return -0.5 * np.sum((rv - model)**2 / sigma2 + np.log(2 * np.pi * sigma2))

nll = lambda *args: -log_likelihood(*args)


initial = np.array([gamma, K, T0, P]) + np.array([0.1, 0.1, 1e-3, 1e-4]) * np.random.randn(4)


soln = minimize(nll, initial, args=(t_rv, rv, err_rv), method="Nelder-Mead")
gamma_ml, K_ml, T0_ml, P_ml = soln.x

print("Maximum likelihood estimates:")
print(f"gamma = {gamma_ml:.3f}")
print(f"K     = {K_ml:.3f}")
print(f"T0    = {T0_ml:.5f}")
print(f"P     = {P_ml:.5f}")


idx_sort = np.argsort(phase)

plt.errorbar(phase, rv, yerr=err_rv, fmt=".k", capsize=0, label="Dados")
plt.plot(phase[idx_sort], 
         gamma - K_ml * np.sin(2 * np.pi * phase[idx_sort]), 
         "-r", lw=2, label="ML Fit")

plt.legend(fontsize=12)
plt.xlabel("Fase Orbital")
plt.ylabel("Velocidade Radial (vrad)")
plt.show()


def log_prior(theta):
    gamma, K, T0, P = theta
    if -3600 < gamma<-3590 and 540.448<K<560.448 and  55520.86153<T0< 55532.86153 and 0.80043<P<0.85343:
        return 0.0
    return -np.inf

