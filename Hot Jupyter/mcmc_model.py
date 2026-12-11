#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import emcee
import corner

np.random.seed(1223)

df_rv = pd.read_csv("rv_clean.csv")
df_params = pd.read_csv("rv_fit_params.csv")

t_rv = df_rv["rjd"].values     
rv = df_rv["vrad"].values
err_rv = df_rv["svrad"].values 
phase = df_rv["RV_PH"].to_numpy()

gamma = df_params["gamma"].values[0]
K = df_params["K"].values[0]
T0 = df_params["T0"].values[0]
P = df_params["P"].values[0]

def log_likelihood(theta, t, rv, err_rv):
    gamma, K = theta
    model = gamma - K * np.sin(2 * np.pi * (t - T0) / P)
    sigma2 = err_rv**2 
    return -0.5 * np.sum((rv - model)**2 / sigma2 + np.log(2 * np.pi * sigma2))

nll = lambda *args: -log_likelihood(*args)

initial = np.array([gamma, K])

soln = minimize(nll, initial, args=(t_rv, rv, err_rv), method="Nelder-Mead")
gamma_ml, K_ml = soln.x
print("Sucesso:", soln.success)
print("Maximum likelihood estimates:")
print(f"gamma = {gamma_ml:.3f}")
print(f"K     = {K_ml:.3f}")



idx_sort = np.argsort(phase)

plt.errorbar(phase, rv, yerr=err_rv, fmt=".k", capsize=0, label="Dados")
plt.plot(phase[idx_sort], 
         gamma_ml - K_ml * np.sin(2 * np.pi * phase[idx_sort]), 
         "-r", lw=2, label="ML Fit")

plt.legend(fontsize=12)
plt.xlabel("Fase Orbital")
plt.ylabel("Velocidade Radial (vrad)")
plt.show()

#T0 e P fixos
def log_prior(theta):
    gamma, K = theta
    if -4100 < gamma < -3000 and 0 < K < 1500:
        return 0.0
    return -np.inf


def log_probability(theta, t, rv, err_rv):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, t, rv, err_rv)


nwalkers = 32
ndim = len(soln.x)
noise_scale = np.array([0.5, 0.65])
pos = np.array([gamma_ml, K_ml]) + noise_scale * np.random.randn(nwalkers, ndim)

sampler = emcee.EnsembleSampler(
    nwalkers, ndim, log_probability, args=(t_rv, rv, err_rv)
)
sampler.run_mcmc(pos, 5000, progress=True);


fig, axes = plt.subplots(ndim, figsize=(10, 7), sharex=True)
labels = ["gamma", "K"]
samples = sampler.get_chain()
labels = ["gamma", "K", "T0"]
for i in range(ndim):
    ax = axes[i]
    ax.plot(samples[:, :, i], "k", alpha=0.3)
    ax.set_xlim(0, len(samples))
    ax.set_ylabel(labels[i])
    ax.yaxis.set_label_coords(-0.1, 0.5)

axes[-1].set_xlabel("step number");

tau = sampler.get_autocorr_time(tol=0)
print("tau:", tau, "| aceitação:", sampler.acceptance_fraction.mean())
burn = int(3 * tau.max())
flat_samples = sampler.get_chain(discard=burn, thin=max(1, int(tau.max() / 2)), flat=True)
print(flat_samples.shape)


fig = corner.corner(
    flat_samples, labels=labels, truths=[gamma,K]
);

q = np.percentile(flat_samples, [16, 50, 84], axis=0)
for name, (lo, med, hi) in zip(labels, q.T):
    print(f"{name} = {med:.2f} +{hi-med:.2f} -{med-lo:.2f}")

#Correlação
print("corr(gamma, K) =", np.corrcoef(flat_samples.T)[0, 1])
pd.DataFrame({"param": labels, "med": q[1], "err_up": q[2]-q[1], "err_dn": q[1]-q[0]}).to_csv("mcmc_rv_results.csv", index=False)
