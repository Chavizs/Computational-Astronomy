#%%
import numpy as np
import lmfit
import pandas as pd
import matplotlib.pyplot as plt
from astropy.constants import G as G_univ
from scipy.stats import chisquare
from uncertainties import ufloat
from uncertainties.umath import *  # sin(), etc.
import lmfit_to_batman

# TODO fazer o graf dos resíduos num painel abaxio do ajuste 
def in_phase(t,T0=55528.86774,P=0.813475):
    E=(t-T0)/P

    phase =E%1.0

    phase=np.where(phase >0.5, phase-1, phase)
    return phase,E


T0 = 55528.86774 #s
P =  0.813475 #day
i = np.deg2rad(82.6) # inclination angle
M_star=0.58 #Solar masses

def model_rv(t, gamma, K, T0, P):
    return gamma - K*np.sin(2*np.pi*(t - T0)/P)

#Data from Coralie
df_rv = pd.read_csv("rv_clean.csv")

t_rv = df_rv["rjd"].values     
rv   = df_rv["vrad"].values
err_rv  = df_rv["svrad"].values  
phase=df_rv["RV_PH"] 

gamma0 = np.mean(rv)
K0 = (np.max(rv) - np.min(rv))/2

#-----------
#FIT - lmfit
#-------------
model = lmfit.Model(model_rv)
params = model.make_params(gamma=gamma0, K=K0, T0=T0, P=P)
params["T0"].vary = False
params["P"].vary = False

'''
! Do FEEDBACK: por default do LMFit, o scale_covar=True  ==> LMFit reescala as incertezas 
scale_covar=False: as incertezas dos parâmetros não são reescaladas por sqrt(chi2_red). 
'''
result = model.fit(rv, params, t=t_rv, weights=1/err_rv, scale_covar=False) 


print(result.fit_report())
#Parameters obtained and their respective error associated
gamma, err_gamma =result.params["gamma"].value, result.params["gamma"].stderr #em m/s
K, err_K=result.params["K"].value, result.params["K"].stderr

chi2 = result.chisqr
red_chi2 = result.redchi



#Mp determination TODO
t0 = ufloat(55528.86774,0.00014) #s
p = ufloat(0.813475,0.000001) #day
k= ufloat(K,err_K)
m_star=ufloat(M_star,0.05)*1.98847e30

Mp= k*np.pow(m_star,2/3) * np.pow( p*24*3600/ (2*np.pi*G_univ), 1/3 )/np.sin(i)#In Jupyter masses
Mp=(Mp/1.89813e27).value 
print(Mp)

#-----------
# Plotting (RV em fase + resíduos, no estilo da figura do trânsito)
#-----------
phase_rv, _ = in_phase(t_rv, T0, P)

# Modelo numa grelha de fase regular
phase_grid = np.linspace(-0.5, 0.5, 1000)
rv_model = model_rv(T0 + phase_grid*P, gamma, K, T0, P) - gamma

# Resíduos (m/s)
ress = rv - model_rv(t_rv, gamma, K, T0, P)

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(8, 7.4), sharex=True,
    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05}
)

ax1.errorbar(phase_rv, rv - gamma, err_rv, fmt="o", ms=4,
             color="k", ecolor="gray", capsize=2, label="Dados (CORALIE)")
ax1.plot(phase_grid, rv_model, color="red", label="Modelo ajustado")
ax1.set_ylabel("Velocidade radial [m/s]")
ax1.legend(loc="lower left")

ax2.errorbar(phase_rv, ress, err_rv, fmt="o", ms=3,
             color="k", ecolor="gray", capsize=2)
ax2.axhline(0, color="red")
ax2.set_xlabel("Fase orbital")
ax2.set_ylabel("Resíduos [m/s]")
ax2.set_xlim(-0.5, 0.5)

plt.savefig("Model_RV.png", dpi=200, bbox_inches="tight")
plt.show()


m = Mp.item() if hasattr(Mp, "item") else Mp

data_fit = pd.DataFrame({
    "chi2": chi2, "red_chi2": red_chi2,
    "gamma": gamma, "err_gamma": err_gamma,
    "K": K, "err_K": err_K,
    "T0": T0, "P": P,
    "Mp/Mj": m.nominal_value, "err_Mp/Mj": m.std_dev,
}, index=[0])
data_fit.to_csv("rv_fit_params.csv", index=False)
#%%
