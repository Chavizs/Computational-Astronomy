#%%
'''
Python file for PL4 -- Combination of transit_models and vrad_model
'''

import lmfit
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from lmfit_to_batman import lmfit_to_batman
import batman
from vrad_model import in_phase


# Valores do artigo (Tabela 2) - Valores Iniciais
T0       = 55528.86774      # dias, HJD - 2400000
P        = 0.813475         # dias
a_AU     = 0.0142           # UA
Rs_Rsun  = 0.598            # R_estrela em R_sol
AU_Rsun  = 215.032          # UA em R_sol

a_Rs = a_AU * AU_Rsun / Rs_Rsun   # ~5.11, em raios estelares
rp   = np.sqrt(0.0255)            # Raio Planeta in stellar radii


lc    = pd.read_csv("lc_transitos_norm.csv")
t_trans = lc["TIME"].to_numpy(float)
ph    = lc["PHASE"].to_numpy(float)
flux  = lc["FLUX_NORM"].to_numpy(float)
err_flux   = lc["ERR_NORM"].to_numpy(float)

#vrad
df_vrad= pd.read_csv("rv_clean.csv")
t_rv=df_vrad["rjd"].to_numpy(float)
vrad=df_vrad["vrad"].to_numpy(float)
err_vrad= df_vrad["svrad"].to_numpy(float)
rv_phase=df_vrad["RV_PH"].to_numpy(float)





def model_transit(params, t, prefix=""):
    t0_val=params["t0"].value
    params_lm = lmfit.Parameters()
    params_lm.add("t0",  value=t0_val,  min=t0_val-0.025 , max = t0_val+0.025)
    params_lm.add("per", value=params["per"].value, vary=False)
    params_lm.add("rp",  value=params["rp"].value,  min=0, max=1)
    params_lm.add("a",   value=params["a"].value,   min=1)
    params_lm.add("inc", value=params["inc"].value, max=90)
    params_lm.add("ecc", value=params["ecc"].value, vary=False)
    params_lm.add("w",   value=params["w"].value,   vary=False)
    params_lm.add("u1",  value=params[f"u1{prefix}"].value, vary=False)
    params_lm.add("u2",  value=params[f"u2{prefix}"].value, vary=False)

    parbat = lmfit_to_batman(params_lm)
    modelo_tran= batman.TransitModel(parbat, t).light_curve(parbat)
    return params[f"f0{prefix}"].value * modelo_tran


def model_vrad(params, t):
    return params["gamma"].value - params["K"].value*np.sin(2*np.pi*(t - params["t0"].value)/params["per"].value)

def ress_comb(params,t_trans, flux, err_flux,t_rv, vrad, err_vrad ):

    ress_tran= ( flux-model_transit(params, t_trans) )/err_flux
    ress_vrad= ( vrad- model_vrad(params, t_rv) )/err_vrad
    return np.concatenate([ress_tran, ress_vrad])

params_conj = lmfit.Parameters()
# Parâmetros partilhados (trânsito + RV)
params_conj.add("t0", value=T0, min=T0 - 0.025, max=T0 + 0.025)
params_conj.add("per", value=P, vary=False)
params_conj.add("ecc", value=0.0, vary=False)
params_conj.add("w", value=90.0, vary=False)

# Parâmetros específicos do trânsito
params_conj.add("rp", value=rp, min=0, max=1)
params_conj.add("a", value=a_Rs, min=1)
params_conj.add("inc", value=82.6, max=90)
params_conj.add("u1", value=0.5593, vary=False)
params_conj.add("u2", value=0.0908, vary=False)
params_conj.add("f0", value=1.0, min=0.9, max=1.01)

# Parâmetros específicos da velocidade radial
params_conj.add("gamma", value=-3594.6)
params_conj.add("K", value=550.3, min=0)

# Ajuste conjunto
result = lmfit.minimize(
    ress_comb,
    params_conj,
    args=(t_trans, flux, err_flux, t_rv, vrad, err_vrad),
)
print(lmfit.fit_report(result))

#---------------
#Transitos
#-------------

fit_trans=model_transit(result.params, t_trans)
ress_trans=flux-fit_trans

idx=np.argsort(ph)


#Resíduos
#plt.scatter(ph[idx], ress_trans[idx],color="black")
#plt.title("Gráfico de Resíduos Transitos")
#plt.xlabel("Fase")
#plt.ylabel("Resíduos")
#plt.show()

##Curva de luz
#plt.scatter(ph[idx],flux[idx],color="silver", label="Dados")
#plt.plot(ph[idx],fit_trans[idx], color="red", label="Ajuste")
#plt.title("Curva de Luz")
#plt.xlabel("t (s)")
#plt.ylabel("Fluxo")
#plt.legend()
#plt.show()


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                               gridspec_kw={'height_ratios': [3, 1]})

ax1.plot(ph[idx], flux[idx], '.', color='silver', ms=3, label='Dados')
ax1.plot(ph[idx], fit_trans[idx], 'r-', label='Modelo ajustado')
ax1.set_ylabel('Fluxo normalizado')
ax1.legend()

ax2.plot(ph, ress_trans, '.', color='k', ms=2)
ax2.axhline(0, color='r')
ax2.set_xlabel('Fase orbital')
ax2.set_ylabel('Resíduos')
ax2.set_xlim(-0.1, 0.1)
plt.title("Ajuste Conjunto")
plt.tight_layout()
plt.show()


#--------------
#V_rad
#--------------
t=np.linspace(T0-0.025,T0+0.025,1000)
vel=np.linspace(np.min(vrad),np.max(vrad),1000)
fit_rv=model_vrad(result.params, vel)

ress_rv=vrad-model_vrad(result.params,vrad)
new_phase=in_phase(t)[0]

idx_rv=np.argsort(rv_phase)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                               gridspec_kw={'height_ratios': [3, 1]})

ax1.plot(rv_phase[idx_rv], vrad[idx_rv], '.', color='silver', ms=3, label='Dados')
ax1.plot(new_phase, fit_rv, 'r-', label='Modelo ajustado')
ax1.set_ylabel('Velocidade radiaç')
ax1.legend()

ax2.plot(rv_phase, ress_rv, '.', color='k', ms=2)
ax2.axhline(0, color='r')
ax2.set_xlabel('Fase orbital')
ax2.set_ylabel('Resíduos')
plt.xlim(-0.050,0.050)
ax2.set_xlim(-0.1, 0.1)

plt.tight_layout()
plt.show()


'''
#------Transito-----------
idx = np.argsort(ph)
trans_fit=result.params[]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                               gridspec_kw={'height_ratios': [3, 1]})

ax1.plot(ph, flux, '.', color='lightgray', ms=2, label='Dados')
ax1.plot(ph[idx], modelo_fit[idx], 'r-', label='Modelo ajustado')
ax1.set_ylabel('Fluxo normalizado')
ax1.legend()

ax2.plot(ph, res, '.', color='k', ms=2)
ax2.axhline(0, color='r')
ax2.set_xlabel('Fase orbital')
ax2.set_ylabel('Resíduos')
ax2.set_xlim(-0.1, 0.1)

plt.tight_layout()
plt.show()
'''
