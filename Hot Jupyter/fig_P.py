"""Compara o ajuste conjunto com P fixo e P livre (RV). Correr depois das duas versoes do ajuste conjunto."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt

def ler(f): return pd.read_csv(f).set_index("param")["valor"]
def modelo(p, t): return p["gamma"] - p["K"]*np.sin(2*np.pi*(t - p["t0"])/p["per"])

fixo  = ler("Parametros_ajuste-Combinado.csv")
livre = ler("Parametros_ajuste-Combinado_P_livre.csv")

d = pd.read_csv("rv_clean.csv")
t, v, s = d["rjd"].to_numpy(), d["vrad"].to_numpy(), d["svrad"].to_numpy()
t_tdb = t + 66.184/86400          # usado apenas no ajuste com P livre

# eixo comum: fase da efemeride com P livre
fase = ((t_tdb - livre["t0"])/livre["per"] + 0.5) % 1 - 0.5
grelha = np.linspace(-0.5, 0.5, 1000)
E = np.round((np.median(t) - livre["t0"])/livre["per"])
tg = livre["t0"] + (E + grelha)*livre["per"]

# ajuste de RV isolado (efemeride publicada)
ri = pd.read_csv("rv_fit_params.csv").iloc[0]
iso = {"gamma": ri["gamma"], "K": ri["K"], "t0": 55528.86774, "per": 0.813475}

r_iso = v - modelo(iso, t)
r_fixo, r_livre = v - modelo(fixo, t), v - modelo(livre, t_tdb)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 5), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1.3], "hspace": 0.05})
a1.errorbar(fase, v - livre["gamma"], s, fmt="ko", ms=3, capsize=2, label="CORALIE")
a1.plot(grelha, modelo(iso, tg - 66.184/86400) - livre["gamma"], ":", color="0.35", label="RV isolado")
a1.plot(grelha, modelo(fixo, tg - 66.184/86400) - livre["gamma"], "--", color="C0", label="Conjunto, P fixo")
a1.plot(grelha, modelo(livre, tg) - livre["gamma"], color="C3", label="Conjunto, P livre")
a1.set_ylabel("RV $-\\gamma$ [m/s]"); a1.legend()

a2.errorbar(fase, r_iso, s, fmt="^", ms=3.5, color="0.35", label=f"Isolado ({np.std(r_iso):.1f})")
a2.errorbar(fase - 0.008, r_fixo, s, fmt="s", ms=3.5, mfc="white", color="C0", label=f"P fixo ({np.std(r_fixo):.1f})")
a2.errorbar(fase + 0.008, r_livre, s, fmt="o", ms=3.5, color="C3", label=f"P livre ({np.std(r_livre):.1f})")
a2.axhline(0, color="k", lw=0.8)
a2.set_ylim(-75, 180); a2.legend(fontsize=8, ncol=3, title="rms [m/s]", title_fontsize=8, loc="upper center")
a2.set_xlabel("Fase orbital"); a2.set_ylabel("Resíduos [m/s]"); a2.set_xlim(-0.5, 0.5)
plt.savefig("fig_RV_P_fixo_vs_livre.pdf", bbox_inches="tight")
plt.savefig("fig_RV_P_fixo_vs_livre.png", dpi=200, bbox_inches="tight")
d_mod = modelo(livre, tg) - modelo(fixo, tg - 66.184/86400)
print("diferenca max entre modelos:", np.abs(d_mod).max())
