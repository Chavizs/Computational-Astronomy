"""Curva de luz em fase: ajuste de transito isolado vs ajuste conjunto (P livre)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, batman, lmfit

lc = pd.read_csv("lc_transitos_norm.csv")
t, f, e = (lc[c].to_numpy(float) for c in ["TIME", "FLUX_NORM", "ERR_NORM"])

def modelo(p, t):
    m = batman.TransitParams()
    m.t0, m.per, m.rp, m.a, m.inc = p["t0"], p["per"], p["rp"], p["a"], p["inc"]
    m.ecc, m.w, m.u, m.limb_dark = 0, 90, [0.5593, 0.0908], "quadratic"
    return p["f0"] * batman.TransitModel(m, t).light_curve(m)

# ajuste isolado (igual ao transit_model.py)
par = lmfit.Parameters()
par.add("t0", 55528.86774, min=55528.84274, max=55528.89274)
par.add("per", 0.813475, vary=False)
par.add("rp", np.sqrt(0.0255), min=0, max=1)
par.add("a", 0.0142*215.032/0.598, min=1)
par.add("inc", 82.6, max=90)
par.add("f0", 1.0, min=0.9, max=1.01)
res = lmfit.minimize(lambda p: (f - modelo(p.valuesdict(), t))/e, par)
iso = res.params.valuesdict()

livre = pd.read_csv("Parametros_ajuste-Combinado_P_livre.csv").set_index("param")["valor"]
m_iso, m_livre = modelo(iso, t), modelo(livre, t)

fase = ((t - livre["t0"])/livre["per"] + 0.5) % 1 - 0.5
i = np.argsort(fase)

fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(6, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.2, 1], "hspace": 0.06})
a1.plot(fase, f, ".", color="0.75", ms=2, label="TESS")
a1.plot(fase[i], m_iso[i], color="k", lw=2.5, label="Trânsito isolado")
a1.plot(fase[i], m_livre[i], "--", color="C3", lw=1.3, label="Conjunto, P livre")
a1.set_ylabel("Fluxo normalizado"); a1.legend(fontsize=8, loc="lower left")

a2.plot(fase, (f - m_livre)*1e6, ".", color="0.35", ms=1.5)
a2.axhline(0, color="C3", lw=1)
a2.set_ylabel("Resíduos\n(conjunto) [ppm]", fontsize=8)

a3.plot(fase[i], (m_livre - m_iso)[i]*1e6, ".", color="C3", ms=2)
a3.axhline(0, color="k", lw=0.8)
a3.set_ylabel("Conjunto −\nisolado [ppm]", fontsize=8)
a3.set_xlabel("Fase orbital"); a3.set_xlim(-0.1, 0.1)
fig.align_ylabels()

plt.savefig("fig_transito_comparacao.pdf", bbox_inches="tight")
plt.savefig("fig_transito_comparacao.png", dpi=200, bbox_inches="tight")
d = (m_livre - m_iso)*1e6
print("max |dif| =", np.abs(d).max(), "ppm | rms dif =", np.sqrt(np.mean(d**2)))
print("rms res iso, conj [ppm]:", np.std(f - m_iso)*1e6, np.std(f - m_livre)*1e6)
