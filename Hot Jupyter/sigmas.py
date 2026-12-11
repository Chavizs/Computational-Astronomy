"""
Calcula o nº de sigmas de diferença entre os meus resultados e os do paper:

    N_sigma = |A - B| / sqrt(sA^2 + sB^2)

Os meus resultados são lidos dos CSV gerados pelos outros scripts:

    rv_fit_params.csv               (vrad_model.py)     formato "largo": gamma, err_gamma, K, err_K, ...
    resultados_transito.csv         (transit_model.py)  formato "longo": param, valor, erro
    Parametros_ajuste-Combinado.csv (comb_models.py)    formato "longo": param, valor, erro

Uso:
    python sigmas.py                                  # usa os 3 ficheiros por defeito
    python sigmas.py outro.csv                        # compara só esse ficheiro
    python sigmas.py rv_fit_params.csv transito.csv   # vários ao mesmo tempo
"""
import os
import sys
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# PAPER (Hellier+2011, Tab. 2): (valor, +erro, -erro)  -- editar à mão
# Se só indicares (valor, erro) o erro é tomado como simétrico.
# ---------------------------------------------------------------------------
dF, s_dF = 0.0255, 0.0012
paper = {
    "P":     (0.813475, 0.000001, 0.000001),                            # d
#    "T0":    (55528.86774, 0.00014),
#    "T14":   (0.0483,   0.0011,   0.0011),                            # d
#    "T12":   (0.0110,   0.0017,   0.0017),                            # d
#    "rp":    (np.sqrt(dF), s_dF/(2*np.sqrt(dF)), s_dF/(2*np.sqrt(dF))),  # Rp/R* = sqrt(dF)
#    "b":     (0.66,     0.04,     0.07),
    "inc":   (82.6,     1.3,      0.9),                                 # graus
    "K1":    (550.3,    6.7,      6.7),                                 # m/s
    "gamma": (-3594.6,  1.0,      1.0),                                 # m/s
    "Mp":    (1.78,     0.10,     0.10),                                # M_J
    "Rp":    (0.93,     0.07,     0.09),                                # R_J
    "rho_p": (2.21,     0.73,     0.41),                                # rho_J
#    "a":     (0.0142,   0.0004,   0.0004),                            # UA
}

# Ficheiros por defeito: (etiqueta, caminho)
FICHEIROS_DEFEITO = [
    ("RV (individual)",       "rv_fit_params.csv"),
    ("Trânsito (individual)", "resultados_transito.csv"),
    ("Ajuste conjunto",       "Parametros_ajuste-Combinado.csv"),
]

# Nomes nos CSV (minúsculas) -> nomes usados no dicionário do paper.
# "rp" (Rp/R*, adimensional) e "Rp" (raio em R_J) são tratados à parte, porque só diferem na capitalização.
ALIASES = {
    "k": "K1", "k1": "K1",
    "per": "P", "p": "P", "period": "P", "periodo": "P",
    "t0": "T0",
    "mp": "Mp", "mp/mj": "Mp",
    "rho": "rho_p", "rho_p": "rho_p",
}


# ---------------------------------------------------------------------------
# Leitura flexível de CSV
# ---------------------------------------------------------------------------
def _normaliza_nome(nome):
    nome = str(nome).strip()
    if nome in ("Rp", "rp"):
        return nome
    return ALIASES.get(nome.lower(), nome)


def _procura(caminho):
    """Procura o ficheiro na pasta atual e, se não existir, na pasta do script."""
    if os.path.isfile(caminho):
        return caminho
    alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), caminho)
    return alt if os.path.isfile(alt) else None


def ler_resultados(caminho):
    """
    Lê um CSV de resultados e devolve {nome: (valor, erro)}.
    Aceita:
      - formato longo : colunas param/valor/erro (ou name/value/stderr, ...), uma linha por parâmetro
      - formato largo : uma linha com x e err_x (ou x_err, sigma_x, ...) por parâmetro
    O separador é detetado automaticamente. Erros em falta (NaN/None, por ex. parâmetros
    fixos no lmfit) ficam como NaN e são ignorados na comparação.
    """
    df = pd.read_csv(caminho, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    cols = {c.lower(): c for c in df.columns}

    def acha(*opcoes):
        for o in opcoes:
            if o in cols:
                return cols[o]
        return None

    c_nome = acha("param", "parametro", "parâmetro", "name", "nome", "parameter")
    c_val  = acha("valor", "value", "val")
    c_err  = acha("erro", "err", "error", "stderr", "sigma", "incerteza", "unc")

    out = {}
    if c_nome and c_val:                                   # ---- formato longo
        for _, r in df.iterrows():
            val = pd.to_numeric(r[c_val], errors="coerce")
            err = pd.to_numeric(r[c_err], errors="coerce") if c_err else np.nan
            out[_normaliza_nome(r[c_nome])] = (float(val), float(err))
    else:                                                  # ---- formato largo
        linha = df.iloc[0]
        prefixos = ("err_", "sig_", "sigma_", "s_")
        sufixos = ("_err", "_sigma", "_unc")
        # colunas que são erros de outras colunas (só se a coluna base existir)
        erros = set()
        for c in df.columns:
            cl = c.lower()
            for p in prefixos:
                if cl.startswith(p) and cl[len(p):] in cols:
                    erros.add(c)
            for s in sufixos:
                if cl.endswith(s) and cl[:-len(s)] in cols:
                    erros.add(c)
        for c in df.columns:
            if c in erros:
                continue
            val = pd.to_numeric(linha[c], errors="coerce")
            if pd.isna(val):
                continue
            err = np.nan
            cl = c.lower()
            for cand in [p + cl for p in prefixos] + [cl + s for s in sufixos]:
                if cand in cols:
                    err = pd.to_numeric(linha[cols[cand]], errors="coerce")
                    break
            out[_normaliza_nome(c)] = (float(val), float(err))
    return out


# ---------------------------------------------------------------------------
# Cálculo
# ---------------------------------------------------------------------------
def n_sigma(A, sA, B, sB_up, sB_dn):
    sB = sB_up if A > B else sB_dn      # lado do erro do paper que aponta para o meu valor
    return abs(A - B) / np.sqrt(sA**2 + sB**2)


def compara(etiqueta, meus, paper):
    print(f"\n=== {etiqueta} ===")
    print(f"{'Param':<8}{'Meu':>14}{'± erro':>12}{'Paper':>14}{'N_sigma':>10}")
    n_comuns = 0
    for k, tup in paper.items():
        B, up, dn = (tup[0], tup[1], tup[1]) if len(tup) == 2 else tup
        if k not in meus:
            continue
        n_comuns += 1
        A, sA = meus[k]
        if not (np.isfinite(A) and np.isfinite(sA)):
            print(f"{k:<8}{A:>14.6g}{'--':>12}{B:>14.6g}{'sem erro':>10}")
            continue
        print(f"{k:<8}{A:>14.6g}{sA:>12.2g}{B:>14.6g}{n_sigma(A, sA, B, up, dn):>10.2f}")
    if n_comuns == 0:
        print("(nenhum parâmetro em comum com o paper)")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ficheiros = [(os.path.basename(f), f) for f in sys.argv[1:]]
    else:
        ficheiros = FICHEIROS_DEFEITO

    for etiqueta, caminho in ficheiros:
        real = _procura(caminho)
        if real is None:
            print(f"\n[aviso] '{caminho}' não encontrado -- ignorado.")
            continue
        compara(etiqueta, ler_resultados(real), paper)
