import numpy as np 
import pandas as pd


def n_sigma(A, sA, B, sB_up, sB_dn):
    sB = sB_up if A > B else sB_dn      # lado do erro do paper que aponta para o meu valor
    return abs(A - B) / np.sqrt(sA**2 + sB**2)

# ---- PAPER (Hellier+2011, Tab. 2): (valor, +erro, -erro) ----
dF, s_dF = 0.0255, 0.0012
paper = {
    "P":     (0.813475, 0.000001, 0.000001),                          # d
#    "T0":    (55528.86774, 0.00014),
#    "T14":   (0.0483,   0.0011,   0.0011),                            # d
#    "T12":   (0.0110,   0.0017,   0.0017),                            # d
#    "rp":    (np.sqrt(dF), s_dF/(2*np.sqrt(dF)), s_dF/(2*np.sqrt(dF))),  # Rp/R* = sqrt(dF)
#    "b":     (0.66,     0.04,     0.07),
    "inc":   (82.6,     1.3,      0.9),                               # graus
    "K1":    (550.3,    6.7,      6.7),                               # m/s
    "gamma": (-3594.6,  1.0,      1.0),                               # m/s
    "Mp":    (1.78,     0.10,     0.10),                              # M_J
    "Rp":    (0.93,     0.07,     0.09),                              # R_J
    "rho_p": (2.21,     0.73,     0.41),                              # rho_J
#    "a":     (0.0142,   0.0004,   0.0004),                            # UA
}

# ---- Obtidos por ajustes----
meus_individuais = {
    "P":     (0.813475, 0.000001),
#    "T0":   (55528.8644, 4.3447e-05),
#    "T14":   (0.0483,   0.0011),
#    "T12":   (0.0110,   0.0017),
#    "rp":    (np.sqrt(dF), s_dF/(2*np.sqrt(dF))),
#    "b":     (0.66,     0.055),     # erro simetrizado
    "inc":   (82.2,     0.18),       # erro simetrizado
    "K1":    (550.3,    6.5),
    "gamma": (-3594.8,  4.86),
    "Mp":    (1.77,     0.10),
    "Rp":    (0.93,     0.06),      # erro simetrizado
    "rho_p": (2.2,     0.4),      # erro simetrizado
#    "a":     (0.0142,   0.0004),
}

#---------Obtido Multiplos --------
combinado = pd.read_csv("Parametros_ajuste-Combinado.csv")
print(combinado)
meus_transit=pd.read_csv("resultados_transito.csv")





print(f"{'Param':<8}{'Meu':>12}{'± erro':>12}{'| Paper':>12}{'N_sigma':>9}")
for k, (B, up, dn) in paper.items():
    A, sA = meus_individuais[k]
    print(f"{k:<8}{A:>12.6g}{sA:>12.2g}{f"{B:>12.6g}"}{n_sigma(A, sA, B, up, dn):>9.2f}")
