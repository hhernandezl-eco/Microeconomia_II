# %% [markdown]
# # Semana 15 · Intercambio de riñones: emparejar sin precios cuando vender es ilegal
#
# Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso
#
# Un paciente tiene un familiar dispuesto a donarle un riñón, pero son incompatibles (grupo
# sanguíneo o prueba cruzada positiva). Otra pareja tiene el problema "al revés". Si intercambian
# donantes, se hacen dos trasplantes. Con muchas parejas, buscar los intercambios es un problema de
# emparejamiento (Roth, Sönmez y Ünver, 2004).
#
# El código:
# 1. Simula parejas paciente-donante incompatibles con frecuencias de grupos sanguíneos.
# 2. Arma el grafo: flecha de la pareja i a la j si el donante de i sirve al paciente de j.
# 3. Busca el máximo número de trasplantes con ciclos de 2 parejas, y luego con ciclos de hasta 3
#    (programación entera: cada pareja participa en máximo un ciclo).
#
# **Para el proyecto:** las frecuencias de grupos sanguíneos de abajo son ILUSTRATIVAS. Busque las
# de Colombia en una fuente oficial (Instituto Nacional de Salud, red de bancos de sangre) y cite.
# Las cifras de lista de espera y trasplantes están en los informes de la Red de Donación y
# Trasplantes del INS.

# %% Librerías
from __future__ import annotations

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)
import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds

rng = np.random.default_rng(2012)    # 2012: Nobel de Roth y Shapley
GRUPOS = ["O", "A", "B", "AB"]
FREC = [0.60, 0.28, 0.09, 0.03]      # ILUSTRATIVO: reemplazar por cifras oficiales
P_CRUZADA = 0.11                     # prob. de prueba cruzada positiva (ilustrativa)


def compatible_abo(donante: str, paciente: str) -> bool:
    return donante == "O" or paciente == "AB" or donante == paciente


# %% 1. Simular parejas y quedarnos con las incompatibles
def simular_parejas(n_incompatibles: int) -> pd.DataFrame:
    filas = []
    while len(filas) < n_incompatibles:
        p, d = rng.choice(GRUPOS, p=FREC), rng.choice(GRUPOS, p=FREC)
        if not compatible_abo(d, p) or rng.random() < P_CRUZADA:
            filas.append({"paciente": p, "donante": d})
    return pd.DataFrame(filas)


parejas = simular_parejas(60)
print(pd.crosstab(parejas["paciente"], parejas["donante"], margins=True))

# %% 2. Grafo de compatibilidad
G = nx.DiGraph()
G.add_nodes_from(parejas.index)
for i, a in parejas.iterrows():
    for j, b in parejas.iterrows():
        if i != j and compatible_abo(a["donante"], b["paciente"]) and rng.random() > P_CRUZADA:
            G.add_edge(i, j)
print(f"{G.number_of_nodes()} parejas, {G.number_of_edges()} flechas de compatibilidad")

# %% 3. Máximo de trasplantes con ciclos de largo <= k
def max_trasplantes(G: nx.DiGraph, k: int):
    ciclos = [c for c in nx.simple_cycles(G, length_bound=k)]
    if not ciclos:
        return 0, []
    nodos = list(G.nodes)
    A = np.zeros((len(nodos), len(ciclos)))
    for c_idx, c in enumerate(ciclos):
        for v in c:
            A[nodos.index(v), c_idx] = 1
    peso = np.array([len(c) for c in ciclos], dtype=float)
    res = milp(-peso, constraints=LinearConstraint(A, 0, 1), integrality=np.ones(len(ciclos)),
               bounds=Bounds(0, 1))
    elegidos = [ciclos[i] for i in np.flatnonzero(res.x > 0.5)]
    return int(round(-res.fun)), elegidos


for k in (2, 3):
    total, elegidos = max_trasplantes(G, k)
    print(f"Ciclos de hasta {k} parejas: {total} trasplantes ({len(elegidos)} ciclos)")

# %% ¿A quién le cuesta más encontrar pareja?
_, elegidos = max_trasplantes(G, 3)
operados = {v for c in elegidos for v in c}
parejas["trasplantado"] = parejas.index.isin(operados)
print(parejas.groupby("paciente")["trasplantado"].agg(["count", "mean"]).round(2))

# %% [markdown]
# **Lectura:** los pacientes de grupo O solo reciben de donantes O, y los donantes O son los más
# "pedidos". Por eso, en todo sistema de intercambio, los pacientes O son los que más esperan.
# Pasar de ciclos de 2 a ciclos de 3 aumenta los trasplantes, pero exige operar a 6 personas al mismo
# tiempo (todas las cirugías de un ciclo se hacen a la vez para que nadie se arrepienta).
# Una cadena que empieza con un donante altruista evita ese problema: en 2011-2012 una cadena así
# en Estados Unidos encadenó 30 trasplantes.
