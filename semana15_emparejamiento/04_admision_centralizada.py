# %% [markdown]
# # Semana 15 · ¿Y si las universidades públicas usaran un sistema de admisión centralizado?
#
# Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso
#
# Hoy cada universidad pública admite por su cuenta: un estudiante puede ser admitido en varias,
# ocupar cupos que luego libera, y otros se quedan por fuera aunque tenían mejor puntaje para esos
# cupos. Chile resolvió esto con un sistema centralizado (DEMRE) basado en aceptación diferida.
#
# El script compara, con estudiantes y programas simulados:
# - **Descentralizado en 1 ronda:** cada programa admite a sus mejores puntajes entre quienes se
#   inscribieron; el estudiante escoge entre sus admisiones; los cupos que nadie toma se pierden.
# - **Centralizado (Gale-Shapley):** cada estudiante entrega UNA lista; el algoritmo asigna.
#
# **Para el proyecto con datos reales:** los resultados de Saber 11 son datos abiertos en
# datos.gov.co (busque "Saber 11"; vienen por periodo). Use el puntaje global y el departamento.
# Revise el diccionario de variables del ICFES para los nombres exactos de las columnas.
# Para los cupos, use la oferta de programas del SNIES o supuestos explícitos.

# %% Librerías
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)

try:
    AQUI = Path(__file__).resolve().parent
except NameError:
    AQUI = Path.cwd()
sys.path.insert(0, str(AQUI))
from emparejamiento import aceptacion_diferida, envidia_justificada  # noqa: E402

rng = np.random.default_rng(11)

# %% Estudiantes y programas simulados (reemplace por datos reales)
N, LARGO = 2000, 4
est = pd.DataFrame({"id": [f"S{i:04d}" for i in range(N)],
                    "punt_global": np.clip(rng.normal(260, 50, N), 100, 500).round(),
                    "estrato_bajo": rng.random(N) < 0.55})
programas = pd.DataFrame({"programa": [f"P{j:02d}" for j in range(12)],
                          "prestigio": np.linspace(1.5, -0.5, 12),
                          "cupos": rng.integers(80, 160, 12)})
U = programas["prestigio"].values[None, :] + rng.normal(0, 0.9, (N, len(programas)))
pref = {e: list(programas["programa"].values[np.argsort(-U[i])[:LARGO]]) for i, e in enumerate(est["id"])}
orden_puntaje = list(est.sort_values("punt_global", ascending=False)["id"])
prioridad = {p: orden_puntaje for p in programas["programa"]}      # todos ordenan por puntaje
cupos = {p: int(k) for p, k in zip(programas["programa"], programas["cupos"])}
print("Cupos totales:", sum(cupos.values()), "| aspirantes:", N)

# %% Descentralizado, una ronda (cada programa admite sin saber qué harán los demás)
def descentralizado(pref, prioridad, cupos):
    inscritos = {p: [e for e in prioridad[p] if p in pref[e]] for p in cupos}
    admitidos = {p: set(inscritos[p][: cupos[p]]) for p in cupos}
    asign = {}
    for e, lista in pref.items():
        asign[e] = next((p for p in lista if e in admitidos[p]), None)
    return asign


dec = descentralizado(pref, prioridad, cupos)
cen = aceptacion_diferida(pref, prioridad, cupos)


def indicadores(asig):
    ocupados = pd.Series([p for p in asig.values() if p]).value_counts()
    return pd.Series({
        "% admitidos": 100 * np.mean([p is not None for p in asig.values()]),
        "cupos vacíos": sum(cupos.values()) - ocupados.sum(),
        "envidias justificadas": len(envidia_justificada(asig, pref, prioridad, cupos)),
        "% en primera opción": 100 * np.mean([asig[e] == pref[e][0] for e in asig]),
    })


print(pd.DataFrame({"Descentralizado (1 ronda)": indicadores(dec),
                    "Centralizado (Gale-Shapley)": indicadores(cen)}).round(1))

# %% [markdown]
# **Ojo con exagerar:** en la vida real hay listas de espera y varias rondas de llamados, que
# reducen (pero no eliminan) los cupos vacíos y las envidias. Un buen proyecto modela esas rondas.
#
# **Extensión de política (equidad):** reserve, por ejemplo, 30% de los cupos de cada programa para
# estudiantes de estratos bajos (como hacen algunos programas de admisión especial) y compare quién
# entra. Pista: cree para cada programa dos "subprogramas" (reservado y general) con su propia
# prioridad; el orden en que se procesan las reservas importa (Dur, Kominers, Pathak y Sönmez, 2018).
