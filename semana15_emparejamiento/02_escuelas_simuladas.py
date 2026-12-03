# %% [markdown]
# # Semana 15 · Elección de colegios: Gale-Shapley vs. Boston en una ciudad simulada
#
# Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso
#
# Una ciudad con 600 estudiantes y 8 colegios. Cada familia ordena hasta 5 colegios; cada colegio
# ordena a los estudiantes por prioridad: hermanos > cercanía > lotería (como en Chile o Boston).
#
# Comparamos tres mundos, evaluando siempre con las preferencias VERDADERAS:
# 1. Gale-Shapley (aceptación diferida) con reportes sinceros.
# 2. Boston con reportes sinceros (familias ingenuas).
# 3. Boston con 40% de familias "sofisticadas" que no ponen de primero un colegio donde casi seguro
#    no entran (se protegen con uno seguro). Así es como se juega el sistema.
#
# **Para el proyecto con datos reales:** el Sistema de Admisión Escolar de Chile publica sus bases
# (postulantes, postulaciones con el orden de preferencia, vacantes y resultados) en
# https://datosabiertos.mineduc.cl/sistema-de-admision-escolar-sae/ . Las bases 2019 y 2020 vienen en
# .zip; revise la documentación incluida para los nombres exactos de las columnas.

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
from emparejamiento import aceptacion_diferida, boston, resumen  # noqa: E402

rng = np.random.default_rng(15)
N_EST, N_COL, LARGO = 600, 8, 5

# %% Crear la ciudad
colegios = [f"C{j}" for j in range(1, N_COL + 1)]
calidad = np.linspace(1.2, -0.6, N_COL)                 # C1 es el "colegio famoso"
cupos = {c: int(k) for c, k in zip(colegios, rng.integers(60, 90, N_COL))}
pos_col = rng.uniform(0, 10, (N_COL, 2))
pos_est = rng.uniform(0, 10, (N_EST, 2))
dist = np.linalg.norm(pos_est[:, None, :] - pos_col[None, :, :], axis=2)
utilidad = calidad[None, :] - 0.25 * dist + rng.normal(0, 0.8, (N_EST, N_COL))
estudiantes = [f"E{i:03d}" for i in range(N_EST)]
pref_verdad = {e: [colegios[j] for j in np.argsort(-utilidad[i])[:LARGO]] for i, e in enumerate(estudiantes)}

hermano = rng.random((N_EST, N_COL)) < 0.04
cerca = dist <= np.sort(dist, axis=1)[:, [1]]           # los 2 colegios más cercanos
loteria = rng.random(N_EST)                             # una sola lotería para todos
prioridad = {}
for j, c in enumerate(colegios):
    puntaje = 2 * hermano[:, j] + 1 * cerca[:, j] + loteria   # hermanos > cercanía > lotería
    prioridad[c] = [estudiantes[i] for i in np.argsort(-puntaje)]
print("Cupos:", cupos, "| total:", sum(cupos.values()), "| estudiantes:", N_EST)
demanda = pd.Series([p[0] for p in pref_verdad.values()]).value_counts().reindex(colegios)
print("Primeras opciones por colegio:\n", pd.DataFrame({"primeras opciones": demanda, "cupos": cupos}))

# %% Mundo 1 y 2: reportes sinceros
da = aceptacion_diferida(pref_verdad, prioridad, cupos)
bo = boston(pref_verdad, prioridad, cupos)

# %% Mundo 3: Boston con familias sofisticadas
def reporte_estrategico(e, i):
    """Si mi primera opción está sobredemandada y no tengo prioridad, la bajo al final."""
    p = list(pref_verdad[e])
    primera = colegios.index(p[0])
    sobredemandada = demanda[p[0]] > cupos[p[0]]
    sin_prioridad = not (hermano[i, primera] or cerca[i, primera])
    if sobredemandada and sin_prioridad:
        p = p[1:] + p[:1]
    return p


PARTE_SOFISTICADA = 0.4    # <- cambie aquí la fracción de familias que "juegan" (0 a 1)
sofisticado = rng.random(N_EST) < PARTE_SOFISTICADA
pref_reportadas = {e: (reporte_estrategico(e, i) if sofisticado[i] else pref_verdad[e])
                   for i, e in enumerate(estudiantes)}
bo_est = boston(pref_reportadas, prioridad, cupos)

tabla = pd.DataFrame({
    "Gale-Shapley (sinceros)": resumen(da, pref_verdad, prioridad, cupos),
    "Boston (sinceros)": resumen(bo, pref_verdad, prioridad, cupos),
    f"Boston ({PARTE_SOFISTICADA:.0%} sofisticados)": resumen(bo_est, pref_reportadas, prioridad, cupos,
                                                          pref_verdaderas=pref_verdad),
}).round(1)
print(tabla)

# %% ¿Quién gana y quién pierde con la sofisticación?
def rango(asig, e):
    s = asig[e]
    return pref_verdad[e].index(s) + 1 if s in pref_verdad[e] else LARGO + 1


comparacion = pd.DataFrame({
    "sofisticado": sofisticado,
    "rango en Boston sincero": [rango(bo, e) for e in estudiantes],
    "rango en Boston con estrategas": [rango(bo_est, e) for e in estudiantes],
})
print(comparacion.groupby("sofisticado").mean().round(2))

# %% [markdown]
# **Lectura para la clase:**
# - Boston con todos sinceros puede mostrar MÁS estudiantes en su primera opción que Gale-Shapley.
#   Por eso los gobiernos lo adoran en los informes. Pero tiene envidias justificadas (no es estable).
# - Cuando algunas familias aprenden a jugar, Boston premia a las sofisticadas y castiga a las
#   ingenuas, que suelen ser las de menos información. Ese fue el argumento que convenció a Boston
#   de cambiar a Gale-Shapley en 2005 (Abdulkadiroğlu, Pathak, Roth y Sönmez).
# - Gale-Shapley no tiene envidias justificadas y nadie gana mintiendo: el reporte sincero es seguro.
