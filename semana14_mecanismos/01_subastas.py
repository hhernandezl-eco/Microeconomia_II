# %% [markdown]
# # Semana 14 · Subastas: teoría que se puede simular
#
# Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso
#
# Cinco experimentos de computador, cada uno con una predicción teórica que el código verifica:
#
# 1. **Primer precio vs. segundo precio.** En la de segundo precio conviene pujar lo que uno valora;
#    en la de primer precio conviene "sombrear" la puja. Y aun así, en promedio, recaudan lo mismo
#    (equivalencia de ingresos: Vickrey 1961; Myerson 1981).
# 2. **Más competidores, más recaudo.** El precio se acerca al valor más alto cuando hay más postores.
# 3. **Precio de reserva.** Con pocos postores, un precio mínimo bien puesto sube el recaudo.
#    Con UN solo postor, la subasta recauda exactamente la reserva (caso Isagén, 2016).
# 4. **Maldición del ganador.** Cuando el objeto vale lo mismo para todos pero nadie sabe cuánto,
#    quien gana es quien más se equivocó hacia arriba.
# 5. **Subastas "aguas abajo".** Si los ganadores luego compiten en un mercado (telecomunicaciones),
#    el Estado enfrenta un dilema: más licencias = menos recaudo pero más bienestar del consumidor.
#
# Supuesto de trabajo: valores privados independientes, uniformes entre 0 y 100.

# %% Librerías
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)
import matplotlib.pyplot as plt

rng = np.random.default_rng(20261210)   # semilla = fecha de la clase: todos obtienen lo mismo
VMAX = 100.0
SIMULACIONES = 100_000


def carpeta_figuras() -> Path:
    try:
        inicio = [Path(__file__).resolve().parent]
    except NameError:
        inicio = []
    inicio.append(Path.cwd())
    for base in inicio:
        for p in [base, *base.parents]:
            if (p / "datos").is_dir():
                (p / "figuras").mkdir(exist_ok=True)
                return p / "figuras"
    return Path.cwd()


FIG = carpeta_figuras()

# %% [markdown]
# ## 1. Primer precio vs. segundo precio
#
# - **Segundo precio (Vickrey):** gana la puja más alta y paga la SEGUNDA puja. Pujar el valor
#   verdadero es una estrategia dominante: pujar más arriesga pagar de más; pujar menos arriesga perder.
# - **Primer precio:** gana la más alta y paga SU puja. Con n postores y valores uniformes, el
#   equilibrio es pujar `b(v) = v (n-1)/n`: con 2 postores, la mitad de lo que uno valora.

# %% Simulación 1
def subasta(valores: np.ndarray, formato: str, reserva: float = 0.0):
    """valores: matriz (simulaciones x n). Devuelve (recaudo, ¿se vendió?, ¿ganó el de mayor valor?)."""
    n = valores.shape[1]
    if formato == "segundo":
        pujas = valores.copy()
    elif formato == "primero":
        # equilibrio con reserva r (valores uniformes en [0, VMAX]):  b(v) = v - (v^n - r^n) / (n v^(n-1))
        v = np.maximum(valores, 1e-12)
        pujas = np.where(valores >= reserva, v - (v ** n - reserva ** n) / (n * v ** (n - 1)), 0.0)
    else:
        raise ValueError(formato)
    orden = np.sort(pujas, axis=1)
    alta = orden[:, -1]
    segunda = orden[:, -2] if n > 1 else np.zeros(len(valores))
    vendio = valores.max(axis=1) >= reserva
    if formato == "segundo":
        precio = np.maximum(segunda, reserva)
    else:
        precio = alta
    recaudo = np.where(vendio, precio, 0.0)
    eficiente = np.argmax(pujas, axis=1) == np.argmax(valores, axis=1)
    return recaudo, vendio, eficiente


filas = []
for n in [1, 2, 3, 5, 10]:
    vals = rng.uniform(0, VMAX, size=(SIMULACIONES, n))
    for formato in ["primero", "segundo"]:
        rec, _, ef = subasta(vals, formato)
        filas.append({"postores": n, "formato": formato, "recaudo promedio": rec.mean(),
                      "teoría": VMAX * (n - 1) / (n + 1), "% eficiente": 100 * ef.mean()})
tabla1 = pd.DataFrame(filas).round(2)
print(tabla1.pivot(index="postores", columns="formato", values="recaudo promedio").assign(
    teoría=tabla1.groupby("postores")["teoría"].first()))

# %% [markdown]
# **Lectura:** las dos columnas coinciden con la teoría `100 (n-1)/(n+1)`. Las reglas son distintas,
# las pujas son distintas, pero el recaudo esperado es el mismo. Eso es la equivalencia de ingresos.
# Ojo con n = 1: sin competencia y sin reserva, la subasta no recauda nada.

# %% [markdown]
# ## 2. Distribución del recaudo con 3 postores (¿cuál formato es más riesgoso para el vendedor?)

# %% Figura 1
vals = rng.uniform(0, VMAX, size=(SIMULACIONES, 3))
r1, _, _ = subasta(vals, "primero")
r2, _, _ = subasta(vals, "segundo")
fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
bins = np.linspace(0, 100, 41)
ax.hist(r2, bins=bins, color="#B58500", alpha=0.85, label=f"Segundo precio (promedio {r2.mean():.1f})")
ax.hist(r1, bins=bins, color="#2A5FA8", alpha=0.75, label=f"Primer precio (promedio {r1.mean():.1f})")
ax.set_xlabel("Recaudo del vendedor")
ax.set_ylabel("Número de subastas simuladas")
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "s14_equivalencia_ingresos.png")
print(f"Desviación estándar: primer precio {r1.std():.1f}, segundo precio {r2.std():.1f}")

# %% [markdown]
# Mismo promedio, distinto riesgo: la de segundo precio dispersa más el recaudo.

# %% [markdown]
# ## 3. Precio de reserva: ¿cuánto pedir como mínimo?
#
# Con valores uniformes en [0, 100], la reserva óptima es 50 sin importar cuántos postores haya
# (Myerson, 1981). Paradoja útil: a veces conviene arriesgarse a NO vender.

# %% Simulación 3
filas = []
for n in [1, 2, 5]:
    vals = rng.uniform(0, VMAX, size=(SIMULACIONES, n))
    for r in [0, 25, 50, 75]:
        rec, vendio, _ = subasta(vals, "segundo", reserva=r)
        filas.append({"postores": n, "reserva": r, "recaudo promedio": rec.mean(),
                      "% de veces que no se vende": 100 * (1 - vendio.mean())})
tabla3 = pd.DataFrame(filas).round(1)
print(tabla3.pivot(index="reserva", columns="postores", values="recaudo promedio"))

# %% [markdown]
# **Caso Isagén (13 de enero de 2016).** Al retirarse Colbún, Brookfield fue el único proponente y
# ofreció el precio mínimo fijado por el Gobierno (6,49 billones de pesos). Con un solo postor la
# subasta no "descubre" precio: el recaudo lo decide la reserva. Por eso la reserva es la decisión
# de diseño más importante cuando se espera poca competencia.

# %% [markdown]
# ## 4. La maldición del ganador (valor común)
#
# Un frasco con monedas vale V para todos. Cada postor ve una estimación ruidosa: `s_i = V + error`.
# Si cada uno puja su estimación, gana el que más sobreestimó... y pierde plata en promedio.

# %% Simulación 4
V = 50.0
filas = []
for n in [2, 5, 10, 20]:
    s = V + rng.normal(0, 10, size=(SIMULACIONES, n))
    puja_ingenua = s                                       # pujar lo que uno cree que vale
    ganador = puja_ingenua.max(axis=1)                     # primer precio: paga su puja
    filas.append({"postores": n, "estimación promedio": s.mean(),
                  "pago promedio del ganador": ganador.mean(),
                  "ganancia promedio del ganador": (V - ganador).mean()})
print(pd.DataFrame(filas).round(2))

# %% [markdown]
# Lectura: cada estimación individual es correcta en promedio (≈ 50), pero el GANADOR pierde, y
# pierde más entre más competidores haya. Moraleja: en valor común hay que pujar por debajo de la
# propia estimación, más aún cuanto más postores hay. Experimento clásico: Bazerman y Samuelson (1983).

# %% [markdown]
# ## 5. Subastas aguas abajo: licencias que luego compiten (espectro, telecomunicaciones)
#
# El Estado vende N licencias. Los ganadores compiten à la Cournot con demanda `P = a - Q` y costo
# marginal c. Si hay muchos interesados, cada licencia se vende por la ganancia que dará.
# - Ganancia de cada firma: `((a-c)/(N+1))^2`  → recaudo del Estado ≈ N veces eso.
# - Cantidad total: `Q = N (a-c)/(N+1)` → excedente del consumidor `Q^2 / 2`.

# %% Simulación 5
a, c = 100.0, 20.0
filas = []
for N in [1, 2, 3, 4, 6]:
    pi = ((a - c) / (N + 1)) ** 2
    Q = N * (a - c) / (N + 1)
    filas.append({"licencias": N, "precio al consumidor": a - Q, "recaudo del Estado": N * pi,
                  "excedente del consumidor": Q ** 2 / 2, "bienestar total": N * pi + Q ** 2 / 2})
aguas = pd.DataFrame(filas).round(0)
print(aguas)

fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
ax.plot(aguas["licencias"], aguas["recaudo del Estado"], "o-", color="#2A5FA8", lw=2, ms=7,
        label="Recaudo del Estado")
ax.plot(aguas["licencias"], aguas["excedente del consumidor"], "s-", color="#007D4A", lw=2, ms=7,
        label="Excedente del consumidor")
ax.set_xlabel("Número de licencias subastadas")
ax.set_ylabel("Unidades de bienestar")
ax.set_xticks(aguas["licencias"])
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
ax.grid(axis="y", color="#e5e5e5", lw=0.6)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "s14_aguas_abajo.png")

# %% [markdown]
# **El dilema:** vender un monopolio maximiza el recaudo, pero los consumidores pagan el precio más
# alto. Por eso las subastas de espectro en Colombia ponen topes de espectro por operador,
# obligaciones de cobertura y, a veces, bloques reservados para entrantes: el diseño sacrifica
# recaudo para comprar competencia aguas abajo.
