# %% [markdown]
# # Semana 14 · Experimento de subastas en el aula
#
# Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso
#
# **Antes de clase:** el profesor genera las tarjetas de valores (paso 1) y las imprime.
# **En clase:** mesas de 3 personas (los mismos 10 grupos del examen). Cada quien recibe una tarjeta con su valor (privado, entre 0 y 100)
# y escribe su puja en un papel. Ronda A: primer precio. Ronda B: segundo precio (con valores nuevos).
# **Después:** se digitan las pujas en `datos/experimento_subastas.csv` y se corre el paso 2.
#
# Predicciones teóricas con 3 postores neutrales al riesgo:
# - Primer precio: pujar 2/3 del valor (`b = v (n-1)/n`).
# - Segundo precio: pujar exactamente el valor.
# - Recaudo esperado igual en ambas: 100 (n-1)/(n+1) = 50.
#
# En laboratorios reales (Kagel y Levin) la gente suele pujar MÁS que la teoría en primer precio
# (aversión al riesgo) y también algo más que su valor en segundo precio. ¿Pasa en nuestro salón?

# %% Librerías y rutas
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)
import matplotlib.pyplot as plt


def carpeta_datos() -> Path:
    try:
        inicio = [Path(__file__).resolve().parent]
    except NameError:
        inicio = []
    inicio.append(Path.cwd())
    for base in inicio:
        for p in [base, *base.parents]:
            if (p / "datos").is_dir():
                return p / "datos"
    raise FileNotFoundError("No encuentro la carpeta 'datos'.")


DATOS = carpeta_datos()
N_MESA = 3

# %% Paso 1: generar tarjetas de valores (para imprimir)
# Las tarjetas de la clase del 10 de diciembre ya están impresas y su plantilla no se publica.
# Si ya existe una plantilla en datos/, no se sobrescribe. Para su propio experimento, cambie la semilla.
SEMILLA_TARJETAS = 2026


def generar_tarjetas(n_estudiantes: int = 30, semilla: int = SEMILLA_TARJETAS) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    filas = []
    for ronda, formato in [("A", "primer precio"), ("B", "segundo precio")]:
        for i in range(n_estudiantes):
            filas.append({"ronda": ronda, "formato": formato, "mesa": i // N_MESA + 1,
                          "estudiante": i + 1, "valor": int(rng.integers(0, 101)), "puja": np.nan})
    return pd.DataFrame(filas)


plantilla = DATOS / "experimento_subastas_plantilla.csv"
if plantilla.exists():
    tarjetas = pd.read_csv(plantilla, encoding="utf-8-sig")
    print(f"Uso la plantilla que ya existe: {plantilla}")
else:
    tarjetas = generar_tarjetas()
    tarjetas.to_csv(plantilla, index=False, encoding="utf-8-sig")
    print(f"Plantilla con valores guardada en {plantilla}. Llene la columna 'puja' y guárdela como "
          "'experimento_subastas.csv'.")

# %% Paso 2: cargar las pujas (si aún no hay datos reales, se simulan para probar el código)
archivo = DATOS / "experimento_subastas.csv"
if archivo.exists():
    exp = pd.read_csv(archivo, encoding="utf-8-sig")
    print("Usando datos REALES del salón.")
else:
    rng = np.random.default_rng(1)
    exp = tarjetas.copy()
    teoria = np.where(exp["formato"] == "primer precio", exp["valor"] * (N_MESA - 1) / N_MESA, exp["valor"])
    exp["puja"] = np.clip(teoria + rng.normal(4, 6, len(exp)), 0, None).round()   # "humanos" simulados
    print("OJO: datos SIMULADOS (todavía no existe experimento_subastas.csv).")

# %% Paso 3: resultados por mesa
def resultado_mesa(g: pd.DataFrame) -> pd.Series:
    g = g.sort_values("puja", ascending=False)
    ganador = g.iloc[0]
    precio = ganador["puja"] if ganador["formato"] == "primer precio" else g.iloc[1]["puja"]
    return pd.Series({"ganador": int(ganador["estudiante"]), "valor ganador": ganador["valor"],
                      "precio": precio, "ganancia ganador": ganador["valor"] - precio,
                      "¿ganó el de mayor valor?": ganador["valor"] == g["valor"].max()})


mesas = exp.groupby(["formato", "mesa"]).apply(resultado_mesa)
print(mesas)

# %% Paso 4: comparar con la teoría
# Pendiente de la recta puja = k * valor (mínimos cuadrados por el origen): más estable que
# promediar cocientes, que explotan cuando el valor es casi cero.
pendiente = exp.groupby("formato").apply(lambda g: (g["valor"] * g["puja"]).sum() / (g["valor"] ** 2).sum())
resumen = pd.DataFrame({
    "puja/valor estimado (pendiente)": pendiente,
    "puja/valor teórico": pd.Series({"primer precio": (N_MESA - 1) / N_MESA, "segundo precio": 1.0}),
    "recaudo promedio por mesa": mesas.groupby(level=0)["precio"].mean(),
    "recaudo teórico": 100 * (N_MESA - 1) / (N_MESA + 1),
    "% asignaciones eficientes": 100 * mesas.groupby(level=0)["¿ganó el de mayor valor?"].mean(),
}).round(2)
print(resumen)

# %% Paso 5: gráfica puja vs. valor
fig, ax = plt.subplots(figsize=(6.5, 4), dpi=200)
colores = {"primer precio": "#2A5FA8", "segundo precio": "#B58500"}
for formato, g in exp.groupby("formato"):
    ax.scatter(g["valor"], g["puja"], s=36, color=colores[formato], label=formato, alpha=0.85,
               edgecolor="white", linewidth=0.8)
v = np.linspace(0, 100, 2)
ax.plot(v, v, color="#B58500", lw=1.5, ls="--", label="teoría segundo precio: puja = valor")
ax.plot(v, v * (N_MESA - 1) / N_MESA, color="#2A5FA8", lw=1.5, ls="--", label="teoría primer precio: puja = 2/3 valor")
ax.set_xlabel("Valor (tarjeta)")
ax.set_ylabel("Puja")
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(DATOS.parent / "figuras" / "s14_experimento_aula.png")
