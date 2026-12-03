# %% [markdown]
# # Semana 13 · Paso 3: ¿qué predijo el modelo y qué pasó en Colombia?
#
# Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso
#
# **Datos.** DANE, PIB por el enfoque de la producción, series encadenadas de volumen,
# año de referencia 2015 (anexo `anex-ProduccionConstantes-IIItrim2026.xlsx`, Cuadro 1):
# https://www.dane.gov.co/index.php/estadisticas-por-tema/cuentas-nacionales/cuentas-nacionales-trimestrales/pib-informacion-tecnica
#
# **Cómo comparar.** El modelo da el efecto del choque *frente a un mundo sin choque*. Los datos
# mezclan el choque con todo lo demás (crecimiento normal, otras noticias). Una comparación sencilla
# y honesta: el crecimiento de cada sector **menos** el crecimiento de toda la economía
# (desempeño relativo). Así quitamos la parte del crecimiento que fue común a todos.
#
# Advertencia técnica: las series encadenadas no son aditivas; sumar sectores es una aproximación.

# %% Librerías y rutas
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)
import openpyxl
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
    raise FileNotFoundError("No encuentro la carpeta 'datos'. Abra la carpeta 'Laboratorio' en Positron.")


DATOS = carpeta_datos()
FIGURAS = DATOS.parent / "figuras"
FIGURAS.mkdir(exist_ok=True)

# %% Leer el PIB trimestral por actividad y sumarlo por años
def pib_anual(ruta: Path) -> pd.DataFrame:
    wb = openpyxl.load_workbook(ruta, read_only=True, data_only=True)
    filas = [list(r) for r in wb["Cuadro 1"].iter_rows(values_only=True)]
    anios, actual = [], None
    for y, q in zip(filas[11], filas[12]):
        if y is not None and str(y).strip()[:4].isdigit():
            actual = str(y).strip()[:4]
        anios.append(actual if q in ("I", "II", "III", "IV") else None)
    datos = {}
    for f in filas[14:29]:
        seccion = (f[1] or f[0] or "").strip()
        nombre = str(f[2]).strip()
        serie = {}
        for i, v in enumerate(f):
            if anios[i] and isinstance(v, (int, float)):
                serie.setdefault(anios[i], []).append(v)
        datos[(seccion, nombre)] = {a: sum(v) for a, v in serie.items() if len(v) == 4}
    df = pd.DataFrame(datos).T
    df.index = [f"{s} {n[:45]}" for s, n in df.index]
    return df


pib = pib_anual(DATOS / "dane_pib" / "anex-ProduccionConstantes-IIItrim2026.xlsx")
print(pib[["2013", "2014", "2015", "2016", "2017", "2018"]].round(0))

# %% [markdown]
# ## Agrupar en los cuatro sectores del modelo y medir 2014 -> 2017

# %% Crecimiento acumulado por sector
def fila(prefijo: str) -> pd.Series:
    return pib.loc[[i for i in pib.index if i.startswith(prefijo)][0]]


agro, mina, ind = fila("A "), fila("B "), fila("C ")
total_va = fila("B.1b Valor agregado")
serv = total_va - agro - mina - ind            # aproximación: el resto de actividades

ini, fin = "2014", "2017"
crec = pd.Series({
    "AGRO": 100 * (agro[fin] / agro[ini] - 1),
    "MIN": 100 * (mina[fin] / mina[ini] - 1),
    "IND": 100 * (ind[fin] / ind[ini] - 1),
    "SERV": 100 * (serv[fin] / serv[ini] - 1),
})
crec_total = 100 * (total_va[fin] / total_va[ini] - 1)
relativo = crec - crec_total
print(f"Valor agregado total {ini}->{fin}: {crec_total:.1f}%")
print(pd.DataFrame({"crecimiento real %": crec.round(1), "menos el total (pp)": relativo.round(1)}))

# %% Crecimiento año por año (para ver la historia completa)
tabla = pd.DataFrame({
    s: 100 * (serie / serie.shift(1) - 1)
    for s, serie in [("AGRO", agro), ("MIN", mina), ("IND", ind), ("SERV", serv), ("TOTAL", total_va)]
}).loc[["2013", "2014", "2015", "2016", "2017", "2018"]].round(1)
print(tabla)

# %% [markdown]
# ## Modelo frente a datos

# %% Comparación
modelo = pd.read_csv(DATOS / "resultado_modelo_petroleo.csv", index_col=0, encoding="utf-8-sig")
pib_modelo = pd.read_csv(DATOS / "resumen_modelo_petroleo.csv", index_col=0, encoding="utf-8-sig").iloc[:, 0]
modelo_rel = modelo["producción real"] - pib_modelo["PIB real (valor agregado a precios base)"]
comp = pd.DataFrame({"Modelo EGC (choque -45%)": modelo_rel.round(1),
                     f"DANE {ini}-{fin}": relativo.round(1)})
comp["¿Acertó la dirección?"] = np.where(np.sign(comp.iloc[:, 0]) == np.sign(comp.iloc[:, 1]), "sí", "NO")
print(comp)
comp.to_csv(DATOS / "comparacion_modelo_datos.csv", encoding="utf-8-sig")

# %% Gráfica para la clase
nombres = {"AGRO": "Agro", "MIN": "Minería", "IND": "Industria", "SERV": "Servicios y\nconstrucción"}
x = np.arange(len(comp))
ancho = 0.38
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
c_mod, c_dat = "#2A5FA8", "#007D4A"
b1 = ax.bar(x - ancho / 2 - 0.01, comp.iloc[:, 0], ancho, color=c_mod, label="Modelo EGC: precio minero -45%")
b2 = ax.bar(x + ancho / 2 + 0.01, comp.iloc[:, 1], ancho, color=c_dat, label=f"DANE: lo que pasó {ini}-{fin}")
ax.axhline(0, color="#555555", linewidth=0.8)
ax.set_xticks(x, [nombres[s] for s in comp.index])
ax.set_ylabel("Crecimiento del sector\nmenos el de toda la economía (pp)")
for barras in (b1, b2):
    for b in barras:
        v = b.get_height()
        ax.annotate(f"{v:+.1f}", (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 3 if v >= 0 else -11), textcoords="offset points",
                    ha="center", fontsize=8, color="#222222")
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
ax.set_axisbelow(True)
ax.set_ylim(min(comp.iloc[:, :2].min()) - 4, max(comp.iloc[:, :2].max()) + 3)
ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(FIGURAS / "s13_modelo_vs_datos.png")
print("Figura guardada en", FIGURAS / "s13_modelo_vs_datos.png")

# %% [markdown]
# ## Para discutir: ¿por qué falló la industria?
#
# El modelo acierta en el agro, en la minería y (casi) en los servicios, pero predice que la
# industria debía despegar y en los datos se quedó atrás. Hipótesis para investigar:
#
# 1. **Venezuela.** El principal comprador de manufacturas colombianas entró en crisis al mismo tiempo.
# 2. **Insumos importados.** Con el dólar caro, a la industria también le subieron los costos.
# 3. **Sustitutos perfectos.** El modelo supone que Colombia vende toda la industria que quiera al
#    precio mundial; en la realidad hay que conseguir clientes, y eso toma años.
# 4. **Otros choques.** La refinería de Cartagena entró a operar y luego hubo desaceleración en 2017.
#
# Cada hipótesis es una pregunta de investigación con datos públicos: ese es el examen final.
