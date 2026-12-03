# %% [markdown]
# # Semana 14 · ¿Más competidores, mejores precios? Subastas inversas del Estado (SECOP II)
#
# Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso
#
# En una **subasta inversa** el Estado compra: los proveedores pujan hacia ABAJO y gana el precio
# más bajo. La teoría predice que, con más proveedores, el precio adjudicado cae (el ganador tiene
# que vencer a más rivales). ¿Se ve eso en las compras públicas de Colombia?
#
# **Datos abiertos.** "SECOP II - Procesos de Contratación", Colombia Compra Eficiente, en datos.gov.co
# (identificador `p6dx-8zbt`, actualización diaria, licencia CC BY-SA 4.0):
# https://www.datos.gov.co/Gastos-Gubernamentales/SECOP-II-Procesos-de-Contrataci-n/p6dx-8zbt
#
# Campos que usamos (nombres de la API):
# - `modalidad_de_contratacion` = "Selección abreviada subasta inversa"
# - `precio_base` (presupuesto oficial) y `valor_total_adjudicacion` (precio final)
# - `proveedores_unicos_con` (proveedores únicos con respuestas: nuestra medida de competencia)
# - `entidad`, `departamento_entidad`, `fecha_de_publicacion_del`, `codigo_principal_de_categoria`
#
# **Advertencias de investigador:** (1) proveedores con respuesta no es exactamente "postores que
# ofertaron"; (2) hay errores de digitación (descuentos negativos o de 99%): hay que limpiar;
# (3) correlación no es causalidad: los contratos con más competidores pueden ser de otro tipo.

# %% Librerías
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)
import matplotlib.pyplot as plt

try:
    import requests
except ImportError:  # pip install requests
    requests = None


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
URL = "https://www.datos.gov.co/resource/p6dx-8zbt.json"
CAMPOS = ["id_del_proceso", "entidad", "departamento_entidad", "fecha_de_publicacion_del",
          "precio_base", "valor_total_adjudicacion", "proveedores_unicos_con",
          "respuestas_al_procedimiento", "codigo_principal_de_categoria", "estado_resumen"]

# %% Paso 1: descargar (requiere internet; tarda unos segundos)
def descargar_secop(limite: int = 20000, desde: str = "2023-01-01") -> pd.DataFrame:
    if requests is None:
        raise ImportError("Instale requests: pip install requests")
    params = {
        "$select": ",".join(CAMPOS),
        "$where": ("modalidad_de_contratacion = 'Selección abreviada subasta inversa' "
                   f"AND fecha_de_publicacion_del >= '{desde}T00:00:00'"),
        "$order": "fecha_de_publicacion_del DESC",
        "$limit": limite,
    }
    r = requests.get(URL, params=params, timeout=120)
    r.raise_for_status()
    return pd.DataFrame(r.json())


archivo = DATOS / "secop_subasta_inversa.csv"
if archivo.exists():
    df = pd.read_csv(archivo, encoding="utf-8-sig")
    print(f"Leyendo copia local: {len(df):,} procesos")
else:
    try:
        df = descargar_secop()
        df.to_csv(archivo, index=False, encoding="utf-8-sig")
        print(f"Descargados {len(df):,} procesos y guardados en {archivo}")
    except Exception as err:  # sin internet: datos simulados para probar el resto del código
        print("No pude descargar SECOP (", err, "). Uso datos SIMULADOS para probar el código.")
        rng = np.random.default_rng(7)
        n = rng.integers(1, 9, 3000)
        base = np.exp(rng.normal(18, 1.2, 3000))
        costo_min = np.array([rng.uniform(0.55, 1.0, k).min() for k in n])
        df = pd.DataFrame({"precio_base": base, "valor_total_adjudicacion": base * costo_min,
                           "proveedores_unicos_con": n, "departamento_entidad": "Simulado"})

# %% Paso 2: limpiar
for c in ["precio_base", "valor_total_adjudicacion", "proveedores_unicos_con"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=["precio_base", "valor_total_adjudicacion", "proveedores_unicos_con"])
df = df[(df["precio_base"] > 1e6) & (df["valor_total_adjudicacion"] > 0) & (df["proveedores_unicos_con"] >= 1)]
df["descuento %"] = 100 * (1 - df["valor_total_adjudicacion"] / df["precio_base"])
df = df[(df["descuento %"] >= 0) & (df["descuento %"] < 90)]     # quitar errores evidentes
df["competidores"] = df["proveedores_unicos_con"].clip(upper=8).astype(int).astype(str).replace("8", "8+")
print(f"Procesos útiles después de limpiar: {len(df):,}")

# %% Paso 3: descuento promedio según número de competidores
tabla = df.groupby("competidores")["descuento %"].agg(["count", "mean", "median"]).round(1)
print(tabla)

# %% Paso 4: una regresión sencilla (log del precio final contra log del presupuesto y competidores)
X = pd.get_dummies(df["competidores"], prefix="n", drop_first=True, dtype=float)
X.insert(0, "log_precio_base", np.log(df["precio_base"]))
X.insert(0, "constante", 1.0)
y = np.log(df["valor_total_adjudicacion"])
beta, *_ = np.linalg.lstsq(X.values, y.values, rcond=None)
print(pd.Series(beta, index=X.columns).round(3))
print("Lectura: el coeficiente de n_k aproxima el cambio porcentual del precio frente a 1 competidor.")

# %% Paso 5: gráfica
fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=200)
orden = sorted(tabla.index, key=lambda s: int(s.rstrip("+")))
ax.bar(orden, tabla.loc[orden, "mean"], color="#2A5FA8", width=0.6)
ax.set_xlabel("Número de proveedores con respuesta")
ax.set_ylabel("Descuento promedio frente al\npresupuesto oficial (%)")
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
fig.tight_layout()
fig.savefig(DATOS.parent / "figuras" / "s14_secop_descuentos.png")

# %% [markdown]
# **Preguntas para el proyecto:** ¿la relación se mantiene dentro de una misma categoría de bien
# (`codigo_principal_de_categoria`)? ¿Cambia por departamento? ¿Hay entidades donde casi siempre
# hay un solo proponente? ¿Qué diría la teoría de la colusión (Porter y Zona) sobre eso?
