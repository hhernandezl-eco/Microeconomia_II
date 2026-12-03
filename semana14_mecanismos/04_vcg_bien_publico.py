# %% [markdown]
# # Semana 14 · ¿Cómo decidir un bien público sin que nadie mienta? El mecanismo de Clarke (VCG)
#
# Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso
#
# **Problema (Samuelson, 1954):** si preguntamos cuánto vale un bien público y luego cobramos según
# la respuesta, todos dicen que vale poco (polizón). Si no cobramos, todos dicen que vale mucho.
#
# **Solución de Clarke (1971) y Groves (1973):**
# 1. Cada persona reporta su valor neto `u_i` (lo que vale para ella menos su cuota del costo).
# 2. Se hace el proyecto si la suma de reportes es >= 0 (decisión eficiente).
# 3. Solo paga impuesto quien es **pivotal**: quien cambia la decisión con su reporte. Paga el daño
#    que le causa a los demás: `|suma de los otros|`.
# Resultado: decir la verdad es una estrategia dominante. Costo: sobra plata que no se puede
# devolver sin dañar los incentivos (Green y Laffont, 1977).
#
# **Actividad en clase:** "¿Usamos 20 minutos de la próxima clase para un repaso del examen o para
# avanzar en el tema?" Cada estudiante reporta en fichas (puntos imaginarios, -10 a +10) cuánto
# prefiere el repaso.

# %% Librerías
import numpy as np
import pandas as pd


def clarke(reportes: pd.Series) -> tuple[bool, pd.Series]:
    """Decisión eficiente e impuesto de Clarke de cada persona."""
    total = reportes.sum()
    decision = total >= 0
    impuestos = {}
    for i, u in reportes.items():
        otros = total - u
        decision_sin_i = otros >= 0
        impuestos[i] = abs(otros) if decision_sin_i != decision else 0.0
    return decision, pd.Series(impuestos)


# %% Ejemplo de pizarra (5 personas)
ejemplo = pd.Series({"Ana": 6, "Beto": -2, "Caro": -3, "Dani": -4, "Eli": 5})
hacer, imp = clarke(ejemplo)
print("Reportes:", ejemplo.to_dict())
print("¿Se hace el proyecto?", "sí" if hacer else "no", "| suma =", ejemplo.sum())
print("Impuestos de Clarke:", imp.to_dict())

# %% [markdown]
# Lectura: la suma es +2, se hace el proyecto. ¿Quién es pivotal? Ana: sin ella la suma sería -4
# (no se haría), así que paga 4. Eli: sin él la suma sería -3, paga 3. Los demás no cambian nada.
# ¿Le conviene a Ana exagerar y decir +20? No: si el proyecto ya se hace, su pago no depende de su
# reporte. ¿Y decir +1? Entonces el proyecto no se haría y perdería 6 - 4 = 2. Verdad = mejor.

# %% Verificación: nadie gana mintiendo (búsqueda exhaustiva sobre reportes posibles)
def utilidad(i, verdad, reporte, otros):
    r = otros.copy()
    r[i] = reporte
    hacer, imp = clarke(r)
    return (verdad if hacer else 0) - imp[i]


mejor_mentira = 0.0
for i, verdad in ejemplo.items():
    u_verdad = utilidad(i, verdad, verdad, ejemplo)
    for mentira in np.arange(-20, 21):
        mejor_mentira = max(mejor_mentira, utilidad(i, verdad, mentira, ejemplo) - u_verdad)
print("Máxima ganancia por mentir en el ejemplo:", mejor_mentira, "(debe ser 0)")

# %% Datos del salón (si existen)
from pathlib import Path

for base in [Path.cwd(), *Path.cwd().parents]:
    archivo = base / "datos" / "vcg_salon.csv"     # columnas: estudiante, reporte
    if archivo.exists():
        salon = pd.read_csv(archivo, encoding="utf-8-sig").set_index("estudiante")["reporte"]
        hacer, imp = clarke(salon)
        print("Salón -> proyecto:", "sí" if hacer else "no", "| suma:", salon.sum(),
              "| pivotales:", imp[imp > 0].to_dict(), "| plata que sobra:", imp.sum())
        break
