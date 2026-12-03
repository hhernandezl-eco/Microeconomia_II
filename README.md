# Microeconomia_II

Este repositorio contiene los scripts y datos necesarios para la réplica de los laboratorios y construcción del proyecto final de problemas aplicados del equilibrio general.

## Laboratorio · Microeconomía II · Semanas 13 a 15

Prof. Hernando Hernández Lasso · UNAL · 2026-II

Código y datos para las clases del 3, 10 y 15 de diciembre y para el examen final (caso de estudio).

## Cómo empezar

1. Instale [Positron](https://positron.posit.co) y Python 3.9 o superior.
2. Instale los paquetes:
   ```
   pip install numpy scipy pandas matplotlib openpyxl networkx requests
   ```
3. Descargue este repositorio: botón verde *Code* → *Download ZIP*, y descomprímalo (o clónelo con `git clone`).
4. En Positron: *File → Open Folder* y escoja la carpeta descargada (`Microeconomia_II-main` si bajó el ZIP).
5. Abra un script y ejecútelo celda por celda (cada celda empieza con `# %%`).

## Estructura

| Carpeta | Contenido |
|---|---|
| `semana13_egc/` | `01_mcs_dane.py` agrega la Matriz de Contabilidad Social del DANE a 4 sectores; `02_modelo_egc.py` calibra un modelo de equilibrio general computable y simula choques; `03_que_paso.py` compara con el PIB por actividad del DANE. |
| `semana14_mecanismos/` | `01_subastas.py` (equivalencia de ingresos, reserva, maldición del ganador, subastas aguas abajo); `02_experimento_aula.py` (tarjetas y análisis del experimento); `03_secop_subasta_inversa.py` (compras públicas del SECOP II); `04_vcg_bien_publico.py` (mecanismo de Clarke). |
| `semana15_emparejamiento/` | `emparejamiento.py` (librería: aceptación diferida, Boston, dictadura serial, Top Trading Cycles, envidias justificadas); `02_escuelas_simuladas.py`; `03_rinones.py`; `04_admision_centralizada.py`. |
| `datos/` | Archivos del DANE (MCS 2015 y 2021, PIB por actividad) y resultados que generan los scripts. |
| `figuras/` | Gráficas que generan los scripts (las usan las presentaciones). |

## Orden recomendado

- **EGC:** `01` → `02` → `03`. Para su proyecto, cambie el diccionario de sectores en `01` (por ejemplo, separe el café) y el escenario en `02` (`escenario(pw={...})`, `escenario(A={...})`, `escenario(tc={...})`, `resolver(base, salario_fijo=...)`).
- **Mecanismos:** `01` para la teoría; luego el script de sus datos (`02` si hacen experimento, `03` para el SECOP).
- **Emparejamiento:** lea `emparejamiento.py` y corra `02`, `03` o `04` según su proyecto.

## Fuentes de datos

- DANE, Matriz de Contabilidad Social 2015 y 2021 (base 2015): <https://www.dane.gov.co/index.php/estadisticas-por-tema/cuentas-nacionales/cuentas-nacionales-anuales/matrices-complementarias>. El original de 2015 es `.xls`; aquí está también convertido a `.xlsx`.
- DANE, PIB por el enfoque de la producción, precios constantes (anexo del tercer trimestre de 2026): <https://www.dane.gov.co/index.php/estadisticas-por-tema/cuentas-nacionales/cuentas-nacionales-trimestrales/pib-informacion-tecnica>
- SECOP II, Procesos de Contratación (datos.gov.co, `p6dx-8zbt`): <https://www.datos.gov.co/Gastos-Gubernamentales/SECOP-II-Procesos-de-Contrataci-n/p6dx-8zbt>. El script `03_secop_subasta_inversa.py` descarga la muestra la primera vez que se corre (requiere internet)
- Sistema de Admisión Escolar de Chile (datos abiertos del Mineduc): <https://datosabiertos.mineduc.cl/sistema-de-admision-escolar-sae/>

## Nota importante

- Las frecuencias de grupos sanguíneos de `03_rinones.py` son ilustrativas: un proyecto debe reemplazarlas por cifras oficiales citadas.
