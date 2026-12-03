"""
Semana 15 · Librería de algoritmos de emparejamiento (mercados sin precios)

Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso

Convenciones (iguales para todos los algoritmos):
- `pref_estudiantes[e]`: lista ordenada de escuelas que el estudiante e acepta (la primera es la favorita).
- `prioridad[s]`: lista ordenada de estudiantes según la prioridad de la escuela s
  (puede incluir a todos; quien no aparece no es aceptable para s).
- `cupos[s]`: número de cupos de la escuela s.
- Resultado: diccionario {estudiante: escuela o None}.

Algoritmos:
- `aceptacion_diferida`  Gale y Shapley (1962). Estable y a prueba de mentiras para quien propone.
- `aceptacion_diferida_colegios`  La misma idea, pero proponen los colegios.
- `boston`               Mecanismo de Boston (aceptación inmediata). No es estable ni a prueba de mentiras.
- `dictadura_serial`     Cada quien escoge en orden (p. ej., audiencias de escogencia de plaza docente).
- `ttc`                  Top Trading Cycles de Shapley y Scarf (1974): intercambios con dotaciones.

Diagnósticos:
- `envidia_justificada`  Parejas (estudiante, escuela) que preferirían estar juntos y tienen derecho.
- `resumen`              % en su primera opción, rango promedio, sin asignar, envidias justificadas.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


def _rango(prioridad: dict) -> dict:
    """Convierte listas de prioridad en diccionarios {escuela: {estudiante: posición}}."""
    return {s: {e: k for k, e in enumerate(lista)} for s, lista in prioridad.items()}


def aceptacion_diferida(pref_estudiantes: dict, prioridad: dict, cupos: dict, traza: bool = False) -> dict:
    """Gale-Shapley con estudiantes que proponen.

    Ronda a ronda: cada estudiante libre propone a su siguiente opción; cada escuela RETIENE
    (sin aceptar definitivamente) a los mejores según su prioridad hasta llenar cupos y rechaza al resto.
    Termina cuando nadie libre tiene a quién proponer.
    """
    rango = _rango(prioridad)
    siguiente = {e: 0 for e in pref_estudiantes}
    retenidos = {s: [] for s in cupos}
    libres = deque(pref_estudiantes)
    ronda = 0
    while libres:
        ronda += 1
        e = libres.popleft()
        lista = pref_estudiantes[e]
        if siguiente[e] >= len(lista):
            continue                                       # agotó su lista: queda sin asignar
        s = lista[siguiente[e]]
        siguiente[e] += 1
        if e not in rango.get(s, {}):
            libres.append(e)                               # la escuela no lo acepta
            continue
        retenidos[s].append(e)
        retenidos[s].sort(key=lambda x: rango[s][x])
        if len(retenidos[s]) > cupos[s]:
            rechazado = retenidos[s].pop()                 # sale el de menor prioridad
            libres.append(rechazado)
            if traza:
                print(f"  {e} propone a {s}; {s} rechaza a {rechazado}")
        elif traza:
            print(f"  {e} propone a {s}; {s} lo retiene")
    asignacion = {e: None for e in pref_estudiantes}
    for s, lista in retenidos.items():
        for e in lista:
            asignacion[e] = s
    return asignacion


def aceptacion_diferida_colegios(pref_estudiantes: dict, prioridad: dict, cupos: dict) -> dict:
    """Gale-Shapley con colegios que proponen: cada colegio ofrece cupos a sus estudiantes de mayor
    prioridad que aún no lo han rechazado; cada estudiante retiene la mejor oferta y rechaza las demás.
    Da la asignación estable que más prefieren los colegios (y la que menos prefieren los estudiantes)."""
    rango_e = {e: {s: k for k, s in enumerate(lista)} for e, lista in pref_estudiantes.items()}
    siguiente = {s: 0 for s in cupos}
    tiene = {e: None for e in pref_estudiantes}
    ocupados = {s: set() for s in cupos}
    hubo_cambio = True
    while hubo_cambio:
        hubo_cambio = False
        for s in cupos:
            while len(ocupados[s]) < cupos[s] and siguiente[s] < len(prioridad[s]):
                e = prioridad[s][siguiente[s]]
                siguiente[s] += 1
                hubo_cambio = True
                if s not in rango_e.get(e, {}):
                    continue                               # el estudiante no acepta ese colegio
                actual = tiene[e]
                if actual is None or rango_e[e][s] < rango_e[e][actual]:
                    if actual is not None:
                        ocupados[actual].discard(e)        # libera el cupo que tenía
                    tiene[e] = s
                    ocupados[s].add(e)
    return tiene


def boston(pref_estudiantes: dict, prioridad: dict, cupos: dict) -> dict:
    """Aceptación inmediata: en la ronda k, las escuelas con cupo aceptan DEFINITIVAMENTE a quienes
    las pusieron k-ésimas, por prioridad. Quien no queda pasa a su siguiente opción en la ronda k+1."""
    rango = _rango(prioridad)
    libres_cupos = dict(cupos)
    asignacion = {e: None for e in pref_estudiantes}
    pendientes = set(pref_estudiantes)
    k = 0
    max_largo = max((len(v) for v in pref_estudiantes.values()), default=0)
    while pendientes and k < max_largo:
        solicitudes = {}
        for e in pendientes:
            if k < len(pref_estudiantes[e]):
                solicitudes.setdefault(pref_estudiantes[e][k], []).append(e)
        for s, lista in solicitudes.items():
            lista = [e for e in lista if e in rango.get(s, {})]
            lista.sort(key=lambda x: rango[s][x])
            for e in lista[: libres_cupos.get(s, 0)]:
                asignacion[e] = s
            libres_cupos[s] = max(0, libres_cupos.get(s, 0) - len(lista))
        pendientes = {e for e in pendientes if asignacion[e] is None}
        k += 1
    return asignacion


def dictadura_serial(orden: list, pref_estudiantes: dict, cupos: dict) -> dict:
    """Cada quien, en el orden dado (mérito, sorteo...), toma su mejor opción con cupo."""
    restantes = dict(cupos)
    asignacion = {e: None for e in pref_estudiantes}
    for e in orden:
        for s in pref_estudiantes[e]:
            if restantes.get(s, 0) > 0:
                asignacion[e] = s
                restantes[s] -= 1
                break
    return asignacion


def ttc(preferencias: dict) -> dict:
    """Top Trading Cycles (mercado de vivienda de Shapley y Scarf).

    Cada agente es dueño de un objeto (con su mismo nombre) y ordena los objetos de los demás.
    Cada agente apunta al dueño de su objeto favorito entre los que quedan; siempre hay al menos un
    ciclo; quienes están en un ciclo intercambian y salen. Se repite. Devuelve {agente: objeto recibido}.
    """
    restantes = set(preferencias)
    asignacion = {}
    while restantes:
        apunta = {}
        for a in restantes:
            favorito = next((o for o in preferencias[a] if o in restantes), a)
            apunta[a] = favorito
        # buscar un ciclo siguiendo las flechas desde cualquier agente
        a = next(iter(restantes))
        visto = []
        while a not in visto:
            visto.append(a)
            a = apunta[a]
        ciclo = visto[visto.index(a):]
        for x in ciclo:
            asignacion[x] = apunta[x]
        restantes -= set(ciclo)
    return asignacion


def envidia_justificada(asignacion: dict, pref_estudiantes: dict, prioridad: dict, cupos: dict) -> list:
    """Pares (e, s) que bloquean: e prefiere s a lo que tiene y s tiene cupo libre o tiene a
    alguien con menos prioridad que e. Una asignación sin pares así es ESTABLE."""
    rango = _rango(prioridad)
    ocupantes = {s: [x for x, t in asignacion.items() if t == s] for s in cupos}
    pares = []
    for e, prefs in pref_estudiantes.items():
        actual = asignacion[e]
        mejores = prefs[: prefs.index(actual)] if actual in prefs else prefs
        for s in mejores:
            if e not in rango.get(s, {}):
                continue
            if len(ocupantes[s]) < cupos[s] or any(rango[s][x] > rango[s][e] for x in ocupantes[s]):
                pares.append((e, s))
    return pares


def resumen(asignacion: dict, pref_estudiantes: dict, prioridad: dict, cupos: dict,
            pref_verdaderas: dict | None = None) -> pd.Series:
    """Indicadores evaluados con las preferencias VERDADERAS (si se reportaron otras, páselas aparte)."""
    verdad = pref_verdaderas or pref_estudiantes
    rangos = []
    for e, s in asignacion.items():
        if s is not None and s in verdad[e]:
            rangos.append(verdad[e].index(s) + 1)
    n = len(asignacion)
    return pd.Series({
        "% en su primera opción": 100 * sum(r == 1 for r in rangos) / n,
        "% en sus 3 primeras": 100 * sum(r <= 3 for r in rangos) / n,
        "rango promedio (asignados)": float(np.mean(rangos)) if rangos else np.nan,
        "% sin asignar": 100 * sum(s is None for s in asignacion.values()) / n,
        "envidias justificadas": len(envidia_justificada(asignacion, verdad, prioridad, cupos)),
    })
