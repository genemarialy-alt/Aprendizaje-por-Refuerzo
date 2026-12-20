# -*- coding: utf-8 -*-
"""
TAREA COMPLEMENTARIA 3 — APRENDIZAJE POR REFUERZO
Ejecuta las tres partes en orden y consolida los resultados:

    Parte A: diagnóstico y corrección del agente roto en CartPole-v1
    Parte B: Q-Learning tabular en MountainCar-v0
    Parte C: entorno propio de inventario en Python puro + Q-Learning

Salidas:
    figuras/     -> 01..07 figuras PNG
    resultados/  -> CSV, JSON y Q-tables (.npy) de cada parte

Ejecución:
    python main.py
"""

import json
import os
import time

from parte_a_diagnostico import main as ejecutar_parte_a
from parte_b_mountaincar import main as ejecutar_parte_b
from parte_c_entorno_propio import main as ejecutar_parte_c

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_RES = os.path.join(BASE, "resultados")


def main():
    t0 = time.time()
    os.makedirs(DIR_RES, exist_ok=True)

    print("\n" + "#" * 72)
    print("# TAREA 3 — APRENDIZAJE POR REFUERZO: EJECUCIÓN COMPLETA")
    print("#" * 72 + "\n")
    res_a = ejecutar_parte_a()
    print()
    res_b = ejecutar_parte_b()
    print()
    res_c = ejecutar_parte_c()

    # Consolidado de las tres partes (copia; cada parte ya guardó su JSON)
    with open(os.path.join(DIR_RES, "parte_a_resultados.json"), encoding="utf-8") as f:
        a = json.load(f)
    with open(os.path.join(DIR_RES, "parte_b_resultados.json"), encoding="utf-8") as f:
        b = json.load(f)
    with open(os.path.join(DIR_RES, "parte_c_resultados.json"), encoding="utf-8") as f:
        c = json.load(f)
    with open(os.path.join(DIR_RES, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump({"parte_a": a, "parte_b": b, "parte_c": c}, f,
                  ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print(f"TAREA 3 COMPLETADA en {time.time() - t0:.1f} s. "
          f"Resultados en: {DIR_RES}")
    print("=" * 72)


if __name__ == "__main__":
    main()
