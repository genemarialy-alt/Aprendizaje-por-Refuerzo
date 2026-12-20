# -*- coding: utf-8 -*-
"""
PARTE C — Entorno propio de RL en Python puro: gestión de inventario diario.

El entorno (clase EntornoInventario) usa SOLO la biblioteca estándar (math, random).
No importa Gymnasium. numpy/matplotlib/pandas se usan únicamente para graficar y
guardar resultados.

Interfaz exigida:
    reset()  -> estado (int)
    step(a)  -> (estado_siguiente, recompensa, done)

MDP diseñado:
    S: nivel de inventario al inicio del día, entero de 0 a 30 (31 estados).
       El día del episodio (0..29) es un contador interno del entorno que marca
       el final del horizonte; no forma parte del estado tabular.
    A: ACCIONES = (0, 6, 12, 18) unidades a reponer al inicio del día (4 acciones).
    Transición: el pedido llega de inmediato y se limita a la capacidad (30).
       La demanda D del día ~ Poisson(4) truncada en 12 (estocástica).
       stock' = max(0, stock_con_pedido - D).
    R: recompensa diaria (utilidad):
       R = 10 * ventas - (8 * 1[pedido>0] + 5 * pedido_aceptado)
           - 0.5 * stock_final - 4 * ventas_perdidas
       ventas = min(stock_con_pedido, D); ventas_perdidas = D - ventas.
    gamma = 0.95 (descuento). Episodio de 30 días; el final del día 30 es un
       TRUNCAMIENTO (no una terminación real del negocio), por lo que al
       actualizar Q se sigue bootstrapeando con el valor del estado final.

Ejecución:
    python parte_c_entorno_propio.py
"""

import json
import math
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DIR_FIG = os.path.join(BASE, "figuras")
DIR_RES = os.path.join(BASE, "resultados")
for _d in (DIR_FIG, DIR_RES):
    os.makedirs(_d, exist_ok=True)

# Hiperparámetros de Q-Learning para el entorno propio
N_EPISODIOS = 3000
ALPHA = 0.1
GAMMA = 0.95
EPSILON_INICIAL = 1.0
EPS_MIN = 0.05
EPS_DECAY = 0.998
SEMILLA = 42
N_EVAL = 50
ROLLING = 100

COLOR_AZUL = "#2E5496"
COLOR_VERDE = "#1E7145"
COLOR_NARANJA = "#B45309"
COLOR_ROJO = "#B91C1C"
COLOR_MORADO = "#7C3AED"


# ===========================================================================
# 1. ENTORNO (Python puro: math + random)
# ===========================================================================
class EntornoInventario:
    """
    Entorno episódico de reposición diaria de un producto (Python puro).

    Estado: stock entero 0..30 (unidades disponibles al inicio del día).
    Acciones: 0, 6, 12 o 18 unidades a pedir (índices 0..3).
    Recompensa: utilidad diaria (ingresos - costos - penalización por quiebre).
    """

    ACCIONES = (0, 6, 12, 18)
    MAX_STOCK = 30
    STOCK_INICIAL = 12
    DIAS = 30

    PRECIO = 10.0                 # ingreso por unidad vendida
    COSTO_UNITARIO = 5.0          # costo de compra por unidad
    COSTO_FIJO = 8.0              # costo fijo por realizar un pedido
    COSTO_ALMACEN = 0.5           # costo de mantener una unidad en stock al final del día
    PENALIZACION_QUIEBRE = 4.0    # costo por unidad de demanda no satisfecha
    DEMANDA_MAX = 12
    LAMBDA_DEMANDA = 4.0

    def __init__(self, semilla=42, dias=None):
        self.rng = random.Random(semilla)
        self.dias = self.DIAS if dias is None else int(dias)
        # Distribución de demanda: Poisson(4) truncada en 12, normalizada
        pesos = [math.exp(-self.LAMBDA_DEMANDA) * self.LAMBDA_DEMANDA ** k / math.factorial(k)
                 for k in range(self.DEMANDA_MAX + 1)]
        total = sum(pesos)
        self.pesos_demanda = [p / total for p in pesos]
        self.stock = self.STOCK_INICIAL
        self.dia = 0
        self.ultimo = {}

    # --- Interfaz del entorno ---------------------------------------------
    def reset(self):
        """Reinicia el episodio: stock inicial 12, día 0. Retorna el estado."""
        self.stock = self.STOCK_INICIAL
        self.dia = 0
        self.ultimo = {}
        return self.stock

    def step(self, accion):
        """
        Aplica la acción (unidades a pedir: 0, 6, 12 o 18).

        Retorna exactamente la tupla (estado_siguiente, recompensa, done).
        """
        if accion not in self.ACCIONES:
            raise ValueError(f"Acción inválida: {accion}. Válidas: {self.ACCIONES}")

        self.dia += 1
        stock_previo = self.stock

        # El pedido llega de inmediato y no puede superar la capacidad del almacén
        stock_disponible = min(self.MAX_STOCK, stock_previo + accion)
        pedido_efectivo = stock_disponible - stock_previo

        # Demanda aleatoria del día
        demanda = self.rng.choices(range(self.DEMANDA_MAX + 1),
                                   weights=self.pesos_demanda, k=1)[0]
        ventas = min(stock_disponible, demanda)
        ventas_perdidas = demanda - ventas
        stock_final = stock_disponible - ventas

        # Función de recompensa = utilidad del día
        ingreso = self.PRECIO * ventas
        costo_compra = ((self.COSTO_FIJO if pedido_efectivo > 0 else 0.0)
                        + self.COSTO_UNITARIO * pedido_efectivo)
        costo_almacen = self.COSTO_ALMACEN * stock_final
        costo_quiebre = self.PENALIZACION_QUIEBRE * ventas_perdidas
        recompensa = ingreso - costo_compra - costo_almacen - costo_quiebre

        self.stock = stock_final
        self.ultimo = {
            "dia": self.dia, "stock_antes": stock_previo, "accion": accion,
            "pedido_efectivo": pedido_efectivo, "demanda": demanda, "ventas": ventas,
            "perdidas": ventas_perdidas, "stock_despues": stock_final,
            "ingreso": ingreso, "costo_compra": costo_compra,
            "costo_almacen": costo_almacen, "costo_quiebre": costo_quiebre,
            "recompensa": recompensa,
        }
        done = self.dia >= self.dias
        return stock_final, recompensa, done


class EntornoIngenuo(EntornoInventario):
    """
    Versión FALLIDA de la recompensa (iteración de diseño para la pregunta 18).

    Ignora el costo de compra del inventario:
        R_ingenua = 10 * ventas - 0.5 * stock_final - 4 * ventas_perdidas
    El agente aprende a pedir 18 casi todos los días ("inventario gratis"),
    obtiene una recompensa ingenua altísima y pierde dinero en la contabilidad real.
    """

    def step(self, accion):
        if accion not in self.ACCIONES:
            raise ValueError(f"Acción inválida: {accion}. Válidas: {self.ACCIONES}")
        self.dia += 1
        stock_previo = self.stock
        stock_disponible = min(self.MAX_STOCK, stock_previo + accion)
        pedido_efectivo = stock_disponible - stock_previo
        demanda = self.rng.choices(range(self.DEMANDA_MAX + 1),
                                   weights=self.pesos_demanda, k=1)[0]
        ventas = min(stock_disponible, demanda)
        ventas_perdidas = demanda - ventas
        stock_final = stock_disponible - ventas
        # Recompensa ingenua: NO descuenta el costo de compra del pedido
        recompensa = (self.PRECIO * ventas - self.COSTO_ALMACEN * stock_final
                      - self.PENALIZACION_QUIEBRE * ventas_perdidas)
        self.stock = stock_final
        self.ultimo = {"dia": self.dia, "stock_antes": stock_previo, "accion": accion,
                       "pedido_efectivo": pedido_efectivo, "demanda": demanda,
                       "ventas": ventas, "perdidas": ventas_perdidas,
                       "stock_despues": stock_final, "recompensa": recompensa}
        done = self.dia >= self.dias
        return stock_final, recompensa, done


# ===========================================================================
# 2. Q-LEARNING TABULAR
# ===========================================================================
def entrenar_q_learning(clase_entorno=EntornoInventario, n_episodios=N_EPISODIOS,
                        alpha=ALPHA, gamma=GAMMA, eps_decay=EPS_DECAY,
                        eps_min=EPS_MIN, semilla=SEMILLA, verboso=False):
    """
    Q-Learning tabular con política epsilon-greedy.

    Q[s][i] = valor estimado de tener stock `s` y pedir ACCIONES[i].

    Nota sobre el final del episodio (día 30): es un TRUNCAMIENTO, no una
    terminación real; por eso el objetivo siempre incluye gamma * max Q[s2]
    (a diferencia de un estado terminal de verdad, donde se usa solo r).
    """
    env = clase_entorno(semilla=semilla)
    n_estados = EntornoInventario.MAX_STOCK + 1
    n_acciones = len(EntornoInventario.ACCIONES)
    Q = [[0.0] * n_acciones for _ in range(n_estados)]
    rng = random.Random(semilla + 1)
    epsilon = EPSILON_INICIAL
    historial = []

    for ep in range(n_episodios):
        s = env.reset()
        total = 0.0
        done = False
        while not done:
            if rng.random() < epsilon:
                ia = rng.randrange(n_acciones)              # explorar
            else:
                ia = max(range(n_acciones), key=lambda i: Q[s][i])  # explotar
            s2, r, done = env.step(EntornoInventario.ACCIONES[ia])
            objetivo = r + gamma * max(Q[s2])               # bootstrap (truncamiento)
            Q[s][ia] += alpha * (objetivo - Q[s][ia])        # regla de Q-Learning
            s = s2
            total += r
        historial.append(total)
        epsilon = max(eps_min, epsilon * eps_decay)
        if verboso and (ep + 1) % 500 == 0:
            print(f"    episodio {ep + 1:4d} | media últimos 100 = "
                  f"{np.mean(historial[-100:]):7.1f} | epsilon = {epsilon:.3f}")
    return Q, np.array(historial, dtype=float), epsilon


def indice_greedy(Q, s):
    """Acción greedy (índice 0..3) para el estado s."""
    return max(range(len(EntornoInventario.ACCIONES)), key=lambda i: Q[s][i])


def evaluar_politica(funcion_indice, clase_entorno=EntornoInventario, n=N_EVAL,
                     semilla_base=1000):
    """
    Evalúa una política determinista dada por funcion_indice(stock) -> índice de acción
    en n episodios con semillas fijas (mismas demandas para todas las políticas).
    """
    recompensas = []
    for i in range(n):
        env = clase_entorno(semilla=semilla_base + i)
        s = env.reset()
        total, done = 0.0, False
        while not done:
            ia = funcion_indice(s)
            s, r, done = env.step(EntornoInventario.ACCIONES[ia])
            total += r
        recompensas.append(total)
    return np.array(recompensas, dtype=float)


def resumen(recompensas):
    return {
        "media": round(float(recompensas.mean()), 2),
        "desviacion": round(float(recompensas.std(ddof=0)), 2),
        "maxima": round(float(recompensas.max()), 1),
        "minima": round(float(recompensas.min()), 1),
    }


def media_movil(valores, ventana=ROLLING):
    return pd.Series(valores).rolling(ventana, min_periods=ventana).mean().values


# ===========================================================================
# EJECUCIÓN PRINCIPAL
# ===========================================================================
def main():
    print("=" * 72)
    print("PARTE C — ENTORNO PROPIO (Python puro): INVENTARIO DIARIO")
    print("=" * 72)

    # 1. Entrenamiento
    print("\n[1] Entrenando Q-Learning en el entorno propio (3.000 episodios)...")
    Q, hist, eps_final = entrenar_q_learning(verboso=True)
    ma100 = media_movil(hist, ROLLING)
    idx_200 = np.where(ma100 >= 200)[0]
    primer_200 = int(idx_200[0]) + 1 if len(idx_200) else None
    idx_300 = np.where(ma100 >= 300)[0]
    primer_300 = int(idx_300[0]) + 1 if len(idx_300) else None
    print(f"  Recompensa media primeros 100 episodios: {hist[:100].mean():.1f}")
    print(f"  Recompensa media últimos 100 episodios : {hist[-100:].mean():.1f}")
    print(f"  Recompensa media últimos 500 episodios : {hist[-500:].mean():.1f}")
    print(f"  Primera media móvil >= 200: episodio {primer_200} | >= 300: episodio {primer_300}")
    print(f"  Epsilon final: {eps_final:.3f}")

    # 2. Política aprendida y evaluación contra baselines
    print("\n[2] Política aprendida y evaluación (50 episodios, mismas demandas):")
    politica = {s: int(indice_greedy(Q, s)) for s in range(EntornoInventario.MAX_STOCK + 1)}
    acciones_aprendidas = {s: EntornoInventario.ACCIONES[i] for s, i in politica.items()}
    print("  Unidades a pedir según stock:",
          {s: acciones_aprendidas[s] for s in range(0, 13)})

    rng_aleatorio = random.Random(123)
    evaluaciones = {
        "aprendida": evaluar_politica(lambda s: indice_greedy(Q, s)),
        "aleatoria": evaluar_politica(lambda s: rng_aleatorio.randrange(4)),
        "siempre_12": evaluar_politica(lambda s: 2),          # acción 12 siempre
        "siempre_18": evaluar_politica(lambda s: 3),          # acción 18 siempre
        "nunca_pedir": evaluar_politica(lambda s: 0),
        "heuristica_sS": evaluar_politica(lambda s: 2 if s <= 6 else 0),  # pedir 12 si stock<=6
    }
    res_eval = {k: resumen(v) for k, v in evaluaciones.items()}
    for k, v in res_eval.items():
        print(f"    {k:14s}: media {v['media']:7.1f} (desv. {v['desviacion']:5.1f}, "
              f"máx {v['maxima']:5.1f}, mín {v['minima']:6.1f})")

    # 3. Versión ingenua de la recompensa (iteración fallida)
    print("\n[3] Versión fallida de la recompensa (sin costo de compra)...")
    Q_ing, hist_ing, _ = entrenar_q_learning(clase_entorno=EntornoIngenuo,
                                             n_episodios=2000)
    pol_ing = [indice_greedy(Q_ing, s) for s in range(EntornoInventario.MAX_STOCK + 1)]
    eval_ing_naive = evaluar_politica(lambda s: pol_ing[s], clase_entorno=EntornoIngenuo)
    eval_ing_real = evaluar_politica(lambda s: pol_ing[s], clase_entorno=EntornoInventario)
    acc_ing = [EntornoInventario.ACCIONES[i] for i in pol_ing]
    print(f"  Recompensa ingenua media (política ingenua): {eval_ing_naive.mean():.1f} "
          f"| con la recompensa REAL: {eval_ing_real.mean():.1f}")
    print(f"  Acción más frecuente en la política ingenua: "
          f"{max(set(acc_ing), key=acc_ing.count)} unidades")

    # 4. Episodio de demostración con la política aprendida (para el video)
    print("\n[4] Episodio de demostración con la política aprendida (semilla 777):")
    env_demo = EntornoInventario(semilla=777)
    s = env_demo.reset()
    demo_registros = []
    total_demo = 0.0
    done = False
    while not done:
        ia = indice_greedy(Q, s)
        accion = EntornoInventario.ACCIONES[ia]
        s2, r, done = env_demo.step(accion)
        u = env_demo.ultimo
        demo_registros.append({
            "dia": u["dia"], "stock_antes": u["stock_antes"], "accion": accion,
            "demanda": u["demanda"], "ventas": u["ventas"], "perdidas": u["perdidas"],
            "stock_despues": u["stock_despues"], "recompensa": round(float(r), 2),
            "acumulado": round(float(total_demo + r), 2),
        })
        print(f"    día {u['dia']:2d} | stock {u['stock_antes']:2d} | pide {accion:2d} | "
              f"demanda {u['demanda']:2d} | ventas {u['ventas']:2d} | "
              f"stock-> {u['stock_despues']:2d} | recompensa {r:6.1f}")
        total_demo += r
        s = s2
    print(f"  Recompensa total del episodio de demostración: {total_demo:.1f}")

    # ------------------------------------------------------------------
    # CSV
    # ------------------------------------------------------------------
    pd.DataFrame({
        "episodio": np.arange(1, N_EPISODIOS + 1),
        "recompensa": hist,
        "ma100": ma100,
    }).to_csv(os.path.join(DIR_RES, "parte_c_curva.csv"), index=False,
              encoding="utf-8-sig")

    pd.DataFrame([
        {"politica": k, **res_eval[k],
         "recompensa_media": res_eval[k]["media"]}
        for k in res_eval
    ]).to_csv(os.path.join(DIR_RES, "parte_c_evaluacion.csv"), index=False,
              encoding="utf-8-sig")

    pd.DataFrame([
        {"stock": s, "accion_indice": politica[s], "unidades_a_pedir": acciones_aprendidas[s],
         "q_0": round(Q[s][0], 2), "q_6": round(Q[s][1], 2),
         "q_12": round(Q[s][2], 2), "q_18": round(Q[s][3], 2)}
        for s in range(EntornoInventario.MAX_STOCK + 1)
    ]).to_csv(os.path.join(DIR_RES, "parte_c_politica.csv"), index=False,
              encoding="utf-8-sig")

    pd.DataFrame(demo_registros).to_csv(os.path.join(DIR_RES, "parte_c_demo_episodio.csv"),
                                        index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Figura 5: curva de aprendizaje + referencias
    # ------------------------------------------------------------------
    ep = np.arange(1, N_EPISODIOS + 1)
    fig, ax = plt.subplots(figsize=(11.2, 4.2))
    ax.plot(ep, hist, color="#94A3B8", lw=0.5, alpha=0.45, label="Recompensa por episodio")
    ax.plot(ep[ROLLING - 1:], ma100[ROLLING - 1:], color=COLOR_AZUL, lw=2.4,
            label="Media móvil de 100 episodios")
    ax.axhline(res_eval["aprendida"]["media"], color=COLOR_VERDE, ls="--", lw=1.3,
               label=f"Evaluación política aprendida ({res_eval['aprendida']['media']:.0f})")
    ax.axhline(res_eval["heuristica_sS"]["media"], color=COLOR_MORADO, ls=":", lw=1.3,
               label=f"Heurística (s,S) manual ({res_eval['heuristica_sS']['media']:.0f})")
    ax.axhline(res_eval["aleatoria"]["media"], color=COLOR_ROJO, ls="-.", lw=1.2,
               label=f"Política aleatoria ({res_eval['aleatoria']['media']:.0f})")
    if primer_200:
        ax.axvline(primer_200, color=COLOR_NARANJA, ls=":", lw=1.2)
        ax.annotate(f"media móvil ≥ 200\n(ep. {primer_200})",
                    xy=(primer_200, 200), xytext=(primer_200 + 220, 120),
                    fontsize=8, color=COLOR_NARANJA,
                    arrowprops=dict(arrowstyle="->", color=COLOR_NARANJA, lw=1))
    ax.set_title("Entorno propio (inventario) — Curva de aprendizaje de Q-Learning "
                 "(3.000 episodios de 30 días)")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa total del episodio (utilidad, USD)")
    ax.set_xlim(1, N_EPISODIOS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "05_entorno_propio_curva.png"), dpi=160)
    plt.close()

    # ------------------------------------------------------------------
    # Figura 6: episodio de demostración
    # ------------------------------------------------------------------
    df_demo = pd.DataFrame(demo_registros)
    fig, ejes = plt.subplots(2, 1, figsize=(11.2, 4.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.5, 1]})
    ax = ejes[0]
    ax.bar(df_demo["dia"], df_demo["demanda"], color="#CBD5E1", label="Demanda del día")
    ax.plot(df_demo["dia"], df_demo["stock_despues"], "o-", color=COLOR_AZUL, lw=1.6,
            ms=4, label="Stock al final del día")
    ax.plot(df_demo["dia"], df_demo["accion"], "s--", color=COLOR_VERDE, lw=1.2,
            ms=4, label="Unidades pedidas (acción)")
    ax.set_ylabel("Unidades")
    ax.set_title(f"Episodio de demostración con la política aprendida "
                 f"(utilidad total = {total_demo:.1f} USD en 30 días)")
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    ax.grid(alpha=0.3)
    ax = ejes[1]
    colores = [COLOR_VERDE if r >= 0 else COLOR_ROJO for r in df_demo["recompensa"]]
    ax.bar(df_demo["dia"], df_demo["recompensa"], color=colores)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Día del episodio")
    ax.set_ylabel("Recompensa diaria (USD)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "06_entorno_propio_demo.png"), dpi=160)
    plt.close()

    # ------------------------------------------------------------------
    # Figura 7: política aprendida por nivel de stock
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.2, 3.3))
    ax.bar(range(EntornoInventario.MAX_STOCK + 1), [acciones_aprendidas[s] for s in range(31)],
           color=[COLOR_VERDE if acciones_aprendidas[s] > 0 else "#94A3B8" for s in range(31)])
    ax.set_xticks(range(31))
    ax.set_xlabel("Nivel de stock al inicio del día")
    ax.set_ylabel("Unidades a pedir")
    ax.set_title("Política aprendida: unidades a pedir según el stock (tabla Q greedy)")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "07_politica_inventario.png"), dpi=160)
    plt.close()

    # ------------------------------------------------------------------
    # JSON de resultados
    # ------------------------------------------------------------------
    resultados = {
        "entorno": {
            "nombre": "EntornoInventario (inventario diario, Python puro)",
            "estado": "stock entero 0..30 (31 estados); el día 0..29 es contador interno",
            "acciones": list(EntornoInventario.ACCIONES),
            "n_acciones": len(EntornoInventario.ACCIONES),
            "stock_inicial": EntornoInventario.STOCK_INICIAL,
            "dias": EntornoInventario.DIAS,
            "precio": EntornoInventario.PRECIO,
            "costo_unitario": EntornoInventario.COSTO_UNITARIO,
            "costo_fijo": EntornoInventario.COSTO_FIJO,
            "costo_almacen": EntornoInventario.COSTO_ALMACEN,
            "penalizacion_quiebre": EntornoInventario.PENALIZACION_QUIEBRE,
            "demanda": "Poisson(4) truncada en 12",
            "q_table_shape": [31, 4],
        },
        "hiperparametros": {
            "episodios": N_EPISODIOS, "alpha": ALPHA, "gamma": GAMMA,
            "epsilon_inicial": EPSILON_INICIAL, "epsilon_min": EPS_MIN,
            "epsilon_decay": EPS_DECAY, "semilla": SEMILLA,
            "evaluacion_episodios": N_EVAL,
        },
        "entrenamiento": {
            "media_primeros_100": round(float(hist[:100].mean()), 2),
            "media_ultimos_100": round(float(hist[-100:].mean()), 2),
            "media_ultimos_500": round(float(hist[-500:].mean()), 2),
            "primer_episodio_ma100_ge_200": primer_200,
            "primer_episodio_ma100_ge_300": primer_300,
            "epsilon_final": round(float(eps_final), 4),
        },
        "evaluacion": res_eval,
        "politica_aprendida": {str(s): int(acciones_aprendidas[s]) for s in range(31)},
        "demo": {
            "recompensa_total": round(float(total_demo), 2),
            "pasos": len(demo_registros),
            "pedidos_realizados": int(sum(1 for r in demo_registros if r["accion"] > 0)),
            "unidades_pedidas": int(sum(r["accion"] for r in demo_registros)),
            "perdidas_promedio": round(float(np.mean([r["perdidas"] for r in demo_registros])), 2),
        },
        "version_ingenua": {
            "descripcion": ("Recompensa sin costo de compra: R = 10*ventas - 0.5*stock_final "
                            "- 4*ventas_perdidas (iteración fallida)"),
            "episodios": 2000,
            "recompensa_ingenua_media": round(float(eval_ing_naive.mean()), 2),
            "recompensa_real_media": round(float(eval_ing_real.mean()), 2),
            "recompensa_real_aprendida": res_eval["aprendida"]["media"],
            "accion_mas_frecuente": int(max(set(acc_ing), key=acc_ing.count)),
            "politica": {str(s): int(acc_ing[s]) for s in range(31)},
        },
    }
    with open(os.path.join(DIR_RES, "parte_c_resultados.json"), "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    print("\n[OK] Parte C completada. Figuras: 05_entorno_propio_curva.png, "
          "06_entorno_propio_demo.png, 07_politica_inventario.png")
    return resultados


if __name__ == "__main__":
    main()
