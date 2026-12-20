# -*- coding: utf-8 -*-
"""
PARTE B — Q-Learning tabular en MountainCar-v0.

Contenido:
  1. Exploración del entorno: espacios de observación/acción y 5 episodios
     aleatorios (más 100 episodios aleatorios como referencia robusta).
  2. Discretización del estado continuo (posición, velocidad) en una rejilla.
  3. Entrenamiento de Q-Learning con hiperparámetros justificados para
     MountainCar y al menos 5.000 episodios.
  4. Curva de aprendizaje (media móvil de 100) y trayectoria de un episodio.
  5. Evaluación greedy en 20 episodios.

Ejecución:
    python parte_b_mountaincar.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import gymnasium as gym

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DIR_FIG = os.path.join(BASE, "figuras")
DIR_RES = os.path.join(BASE, "resultados")
for _d in (DIR_FIG, DIR_RES):
    os.makedirs(_d, exist_ok=True)

# Discretización: 25 x 25 = 625 celdas (pos, vel) x 3 acciones = 1.875 entradas
N_BINS_POS = 25
N_BINS_VEL = 25
VEL_MIN, VEL_MAX = -0.07, 0.07   # límites físicos de la velocidad en MountainCar-v0

# Hiperparámetros (distintos a los de CartPole)
N_EPISODIOS = 6000
ALPHA = 0.2
GAMMA = 0.99
EPSILON_INICIAL = 1.0
EPS_MIN = 0.01
EPS_DECAY = 0.9995
SEMILLA = 42
EVAL_EPISODIOS = 20
ROLLING = 100

COLOR_AZUL = "#2E5496"
COLOR_VERDE = "#1E7145"
COLOR_NARANJA = "#B45309"
COLOR_ROJO = "#B91C1C"


def media_movil(valores, ventana=ROLLING):
    return pd.Series(valores).rolling(ventana, min_periods=ventana).mean().values


# ---------------------------------------------------------------------------
# 1. Exploración del entorno
# ---------------------------------------------------------------------------
def explorar_entorno(n_episodios_aleatorios=5, semilla=SEMILLA):
    """
    Imprime los espacios de observación/acción y ejecuta episodios con
    política aleatoria pura. Devuelve las recompensas de los 5 episodios
    solicitados y de 100 episodios adicionales como referencia.
    """
    env = gym.make("MountainCar-v0")
    env.action_space.seed(semilla)
    obs_low = env.observation_space.low.tolist()
    obs_high = env.observation_space.high.tolist()
    print("  Espacio de observaciones :", env.observation_space)
    print("    low                   :", env.observation_space.low)
    print("    high                  :", env.observation_space.high)
    print("  Espacio de acciones      :", env.action_space)
    print("    acciones              : 0=mover a la izquierda, 1=no hacer nada, "
          "2=mover a la derecha")
    print("  Recompensa por paso      : -1 (se termina al llegar a posición >= 0.5; "
          "límite 200 pasos)")

    def correr_aleatorio(seed_base, n):
        recompensas, pasos, exitos = [], [], 0
        rng = np.random.default_rng(seed_base)
        for i in range(n):
            obs, _ = env.reset(seed=seed_base + i)
            total, done, p = 0.0, False, 0
            while not done:
                a = int(rng.integers(env.action_space.n))   # acción aleatoria
                obs, r, term, trunc, _ = env.step(a)
                total += r
                p += 1
                if term:                                    # llegó a la meta
                    exitos += 1
                done = term or trunc
            recompensas.append(total)
            pasos.append(p)
        return np.array(recompensas), np.array(pasos), exitos

    rec_5, pasos_5, _ = correr_aleatorio(100, n_episodios_aleatorios)
    rec_100, pasos_100, exitos_100 = correr_aleatorio(500, 100)
    env.close()

    print(f"  Recompensas de los {n_episodios_aleatorios} episodios aleatorios: "
          f"{rec_5.astype(int).tolist()}")
    print(f"  Referencia con 100 episodios aleatorios: media {rec_100.mean():.1f}, "
          f"mínima {rec_100.min():.0f}, máxima {rec_100.max():.0f}, "
          f"éxitos {exitos_100}/100")
    return {
        "observacion_low": [round(float(v), 4) for v in obs_low],
        "observacion_high": [round(float(v), 4) for v in obs_high],
        "n_acciones": 3,
        "recompensas_5_aleatorios": [float(v) for v in rec_5],
        "pasos_5_aleatorios": [int(v) for v in pasos_5],
        "media_5_aleatorios": round(float(rec_5.mean()), 1),
        "random_100": {
            "media": round(float(rec_100.mean()), 2),
            "minima": float(rec_100.min()),
            "maxima": float(rec_100.max()),
            "exitos": int(exitos_100),
            "pasos_promedio": round(float(pasos_100.mean()), 1),
        },
    }


# ---------------------------------------------------------------------------
# 2. Discretización
# ---------------------------------------------------------------------------
def construir_rejilla(env):
    """Puntos de corte para posición y velocidad (interiores de cada rango)."""
    p_lo, p_hi = env.observation_space.low[0], env.observation_space.high[0]
    bins_pos = np.linspace(p_lo, p_hi, N_BINS_POS - 1)   # 24 cortes -> 25 intervalos
    bins_vel = np.linspace(VEL_MIN, VEL_MAX, N_BINS_VEL - 1)
    return bins_pos, bins_vel, (float(p_lo), float(p_hi))


def discretizar(obs, bins_pos, bins_vel):
    """Mapea (posición, velocidad) continuos a una celda (ipos, ivel) de la rejilla."""
    ipos = int(np.digitize(obs[0], bins_pos))
    ivel = int(np.digitize(obs[1], bins_vel))
    ipos = min(max(ipos, 0), N_BINS_POS - 1)
    ivel = min(max(ivel, 0), N_BINS_VEL - 1)
    return ipos, ivel


# ---------------------------------------------------------------------------
# 3. Q-Learning
# ---------------------------------------------------------------------------
def entrenar_q_learning(n_episodios=N_EPISODIOS, semilla=SEMILLA):
    """
    Q-Learning tabular para MountainCar.

    Regla de actualización:
        Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]   si no terminó
        Q(s,a) <- Q(s,a) + alpha * [r - Q(s,a)]                             si terminó (meta)

    El límite de 200 pasos es un TRUNCAMIENTO (el estado s' sigue existiendo),
    por lo que en ese caso sí se bootstrapea con max Q(s', .).
    """
    env = gym.make("MountainCar-v0")
    bins_pos, bins_vel, rango_pos = construir_rejilla(env)
    n_acc = env.action_space.n

    # Q-table: [25 posiciones] x [25 velocidades] x [3 acciones]
    Q = np.zeros((N_BINS_POS, N_BINS_VEL, n_acc), dtype=float)
    rng = np.random.default_rng(semilla + 1)
    epsilon = EPSILON_INICIAL

    recompensas = np.zeros(n_episodios)
    pasos = np.zeros(n_episodios, dtype=int)
    epsilons = np.zeros(n_episodios)
    exitos = np.zeros(n_episodios, dtype=bool)

    for ep in range(n_episodios):
        obs, _ = env.reset(seed=semilla + ep)
        s = discretizar(obs, bins_pos, bins_vel)
        total, p, done = 0.0, 0, False

        while not done:
            # Exploración epsilon-greedy
            if rng.random() < epsilon:
                a = int(rng.integers(n_acc))
            else:
                a = int(np.argmax(Q[s]))

            obs2, r, terminated, truncated, _ = env.step(a)
            s2 = discretizar(obs2, bins_pos, bins_vel)

            if terminated:
                objetivo = r                      # estado terminal: sin bootstrap
            else:
                objetivo = r + GAMMA * np.max(Q[s2])   # incluye truncamiento a 200 pasos

            Q[s][a] += ALPHA * (objetivo - Q[s][a])

            s = s2
            total += r
            p += 1
            done = terminated or truncated
            if terminated:
                exitos[ep] = True

        recompensas[ep] = total
        pasos[ep] = p
        epsilons[ep] = epsilon
        epsilon = max(EPS_MIN, epsilon * EPS_DECAY)

    env.close()
    return {
        "Q": Q, "recompensas": recompensas, "pasos": pasos, "epsilons": epsilons,
        "exitos": exitos, "bins_pos": bins_pos, "bins_vel": bins_vel,
        "rango_pos": rango_pos, "n_acciones": n_acc,
    }


# ---------------------------------------------------------------------------
# 4. Evaluación greedy
# ---------------------------------------------------------------------------
def evaluar_greedy(Q, bins_pos, bins_vel, n_episodios=EVAL_EPISODIOS,
                   semilla_base=10000, guardar_trayectoria=True):
    """
    Ejecuta la política greedy (epsilon = 0) en n episodios.
    Devuelve recompensas, pasos, tasa de éxito y la trayectoria del episodio
    con mejor recompensa (para visualizar cómo el agente sube la colina).
    """
    env = gym.make("MountainCar-v0")
    recompensas, pasos, exitos = [], [], 0
    mejor_rec, mejor_traj = -np.inf, None

    for i in range(n_episodios):
        obs, _ = env.reset(seed=semilla_base + i)
        s = discretizar(obs, bins_pos, bins_vel)
        total, p, done, term = 0.0, 0, False, False
        posiciones, velocidades, recompensas_t = [], [], []

        while not done:
            a = int(np.argmax(Q[s]))
            obs2, r, terminated, truncated, _ = env.step(a)
            s = discretizar(obs2, bins_pos, bins_vel)
            total += r
            p += 1
            posiciones.append(float(obs2[0]))
            velocidades.append(float(obs2[1]))
            recompensas_t.append(float(r))
            if terminated:
                term = True
            done = terminated or truncated

        recompensas.append(total)
        pasos.append(p)
        exitos += int(term)
        if total > mejor_rec:
            mejor_rec = total
            mejor_traj = {"posiciones": posiciones, "velocidades": velocidades,
                          "recompensas": recompensas_t, "terminado": term}

    env.close()
    return {
        "recompensas": np.array(recompensas, dtype=float),
        "pasos": np.array(pasos, dtype=int),
        "exitos": int(exitos),
        "trayectoria_mejor": mejor_traj,
    }


# ---------------------------------------------------------------------------
# Ejecución principal
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("PARTE B — Q-LEARNING EN MountainCar-v0")
    print("=" * 72)

    print("\n[1] Exploración del entorno")
    res_exploracion = explorar_entorno()

    print("\n[2] Entrenando Q-Learning (6.000 episodios, rejilla 25 x 25)...")
    res = entrenar_q_learning()
    recompensas = res["recompensas"]
    Q = res["Q"]
    ma100 = media_movil(recompensas, ROLLING)

    print(f"  Tamaño de la Q-table: {Q.shape} = {Q.size} entradas "
          f"({N_BINS_POS * N_BINS_VEL} celdas x {res['n_acciones']} acciones)")
    print(f"  Recompensa media primeros 100 : {recompensas[:100].mean():.2f}")
    print(f"  Recompensa media últimos 100  : {recompensas[-100:].mean():.2f}")
    print(f"  Recompensa media últimos 500  : {recompensas[-500:].mean():.2f}")
    print(f"  Mejor recompensa              : {recompensas.max():.0f} "
          f"(pasos: {int(-recompensas.max())})")
    idx_exito = np.where(res["exitos"])[0]
    primer_exito = int(idx_exito[0]) + 1 if len(idx_exito) else None
    print(f"  Primer episodio con llegada a la meta: {primer_exito}")
    print(f"  Episodios de entrenamiento con meta alcanzada: {int(res['exitos'].sum())} / {N_EPISODIOS}")
    print(f"  Epsilon final: {res['epsilons'][-1]:.4f}")

    print("\n[3] Evaluación greedy (20 episodios sin exploración)...")
    ev = evaluar_greedy(Q, res["bins_pos"], res["bins_vel"])
    ev_rec = ev["recompensas"]
    print(f"  Recompensa promedio: {ev_rec.mean():.2f} | máxima: {ev_rec.max():.0f} | "
          f"mínima: {ev_rec.min():.0f}")
    print(f"  Éxitos (llegó a la meta): {ev['exitos']} / {EVAL_EPISODIOS}")
    print(f"  Pasos promedio: {ev['pasos'].mean():.1f} (límite 200)")

    # ------------------------------------------------------------------
    # CSV
    # ------------------------------------------------------------------
    df_curva = pd.DataFrame({
        "episodio": np.arange(1, N_EPISODIOS + 1),
        "recompensa": recompensas,
        "pasos": res["pasos"],
        "exito": res["exitos"].astype(int),
        "epsilon": res["epsilons"],
        "ma100": ma100,
    })
    df_curva.to_csv(os.path.join(DIR_RES, "parte_b_curva.csv"), index=False,
                    encoding="utf-8-sig")
    pd.DataFrame({
        "episodio_eval": np.arange(1, EVAL_EPISODIOS + 1),
        "recompensa": ev_rec,
        "pasos": ev["pasos"],
    }).to_csv(os.path.join(DIR_RES, "parte_b_evaluacion.csv"), index=False,
              encoding="utf-8-sig")
    np.save(os.path.join(DIR_RES, "parte_b_q_table.npy"), Q)

    # ------------------------------------------------------------------
    # Figura 3: curva de aprendizaje de MountainCar
    # ------------------------------------------------------------------
    ep = np.arange(1, N_EPISODIOS + 1)
    fig, ax = plt.subplots(figsize=(11.2, 4.2))
    ax.plot(ep, recompensas, color="#94A3B8", lw=0.5, alpha=0.45,
            label="Recompensa por episodio")
    ax.plot(ep[ROLLING - 1:], ma100[ROLLING - 1:], color=COLOR_AZUL, lw=2.4,
            label="Media móvil de 100 episodios")
    ax.axhline(-200, color=COLOR_ROJO, ls="--", lw=1.2,
               label="Agente aleatorio típico (-200: nunca llega)")
    ax.set_title("MountainCar-v0 — Curva de aprendizaje de Q-Learning (6.000 episodios, "
                 "rejilla 25 x 25)")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa del episodio (= −pasos)")
    ax.set_xlim(1, N_EPISODIOS)
    ax.set_ylim(-205, 0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")
    if primer_exito:
        ax.axvline(primer_exito, color=COLOR_VERDE, ls=":", lw=1.3)
        ax.annotate(f"primera meta\nalcanzada (ep. {primer_exito})",
                    xy=(primer_exito, -198), xytext=(primer_exito + 500, -80),
                    fontsize=8, color=COLOR_VERDE,
                    arrowprops=dict(arrowstyle="->", color=COLOR_VERDE, lw=1))
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "03_mountaincar_curva.png"), dpi=160)
    plt.close()

    # ------------------------------------------------------------------
    # Figura 4: trayectoria del mejor episodio de evaluación
    # ------------------------------------------------------------------
    traj = ev["trayectoria_mejor"]
    fig, ejes = plt.subplots(2, 1, figsize=(11.2, 4.4), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    pasos_t = np.arange(1, len(traj["posiciones"]) + 1)
    ejes[0].plot(pasos_t, traj["posiciones"], color=COLOR_AZUL, lw=1.8,
                 label="Posición del carro")
    ejes[0].axhline(0.5, color=COLOR_VERDE, ls="--", lw=1.2, label="Meta (posición = 0.5)")
    ejes[0].axhline(-1.2, color="gray", ls=":", lw=1, label="Valle izquierdo (-1.2)")
    ejes[0].set_ylabel("Posición")
    ejes[0].set_title(f"Trayectoria del mejor episodio greedy (recompensa "
                      f"{ev_rec.max():.0f}, {len(pasos_t)} pasos, meta alcanzada)")
    ejes[0].legend(fontsize=8, loc="upper left")
    ejes[0].grid(alpha=0.3)
    ejes[1].plot(pasos_t, traj["velocidades"], color=COLOR_NARANJA, lw=1.3)
    ejes[1].axhline(0, color="gray", lw=0.8)
    ejes[1].set_xlabel("Paso dentro del episodio")
    ejes[1].set_ylabel("Velocidad")
    ejes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "04_mountaincar_trayectoria.png"), dpi=160)
    plt.close()

    # ------------------------------------------------------------------
    # JSON de resultados
    # ------------------------------------------------------------------
    resultados = {
        "exploracion": res_exploracion,
        "configuracion": {
            "N_BINS_POS": N_BINS_POS, "N_BINS_VEL": N_BINS_VEL,
            "Q_TABLE_SHAPE": list(Q.shape), "Q_TABLE_ENTRADAS": int(Q.size),
            "N_EPISODIOS": N_EPISODIOS, "ALPHA": ALPHA, "GAMMA": GAMMA,
            "EPSILON_INICIAL": EPSILON_INICIAL, "EPS_MIN": EPS_MIN,
            "EPS_DECAY": EPS_DECAY, "SEMILLA": SEMILLA,
            "pasos_maximos": 200, "acciones": 3,
        },
        "entrenamiento": {
            "media_primeros_100": round(float(recompensas[:100].mean()), 2),
            "media_ultimos_100": round(float(recompensas[-100:].mean()), 2),
            "media_ultimos_500": round(float(recompensas[-500:].mean()), 2),
            "mejor_recompensa": float(recompensas.max()),
            "mejor_pasos": int(res["pasos"][int(np.argmax(recompensas))]),
            "primer_exito": primer_exito,
            "episodios_con_exito": int(res["exitos"].sum()),
            "epsilon_final": round(float(res["epsilons"][-1]), 4),
            "primer_episodio_ma100_ge_menos180": (
                int(np.where(ma100 >= -180)[0][0]) + 1
                if np.any(ma100 >= -180) else None),
            "primer_episodio_ma100_ge_menos150": (
                int(np.where(ma100 >= -150)[0][0]) + 1
                if np.any(ma100 >= -150) else None),
        },
        "evaluacion": {
            "media": round(float(ev_rec.mean()), 2),
            "maxima": float(ev_rec.max()),
            "minima": float(ev_rec.min()),
            "exitos": int(ev["exitos"]),
            "n_episodios": EVAL_EPISODIOS,
            "pasos_promedio": round(float(ev["pasos"].mean()), 1),
            "pasos_min": int(ev["pasos"].min()),
            "pasos_max": int(ev["pasos"].max()),
            "recompensas": [float(v) for v in ev_rec],
            "mejor_trayectoria_pasos": len(traj["posiciones"]),
            "mejor_trayectoria_pos_min": round(float(min(traj["posiciones"])), 3),
            "mejor_trayectoria_pos_max": round(float(max(traj["posiciones"])), 3),
        },
    }
    with open(os.path.join(DIR_RES, "parte_b_resultados.json"), "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    print("\n[OK] Parte B completada. Figuras: 03_mountaincar_curva.png, "
          "04_mountaincar_trayectoria.png")
    return resultados


if __name__ == "__main__":
    main()
