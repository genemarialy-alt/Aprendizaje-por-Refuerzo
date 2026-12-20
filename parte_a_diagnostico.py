# -*- coding: utf-8 -*-
"""
PARTE A — Diagnóstico del agente roto de CartPole (Q-Learning tabular).

Contenido:
  1. Tabla de los 4 errores conceptuales encontrados en el código original.
  2. Entrenamiento del agente ROTO (misma lógica del original, 3.000 episodios).
  3. Entrenamiento del agente CORREGIDO (con las 4 correcciones [E1]-[E4]).
  4. Curva de aprendizaje de ambos en una misma figura (media móvil de 100).
  5. Evaluación de ambos en 20 episodios SIN exploración (política greedy).
  6. Figuras, CSV y JSON en figuras/ y resultados/.

Ejecución:
    python parte_a_diagnostico.py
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

# Discretización (idéntica a la del código original)
N_BINS = 10
LIMITES = [(-2.4, 2.4), (-3.0, 3.0), (-0.3, 0.3), (-3.0, 3.0)]
BINS = [np.linspace(lo, hi, N_BINS - 1) for lo, hi in LIMITES]

# Hiperparámetros
ALPHA = 0.1
GAMMA_ROTO = 0.0          # E1: así está en el código roto
GAMMA_CORREGIDO = 0.95    # E1: valor corregido (recompensa inmediata + futuro)
EPSILON_INICIAL = 1.0     # E2: se usa en la versión corregida
EPS_MIN = 0.01
EPS_DECAY_ROTO = 1.0      # E2: en el roto nunca se aplica
EPS_DECAY_CORREGIDO = 0.998
N_EPISODIOS = 3000
SEMILLA = 42
EVAL_EPISODIOS = 20

COLOR_ROTO = "#B45309"      # naranja
COLOR_CORR = "#1E7145"      # verde
COLOR_AZUL = "#2E5496"

# ---------------------------------------------------------------------------
# Tabla de los 4 errores conceptuales (se guarda en el JSON para el informe)
# ---------------------------------------------------------------------------
ERRORES = [
    {
        "id": "E1",
        "linea": "Línea 11: GAMMA = 0.0",
        "error": "Descuento nulo: el retorno se reduce a la recompensa inmediata.",
        "teoria": (
            "El retorno G_t = sum_{k>=0} gamma^k * r_{t+k} mide el valor total a largo plazo. "
            "Con gamma = 0 solo sobrevive r_t, así que Q(s,a) deja de representar el valor "
            "del estado y el problema se degrada a un bandido multi-brazo: no hay propagación "
            "de valor desde estados futuros y la función Q no puede guiar una política secuencial."
        ),
        "correccion": "GAMMA = 0.95 (descuento válido; en CartPole basta mirar ~20 pasos).",
    },
    {
        "id": "E2",
        "linea": "Línea 14: a = np.argmax(Q[s])  (y constantes EPSILON/EPS_MIN/EPS_DECAY sin usar)",
        "error": "Política puramente explotadora desde el primer episodio: no hay exploración.",
        "teoria": (
            "Con Q inicializado en ceros, argmax desempata siempre por la acción 0. El agente "
            "nunca ejecuta la acción 1, nunca recibe la señal de que puede sostener la vara "
            "y Q se queda en valores sesgados a la acción 0. Sin exploración la política de "
            "comportamiento no descubre acciones mejores: la política greedy es prematura."
        ),
        "correccion": (
            "Política epsilon-greedy: con probabilidad epsilon elegir acción aleatoria y con "
            "1-epsilon argmax Q(s); epsilon = max(EPS_MIN, epsilon * EPS_DECAY) con EPS_DECAY = 0.998."
        ),
    },
    {
        "id": "E3",
        "linea": "Línea 17: Q[s][a] = ALPHA * (r + GAMMA * np.max(Q[s2]) - Q[s][a])",
        "error": "Asignación (=) del error TD en lugar de incremento (+=) de la regla de Q-Learning.",
        "teoria": (
            "La regla de actualización es Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]. "
            "Con '=' se borra el valor acumulado y Q(s,a) pasa a valer alpha veces el error TD "
            "(un número pequeño, con signo del error): la función Q no converge ni acumula "
            "evidencia entre visitas."
        ),
        "correccion": "Q[s][a] += ALPHA * (objetivo - Q[s][a]).",
    },
    {
        "id": "E4",
        "linea": "Líneas 16-17: done = done or trunc  y  objetivo = r + GAMMA * np.max(Q[s2]) siempre",
        "error": "No distingue terminación (terminated) de truncamiento (truncated) y bootstrapea en estado terminal.",
        "teoria": (
            "En un estado terminal (la vara cae: terminated = True) el valor futuro es 0 por "
            "definición, así que el objetivo TD debe ser solo r. Al hacer max(Q[s2]) se inyecta "
            "el valor arbitrario del estado siguiente en el objetivo, sesgando Q(s,a). En cambio, "
            "cuando termina el episodio por límite de tiempo (truncated = True) el estado s' es "
            "real y puede bootstrappearse; por eso terminación y truncamiento necesitan ramas distintas."
        ),
        "correccion": (
            "objetivo = r si terminated; si no, r + GAMMA * max(Q[s2]). El bucle se detiene "
            "con done = terminated or truncated."
        ),
    },
]


# ---------------------------------------------------------------------------
# Discretización y funciones de entrenamiento
# ---------------------------------------------------------------------------
def discretizar(obs):
    """Convierte la observación continua (4 dims) en una celda (i0,i1,i2,i3) de 0 a 9."""
    return tuple(int(np.digitize(obs[i], BINS[i])) for i in range(4))


def crear_q():
    """Q-table de 10^4 estados x 2 acciones."""
    return np.zeros([N_BINS] * 4 + [2])


def entrenar_roto(n_episodios=N_EPISODIOS, semilla=SEMILLA):
    """
    Réplica fiel del agente roto del enunciado.
    Se siembra el entorno una sola vez (semilla) solo para que el experimento sea
    reproducible; la lógica de aprendizaje es exactamente la del código original.
    """
    env = gym.make("CartPole-v1")
    env.reset(seed=semilla)          # fija la semilla de los episodios siguientes
    Q = crear_q()
    ALPHA_ = 0.1
    GAMMA_ = GAMMA_ROTO               # E1 (roto)
    EPSILON_ = 1.0                    # E2 (constantes nunca usadas)
    EPS_MIN_ = 0.01
    EPS_DECAY_ = 1.0
    recompensas = []

    for ep in range(n_episodios):
        obs, _ = env.reset()
        s = discretizar(obs)
        total = 0
        done = False
        while not done:
            a = np.argmax(Q[s])                        # E2 (roto): siempre explotar
            obs2, r, done, trunc, _ = env.step(a)
            s2 = discretizar(obs2)
            done = done or trunc                        # E4 (roto)
            Q[s][a] = ALPHA_ * (r + GAMMA_ * np.max(Q[s2]) - Q[s][a])  # E1, E3, E4 (roto)
            s = s2
            total += r
        recompensas.append(total)
    env.close()
    return Q, np.array(recompensas, dtype=float)


def entrenar_corregido(n_episodios=N_EPISODIOS, semilla=SEMILLA):
    """
    Versión corregida completa.

    Correcciones marcadas en el código:
      [E1] gamma = 0.95 y el objetivo incluye gamma * max Q(s', .)
      [E2] exploración epsilon-greedy con decaimiento del epsilon
      [E3] actualización incremental Q[s][a] += alpha * (objetivo - Q[s][a])
      [E4] objetivo = r si terminated; si no, r + gamma * max Q(s'); fin = terminated or truncated
    """
    env = gym.make("CartPole-v1")
    env.reset(seed=semilla)
    rng = np.random.default_rng(semilla)
    Q = crear_q()
    gamma = GAMMA_CORREGIDO
    epsilon = EPSILON_INICIAL
    recompensas, epsilons = [], []

    for ep in range(n_episodios):
        obs, _ = env.reset()
        s = discretizar(obs)
        total = 0.0
        done = False
        while not done:
            # [E2] política de comportamiento epsilon-greedy
            if rng.random() < epsilon:
                a = int(rng.integers(2))
            else:
                a = int(np.argmax(Q[s]))

            obs2, r, terminated, truncated, _ = env.step(a)
            s2 = discretizar(obs2)

            # [E4] el bootstrap solo se hace si el episodio NO terminó realmente
            # [E1] descuento gamma en el objetivo TD
            if terminated:
                objetivo = r
            else:
                objetivo = r + gamma * np.max(Q[s2])

            # [E3] incremento, no asignación
            Q[s][a] += ALPHA * (objetivo - Q[s][a])

            s = s2
            total += r
            done = terminated or truncated

        recompensas.append(total)
        epsilons.append(epsilon)
        epsilon = max(EPS_MIN, epsilon * EPS_DECAY_CORREGIDO)   # [E2]

    env.close()
    return Q, np.array(recompensas, dtype=float), np.array(epsilons, dtype=float)


def evaluar_sin_exploracion(Q, n_episodios=EVAL_EPISODIOS, semilla_base=10000):
    """Evalúa la política greedy (sin exploración) durante n episodios con semillas fijas."""
    env = gym.make("CartPole-v1")
    recompensas = []
    for i in range(n_episodios):
        obs, _ = env.reset(seed=semilla_base + i)
        s = discretizar(obs)
        total = 0.0
        done = False
        while not done:
            a = int(np.argmax(Q[s]))          # política determinista: sin azar
            obs2, r, terminated, truncated, _ = env.step(a)
            s = discretizar(obs2)
            total += r
            done = terminated or truncated
        recompensas.append(total)
    env.close()
    return np.array(recompensas, dtype=float)


def media_movil(valores, ventana=100):
    """Media móvil de 100 episodios (NaN en los primeros 99)."""
    return pd.Series(valores).rolling(ventana, min_periods=ventana).mean().values


def resumen_eval(rec):
    return {
        "media": round(float(rec.mean()), 2),
        "maxima": float(rec.max()),
        "minima": float(rec.min()),
        "desviacion": round(float(rec.std(ddof=0)), 2),
        "exitos_500": int((rec >= 500).sum()),
        "por_episodio": [float(v) for v in rec],
    }


# ---------------------------------------------------------------------------
# Ejecución principal
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("PARTE A — AGENTE ROTO vs AGENTE CORREGIDO (CartPole-v1)")
    print("=" * 72)

    # 1. Entrenamientos
    print("\n[1] Entrenando agente ROTO (3.000 episodios)...")
    Q_roto, rec_roto = entrenar_roto()
    print(f"    recompensa media últimos 100: {rec_roto[-100:].mean():.2f} | "
          f"máxima: {rec_roto.max():.0f}")

    print("[2] Entrenando agente CORREGIDO (3.000 episodios)...")
    Q_corr, rec_corr, eps_corr = entrenar_corregido()
    ma100_roto = media_movil(rec_roto, 100)
    ma100_corr = media_movil(rec_corr, 100)
    print(f"    recompensa media últimos 100: {rec_corr[-100:].mean():.2f} | "
          f"últimos 500: {rec_corr[-500:].mean():.2f} | máxima: {rec_corr.max():.0f}")

    # 2. Evaluación sin exploración (20 episodios)
    print("\n[3] Evaluación sin exploración (20 episodios, política greedy)...")
    eval_roto = evaluar_sin_exploracion(Q_roto)
    eval_corr = evaluar_sin_exploracion(Q_corr)
    res_roto = resumen_eval(eval_roto)
    res_corr = resumen_eval(eval_corr)
    print(f"    ROTO      -> media {res_roto['media']:.2f} | max {res_roto['maxima']:.0f} | "
          f"min {res_roto['minima']:.0f}")
    print(f"    CORREGIDO -> media {res_corr['media']:.2f} | max {res_corr['maxima']:.0f} | "
          f"min {res_corr['minima']:.0f}")

    # 3. Momentos clave de la curva corregida
    idx_100 = np.where(ma100_corr >= 100)[0]
    idx_200 = np.where(ma100_corr >= 200)[0]
    primer_100 = int(idx_100[0]) + 1 if len(idx_100) else None      # episodio 1-based
    primer_200 = int(idx_200[0]) + 1 if len(idx_200) else None
    idx_eps_min = np.where(eps_corr <= EPS_MIN + 1e-12)[0]
    primer_eps_min = int(idx_eps_min[0]) + 1 if len(idx_eps_min) else None
    eps_en_100 = float(eps_corr[primer_100 - 1]) if primer_100 else None
    print(f"    Primera media móvil >= 100 en episodio {primer_100} (epsilon = {eps_en_100:.4f})")
    print(f"    Primera media móvil >= 200 en episodio {primer_200}")
    print(f"    Epsilon alcanza el mínimo {EPS_MIN} en episodio {primer_eps_min}")

    # 4. CSV
    df_curvas = pd.DataFrame({
        "episodio": np.arange(1, N_EPISODIOS + 1),
        "recompensa_roto": rec_roto,
        "recompensa_corregido": rec_corr,
        "ma100_roto": ma100_roto,
        "ma100_corregido": ma100_corr,
        "epsilon": eps_corr,
    })
    df_curvas.to_csv(os.path.join(DIR_RES, "parte_a_curvas.csv"), index=False,
                     encoding="utf-8-sig")

    pd.DataFrame({
        "episodio_eval": np.arange(1, EVAL_EPISODIOS + 1),
        "recompensa_roto": eval_roto,
        "recompensa_corregido": eval_corr,
    }).to_csv(os.path.join(DIR_RES, "parte_a_evaluacion.csv"), index=False,
              encoding="utf-8-sig")

    pd.DataFrame(ERRORES).to_csv(os.path.join(DIR_RES, "errores_parte_a.csv"),
                                 index=False, encoding="utf-8-sig")

    # 5. Figura 1: curvas de aprendizaje (roto vs corregido) + decaimiento de epsilon
    fig, ejes = plt.subplots(1, 2, figsize=(12.4, 4.3))
    ep = np.arange(1, N_EPISODIOS + 1)

    ax = ejes[0]
    ax.plot(ep[99:], ma100_roto[99:], color=COLOR_ROTO, lw=1.8,
            label=f"Roto (media final {rec_roto[-100:].mean():.1f})")
    ax.plot(ep[99:], ma100_corr[99:], color=COLOR_CORR, lw=2.3,
            label=f"Corregido (media final {rec_corr[-100:].mean():.1f})")
    ax.axhline(500, color="gray", ls=":", lw=1)
    ax.text(2100, 470, "máximo CartPole-v1 = 500", fontsize=7.5, color="gray")
    if primer_100:
        ax.axvline(primer_100, color=COLOR_AZUL, ls="--", lw=1.2)
        ax.scatter([primer_100], [ma100_corr[primer_100 - 1]], color=COLOR_AZUL, zorder=5, s=35)
        ax.annotate(f"aprende: episodio {primer_100}\n(ε = {eps_en_100:.2f})",
                    xy=(primer_100, ma100_corr[primer_100 - 1]),
                    xytext=(primer_100 + 280, 230), fontsize=8, color=COLOR_AZUL,
                    arrowprops=dict(arrowstyle="->", color=COLOR_AZUL, lw=1))
    if primer_200:
        ax.axvline(primer_200, color="#7C3AED", ls=":", lw=1.2)
    ax.set_title("Curva de aprendizaje: agente roto vs corregido\n(media móvil de 100 episodios)")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa (media móvil 100)")
    ax.set_xlim(100, N_EPISODIOS)
    ax.set_ylim(0, 540)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    ax = ejes[1]
    ax.plot(ep, eps_corr, color=COLOR_AZUL, lw=2)
    ax.axhline(EPS_MIN, color="gray", ls=":", lw=1)
    if primer_100:
        ax.axvline(primer_100, color=COLOR_CORR, ls="--", lw=1.2)
        ax.scatter([primer_100], [eps_en_100], color=COLOR_CORR, zorder=5, s=35)
        ax.annotate(f"ep. {primer_100}\nε = {eps_en_100:.2f}", xy=(primer_100, eps_en_100),
                    xytext=(primer_100 + 350, 0.42), fontsize=8,
                    arrowprops=dict(arrowstyle="->", lw=1))
    if primer_eps_min:
        ax.axvline(primer_eps_min, color="#7C3AED", ls=":", lw=1.2)
        ax.text(primer_eps_min + 60, 0.12, f"ε toca el mínimo\nen episodio {primer_eps_min}",
                fontsize=7.5, color="#7C3AED")
    ax.set_title("Exploración ε-greedy: decaimiento de epsilon\n(EPS_DECAY = 0.998 por episodio)")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Epsilon")
    ax.set_xlim(1, N_EPISODIOS)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "01_curvas_roto_vs_corregido.png"), dpi=160)
    plt.close()

    # 6. Figura 2: evaluación de 20 episodios sin exploración
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    x = np.arange(1, EVAL_EPISODIOS + 1)
    ax.plot(x, eval_roto, "o-", color=COLOR_ROTO, lw=1.6, ms=5,
            label=f"Roto (media {res_roto['media']:.1f})")
    ax.plot(x, eval_corr, "s-", color=COLOR_CORR, lw=1.8, ms=5,
            label=f"Corregido (media {res_corr['media']:.1f})")
    ax.axhline(500, color="gray", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xlabel("Episodio de evaluación (política greedy, sin exploración)")
    ax.set_ylabel("Recompensa")
    ax.set_title("Evaluación en 20 episodios sin exploración")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIG, "02_evaluacion_20_episodios.png"), dpi=160)
    plt.close()

    # 7. JSON de resultados
    resultados = {
        "errores": ERRORES,
        "hiperparametros": {
            "N_BINS": N_BINS, "LIMITES": LIMITES, "ALPHA": ALPHA,
            "GAMMA_CORREGIDO": GAMMA_CORREGIDO, "GAMMA_ROTO": GAMMA_ROTO,
            "EPSILON_INICIAL": EPSILON_INICIAL, "EPS_MIN": EPS_MIN,
            "EPS_DECAY_CORREGIDO": EPS_DECAY_CORREGIDO,
            "EPS_DECAY_ROTO": EPS_DECAY_ROTO, "N_EPISODIOS": N_EPISODIOS,
            "SEMILLA": SEMILLA, "EVAL_EPISODIOS": EVAL_EPISODIOS,
        },
        "roto": {
            "recompensa_media_ultimos_100": round(float(rec_roto[-100:].mean()), 2),
            "recompensa_media_ultimos_500": round(float(rec_roto[-500:].mean()), 2),
            "recompensa_maxima": float(rec_roto.max()),
            "evaluacion": res_roto,
        },
        "corregido": {
            "recompensa_media_ultimos_100": round(float(rec_corr[-100:].mean()), 2),
            "recompensa_media_ultimos_500": round(float(rec_corr[-500:].mean()), 2),
            "recompensa_maxima": float(rec_corr.max()),
            "primer_episodio_ma100_ge_100": primer_100,
            "epsilon_en_primer_episodio_ma100_ge_100": (round(eps_en_100, 4)
                                                         if eps_en_100 is not None else None),
            "primer_episodio_ma100_ge_200": primer_200,
            "primer_episodio_epsilon_minimo": primer_eps_min,
            "evaluacion": res_corr,
        },
        "tabla_evaluacion": [
            {"agente": "Roto", "recompensa_promedio": res_roto["media"],
             "recompensa_maxima": res_roto["maxima"], "recompensa_minima": res_roto["minima"]},
            {"agente": "Corregido", "recompensa_promedio": res_corr["media"],
             "recompensa_maxima": res_corr["maxima"], "recompensa_minima": res_corr["minima"]},
        ],
    }
    with open(os.path.join(DIR_RES, "parte_a_resultados.json"), "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    # Q-table corregida para inspección
    np.save(os.path.join(DIR_RES, "parte_a_q_corregido.npy"), Q_corr)

    print("\n[OK] Parte A completada. Figuras: 01_curvas_roto_vs_corregido.png, "
          "02_evaluacion_20_episodios.png")
    return resultados


if __name__ == "__main__":
    main()
