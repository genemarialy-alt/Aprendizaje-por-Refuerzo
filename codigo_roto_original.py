# -*- coding: utf-8 -*-
"""
CÓDIGO ROTO ORIGINAL (copiado literalmente del enunciado de la Tarea 3, Parte A).

NO se importa desde los scripts de análisis: se conserva como evidencia.
Contiene exactamente los 4 errores conceptuales que se diagnostican y corrigen
en parte_a_diagnostico.py y en el informe:
    E1  GAMMA = 0.0                    -> retorno / bootstrapping anulado
    E2  a = np.argmax(Q[s])            -> sin exploración (epsilon-greedy no usado)
    E3  Q[s][a] = ALPHA * (target - Q) -> asignación en vez de incremento
    E4  done = done or trunc           -> no distingue terminación de truncamiento
                                          y bootstrapea desde el estado terminal
"""

import gymnasium as gym, numpy as np

env = gym.make('CartPole-v1')
N_BINS = 10
limites = [(-2.4, 2.4), (-3.0, 3.0), (-0.3, 0.3), (-3.0, 3.0)]
bins = [np.linspace(l, h, N_BINS - 1) for l, h in limites]

def disc(obs):
    return tuple(int(np.digitize(obs[i], bins[i])) for i in range(4))

Q = np.zeros([N_BINS] * 4 + [2])
ALPHA = 0.1; GAMMA = 0.0; EPSILON = 1.0; EPS_MIN = 0.01; EPS_DECAY = 1.0

for ep in range(3000):
    obs, _ = env.reset(); s = disc(obs); total = 0; done = False
    while not done:
        a = np.argmax(Q[s])  # siempre explotar
        obs2, r, done, trunc, _ = env.step(a)
        s2 = disc(obs2); done = done or trunc
        Q[s][a] = ALPHA * (r + GAMMA * np.max(Q[s2]) - Q[s][a])  # error aqui
        s = s2; total += r

env.close()
