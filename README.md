# Tarea Complementaria 3 — Aprendizaje por Refuerzo

**Carrera:** Ingeniería de Software — 7mo Semestre  
**Materia:** Base de Conocimiento — Docente: Isaac Torres  

Diagnóstico y corrección de un agente Q-Learning en `CartPole-v1`, entrenamiento tabular en `MountainCar-v0` y diseño de un entorno propio de gestión de inventario en Python puro.

## Estructura del repositorio

```
├── main.py                      # Ejecuta las 3 partes en orden y consolida resultados/resultados.json
├── codigo_roto_original.py      # Copia literal del código con 4 errores del enunciado (Parte A)
├── parte_a_diagnostico.py       # Parte A: diagnóstico de los 4 errores, agente corregido y evaluación
├── parte_b_mountaincar.py       # Parte B: Q-Learning tabular (25x25x3) en MountainCar-v0
├── parte_c_entorno_propio.py    # Parte C: EntornoInventario en Python puro (sin Gymnasium) + Q-Learning
├── figuras/                     # Curvas de aprendizaje, trayectorias, demo y política de inventario
├── resultados/                  # CSVs, JSONs y Q-tables (.npy)
└── requirements.txt             # Dependencias de Python
```

## Requisitos y ejecución

```bash
pip install -r requirements.txt
python main.py
```

También se puede ejecutar cada parte de forma independiente:

```bash
python parte_a_diagnostico.py
python parte_b_mountaincar.py
python parte_c_entorno_propio.py
```

## Resumen de resultados

- **Parte A (`CartPole-v1`):** se identificaron y corrigieron los 4 errores (`GAMMA=0`, falta de ε-greedy, asignación `=` en lugar de `+=`, y bootstrapping en estados terminales). Evaluación greedy (20 episodios): `9,4` (roto) → `170,95` (corregido).
- **Parte B (`MountainCar-v0`):** discretización `25 × 25 × 3 = 1.875` entradas, `6.000` episodios (`γ=0.99`, `α=0.2`, `eps_decay=0.9995`). Evaluación greedy: `19/20` episodios alcanzan la meta (media `-186,8` vs. `-200` aleatorio).
- **Parte C (`EntornoInventario`, Python puro):** 31 estados (stock `0..30`), 4 acciones `(0, 6, 12, 18)`. Evaluación en 50 episodios: política Q-Learning `428,7 USD` vs. heurística `(s,S)` `415,6 USD` y aleatoria `15,0 USD`.
