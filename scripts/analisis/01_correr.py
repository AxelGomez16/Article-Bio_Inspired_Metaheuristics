import random, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / "scripts/Metaheuristics_Algorithms"
sys.path[:0] = [str(SUB / "src"), str(SUB / "scripts/examples/metaheuristics_algorithms/bioinspired/sheep_weight_estimation")]
from main_sheep import SheepWeightEstimator

RUNS = 30
OUT = ROOT / "results/convergencia"
OUT.mkdir(parents=True, exist_ok=True)

def diversity(population):
    x = np.array(population)
    return np.abs(np.median(x, axis=0) - x).mean()

estimator = SheepWeightEstimator()
history, final = [], []
for run in range(RUNS):
    seed = 42 + run
    random.seed(seed)  # GWO uses the global generator
    results = {"GWO": estimator.run_sheep_gwo(),
               "PSO": estimator.run_sheep_pso(seed=seed),
               "CSA": estimator.run_sheep_csa(seed=seed)}
    for name, r in results.items():
        for t, (best, pop) in enumerate(zip(r.fitness_history, r.population_history[1:]), 1):
            history.append([name, run, t, 20 * (t + 1), best, diversity(pop)])
        final.append([name, run, r.best_fitness, *r.best_position])
    print(f"=== run {run + 1}/{RUNS} done ===")

pd.DataFrame(history, columns=["algorithm", "run", "iteration", "evaluations", "rmse", "diversity"]).to_csv(OUT / "history.csv", index=False)
pd.DataFrame(final, columns=["algorithm", "run", "rmse"] + [f"a{i}" for i in range(1, 8)]).to_csv(OUT / "final.csv", index=False)

#for s in 01_correr 02_convergencia 03_boxplot 04_diversidad 05_coeficientes; do
#  /usr/local/bin/python3 scripts/analisis/$s.py || break
#done