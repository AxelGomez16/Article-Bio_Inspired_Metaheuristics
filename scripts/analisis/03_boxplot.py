from itertools import combinations
import numpy as np
from scipy.stats import kruskal, mannwhitneyu
from scripts.analisis.comun import ALGS, load, save, plt

f = load("final")
data = {name: f[f.algorithm == name].rmse.to_numpy() for name in ALGS}
fig, ax = plt.subplots(figsize=(6, 4))
ax.boxplot(list(data.values()), showfliers=False)
rng = np.random.default_rng(0)
for i, (name, values) in enumerate(data.items(), 1):
    ax.scatter(rng.normal(i, 0.05, len(values)), values, s=14, color=ALGS[name], alpha=0.7)
ax.set_xticks([1, 2, 3], list(data))
ax.set(yscale="log", ylabel="Final RMSE (kg)")
save(fig, "rmse_boxplot")

print(f.groupby("algorithm").rmse.describe().round(4))
print("Kruskal-Wallis p =", kruskal(*data.values()).pvalue)
pairs = list(combinations(data, 2))
p = [mannwhitneyu(data[a], data[b]).pvalue for a, b in pairs]
previous = 0  # Holm correction
for rank, i in enumerate(np.argsort(p)):
    previous = max(previous, min(1, (len(p) - rank) * p[i]))
    print(f"{pairs[i][0]} vs {pairs[i][1]}: Holm-adjusted p = {previous:.3g}")