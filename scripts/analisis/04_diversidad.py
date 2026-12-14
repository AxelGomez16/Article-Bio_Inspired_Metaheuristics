from scripts.analisis.comun import ALGS, load, save, plt

h = load("history")
dmax = h.groupby(["algorithm", "run"]).diversity.transform("max")
h["exploration"] = 100 * h.diversity / dmax
h["exploitation"] = 100 * (dmax - h.diversity) / dmax
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, name in zip(axes, ALGS):
    m = h[h.algorithm == name].groupby("iteration")[["exploration", "exploitation"]].median()
    ax.plot(m.index, m.exploration, label="Exploration")
    ax.plot(m.index, m.exploitation, "--", label="Exploitation")
    ax.set(title=name, xlabel="Iteration")
axes[0].set_ylabel("Percentage (%)")
axes[0].legend()
save(fig, "exploration_exploitation")