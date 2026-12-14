from scripts.analisis.comun import ALGS, load, save, plt

h = load("history")
fig, (ax, zoom) = plt.subplots(1, 2, figsize=(10, 4))
for name, color in ALGS.items():
    g = h[h.algorithm == name].groupby("evaluations").rmse
    median, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
    for a in (ax, zoom):
        a.plot(median.index, median, color=color, label=name)
        a.fill_between(median.index, q1, q3, color=color, alpha=0.2)
ax.set(yscale="log", xlabel="Objective function evaluations", ylabel="Best-so-far RMSE (kg)")
zoom.set(xlim=(40, 420), ylim=(5, 10), xlabel="Objective function evaluations")
zoom.set_title("GWO and PSO, first 20 iterations")
ax.legend(loc="upper right")
save(fig, "convergence_median_iqr")
