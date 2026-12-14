from scripts.analisis.comun import ALGS, load, save, plt

f = load("final")
cols = [f"a{i}" for i in range(1, 8)]
labels = ["HWK", "RHK", "BLK", "BDLK", "BTLK", "GSCK", "ASCK"]
fig, axes = plt.subplots(3, 1, figsize=(7, 6), sharex=True, sharey=True)
for ax, (name, color) in zip(axes, ALGS.items()):
    box = ax.boxplot(f[f.algorithm == name][cols].to_numpy(), patch_artist=True)
    for patch in box["boxes"]:
        patch.set(facecolor=color, alpha=0.5)
    ax.set(ylabel=name, ylim=(-0.05, 1.05))
axes[-1].set_xticks(range(1, 8), labels)
save(fig, "coefficients_boxplot")
print(f.groupby("algorithm")[cols].agg(["median", "std"]).round(3).T)