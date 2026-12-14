from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/convergencia"
FIGS = ROOT / "figures/Results"
ALGS = {"GWO": "#1f77b4", "PSO": "#ff7f0e", "CSA": "#2ca02c"}

def load(name):
    return pd.read_csv(DATA / f"{name}.csv")

def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)
    print("Saved", FIGS / f"{name}.pdf")