"""Draw writeup/figures/* from the solved instances in results/."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from tables import DAYS, FOCUS, read_index, read_instance, saving

HERE = Path(__file__).parent
FIGURES = HERE / "figures"
FLEET = HERE.parent / "data" / "fleet.csv"

INK, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#dcdcdc"
RULE, STOCH = "#f47230", "#257de0"
BLUES = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
WIDTH = 6.2  # text width, inches

for f in (HERE / "fonts").glob("*.otf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update(
    {
        "font.family": "TeX Gyre Pagella",
        "mathtext.fontset": "custom",
        "mathtext.rm": "TeX Gyre Pagella",
        "mathtext.it": "TeX Gyre Pagella:italic",
        "font.size": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
    }
)


def save(fig, name: str):
    """A PDF for the report and a PNG for the README."""
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=200)


def ramp_day(day="ramp", wind=FOCUS[0], sigma=FOCUS[1]):
    """Slow capacity switched on a day ahead against the uncertain remaining demand, and the spread of daily cost."""
    instance, index = read_instance(day, wind, sigma), read_index()
    unit_mw = pd.read_csv(FLEET, index_col="name").unit_mw
    hours = np.arange(1, 25)
    plans = {"det_0": ("Reserve rule", RULE), "stoch": ("Stochastic plan", STOCH)}

    def slow_capacity(plan):  # GW switched on
        return sum(np.array(n) * unit_mw[g] for g, n in zip(index["slow"], plan["commitment"])) / 1e3

    net, band = np.array(instance["net_load"]), instance["wind_band"]
    low, high = (net - np.array(band["p95"])) / 1e3, (net - np.array(band["p5"])) / 1e3
    forecast = (net - np.array(instance["wind_forecast"])) / 1e3

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.6), layout="constrained", gridspec_kw={"height_ratios": [2, 1]})
    fig.get_layout_engine().set(hspace=0.12)

    ax = axes[0]
    ax.fill_between(hours, low, high, color=BAND, lw=0, label="Remaining demand, 5th to 95th percentile")
    ax.plot(hours, forecast, color=MUTED, lw=1.0, ls=(0, (3, 2)), label="Remaining demand, forecast")
    for key, (label, color) in plans.items():
        capacity = slow_capacity(instance["plans"][key])
        ax.plot(hours, capacity, color=color, drawstyle="steps-mid", label=f"{label}: slow capacity on")
    ax.set_title("(a)  Slow capacity switched on the day before, against uncertain remaining demand", loc="left")
    ax.set_ylabel("Power (GW)")
    ax.set_xlabel("Hour of day")
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_xlim(1, 24)
    ax.set_ylim(0, 1.4 * high.max())
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)

    ax = axes[1]
    k = {q: index["quantiles"].index(q) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    stats = []
    for key, (label, _) in plans.items():
        cost = instance["plans"][key]["cost"]
        q = np.array(cost["quantiles"]) / 1e6
        box = {"whislo": q[k[0.05]], "q1": q[k[0.25]], "med": q[k[0.5]], "q3": q[k[0.75]], "whishi": q[k[0.95]]}
        stats.append(box | {"label": label, "mean": cost["mean"] / 1e6, "fliers": []})
    mean = {"marker": "D", "markerfacecolor": INK, "markeredgecolor": INK, "markersize": 4}
    boxes = ax.bxp(stats, orientation="horizontal", showmeans=True, widths=0.5, patch_artist=True,
                   medianprops={"color": INK}, meanprops=mean)  # fmt: skip
    for box, (_, color) in zip(boxes["boxes"], plans.values()):
        box.set(facecolor=color, alpha=0.35, edgecolor=color)
    ax.set_title(f"(b)  Daily cost over the {index['scenarios']} evaluation scenarios (lower is better)", loc="left")
    ax.set_xlabel("Daily cost (\\$ million)")
    ax.set_xlim(left=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    save(fig, "ramp")


def savings_grid():
    """Saving over the best rule, as a percentage of its cost, by wind capacity and error size for each day."""
    index = read_index()
    winds, sigmas = index["wind_mw"], index["sigma"]
    titles = {"typical": "Typical day", "cold": "Cold snap", "windy": "Windy day", "ramp": "Wind-ramp day"}
    cmap, norm = LinearSegmentedColormap.from_list("blues", BLUES), PowerNorm(0.5, vmin=0, vmax=35)
    fig, axes = plt.subplots(1, len(DAYS), figsize=(WIDTH, 2.5), sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.03)
    for ax, day in zip(axes, DAYS):
        cells = [[saving(read_instance(day, wind, sigma)) for sigma in sigmas] for wind in winds]
        percent = np.array([[c[1] for c in row] for row in cells])
        mesh = ax.pcolormesh(np.clip(percent, 0, None), cmap=cmap, norm=norm, edgecolors="white", linewidth=1.5)
        for (i, j), value in np.ndenumerate(percent):
            text = "0" if abs(value) < 0.05 else f"{value:.1f}".replace("-", "\u2212")
            significant = cells[i][j][2]
            color = "white" if norm(max(value, 0)) > 0.5 else (INK if significant else MUTED)
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=8, color=color)
        ax.set_title(titles[day])
        ax.set_xticks(np.arange(len(sigmas)) + 0.5, [f"{s:.2f}" for s in sigmas])
        ax.set_yticks(np.arange(len(winds)) + 0.5, [f"{w / 1e3:.1f}".removesuffix(".0") for w in winds])
        ax.tick_params(length=0)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Installed wind (GW)")
    fig.supxlabel("Wind forecast error \u03c3 (fraction of installed wind capacity)", fontsize=9)
    bar = fig.colorbar(mesh, ax=axes, shrink=0.9, aspect=18, pad=0.02, ticks=[0, 1, 5, 10, 20, 30])
    bar.set_label("Saving (%)", fontsize=8)
    bar.ax.tick_params(labelsize=7, length=0)
    bar.outline.set_visible(False)
    save(fig, "savings")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    ramp_day()
    savings_grid()
