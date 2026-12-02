"""Draw writeup/figures/* from the solved instances in results/."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from tables import BASELINE, DAYS, FOCUS, best_rule, read_index, read_instance, robust

HERE = Path(__file__).parent
FIGURES = HERE / "figures"
FLEET = HERE.parent / "data" / "fleet.csv"

INK, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#dcdcdc"
RULE, ROBUST, STOCH = "#f47230", "#2f9e6e", "#257de0"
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
    plans = {BASELINE: ("Reserve rule", RULE), robust(): ("Robust plan", ROBUST), "stoch": ("Stochastic plan", STOCH)}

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


def savings_by_wind(sigma=FOCUS[1]):
    """Saving of each plan over the baseline, in expected cost and in the 95th percentile of cost, by installed wind."""
    index = read_index()
    winds, q95 = index["wind_mw"], index["quantiles"].index(0.95)
    titles = {"typical": "Typical day", "cold": "Cold snap", "windy": "Windy day", "ramp": "Wind-ramp day"}
    plans = {
        "rule": ("Best reserve rule", RULE, "o"),
        "robust": ("Robust plan", ROBUST, "s"),
        "stoch": ("Stochastic plan", STOCH, "D"),
    }
    rows = {"mean": "Saving in expected cost (%)", "q95": "Saving in 95th-percentile\ncost (%)"}

    def percent(instance, key, measure):
        base, plan = instance["plans"][BASELINE]["cost"], instance["plans"][key]["cost"]
        if measure == "mean":
            return 100 * (base["mean"] - plan["mean"]) / base["mean"]
        return 100 * (base["quantiles"][q95] - plan["quantiles"][q95]) / base["quantiles"][q95]

    def interval(instance, key):
        if key == BASELINE:
            return 0.0
        low, high = instance["gain"][key]["ci"]
        return 100 * (high - low) / 2 / instance["plans"][BASELINE]["cost"]["mean"]

    fig, axes = plt.subplots(len(rows), len(DAYS), figsize=(WIDTH, 3.9), sharex=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.04, hspace=0.08)
    gw = [w / 1e3 for w in winds]
    for row, (measure, label) in zip(axes, rows.items()):
        for ax, day in zip(row, DAYS):
            instances = [read_instance(day, wind, sigma) for wind in winds]
            keys = {
                "rule": [best_rule(i) for i in instances],
                "robust": [robust()] * len(winds),
                "stoch": ["stoch"] * len(winds),
            }
            for name, (legend, color, marker) in plans.items():
                values = [percent(i, k, measure) for i, k in zip(instances, keys[name])]
                ax.plot(gw, values, color=color, marker=marker, markersize=3.5, lw=1.3, label=legend)
                if measure == "mean":  # 95% interval of the paired difference from the baseline
                    half = [interval(i, k) for i, k in zip(instances, keys[name])]
                    ax.errorbar(gw, values, yerr=half, fmt="none", ecolor=color, elinewidth=0.8, capsize=1.5)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_xticks(gw, [f"{w:.1f}".removesuffix(".0") for w in gw])
            ax.set_ylim(bottom=min(ax.get_ylim()[0], -1), top=max(ax.get_ylim()[1], 5))
        row[0].set_ylabel(label)
    for ax, day in zip(axes[0], DAYS):
        ax.set_title(titles[day])
    fig.supxlabel("Installed wind (GW)", fontsize=9)
    axes[0][0].legend(loc="upper left", frameon=False, fontsize=7, handlelength=1.6)
    save(fig, "savings")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    ramp_day()
    savings_by_wind()
