"""Solve every instance and write results/*.json.

For each day, installed wind capacity and forecast error size:
  - a deterministic plan for each wind reserve level (independent of error size, solved once),
  - a stochastic plan on S_IN sampled wind scenarios,
  - an evaluation of every plan on the same S_OUT new scenarios.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from optimization import UC, Scenarios, load_day, load_fleet

OUT = Path(__file__).parent / "results"
DAYS = ("typical", "cold", "windy", "ramp")
WIND_MW = (3232, 6000, 9000, 12000)  # in service in October 2026 (EIA-860M), then build-out levels
SIGMA = (0.05, 0.08, 0.12)  # day-ahead error s.d. per MW of capacity, after Hodge et al. (2012)
ALPHA = (0.0, 0.1, 0.2, 0.3)  # deterministic wind reserve, fraction of expected wind
S_IN, S_OUT = 200, 500
SEED_IN, SEED_OUT = 1, 2  # shared by all instances, so they differ in parameters and not in noise
QUANTILES = np.linspace(0, 1, 21)


def mw(x) -> list:
    return np.round(np.asarray(x), 0).astype(int).tolist()


def daily(x) -> int:
    """Expected MWh over the day."""
    return round(float(x.sum("t").mean("s")))


def summarize(plan, test) -> dict:
    """The plan's commitment and its evaluation, averaged over scenarios."""
    cost = test.scenario_cost
    return {
        "plan_cost": round(plan.cost),
        "commitment": test.commitment.astype(int).values.tolist(),
        "daily": {"shed": daily(test.shed), "shortfall": daily(test.shortfall), "curtail": daily(test.curtail)},
        "cost": {
            "mean": round(float(cost.mean())),
            "quantiles": np.round(np.quantile(cost, QUANTILES)).astype(int).tolist(),
        },
        "dispatch": mw(test.dispatch.mean("s")),
        "price": {
            "mean": np.round(test.price.mean("s").values, 1).tolist(),
            "p95": np.round(test.price.quantile(0.95, "s").values, 1).tolist(),
        },
    }


def savings(det, stoch) -> dict:
    """Mean saving of the stochastic plan over a deterministic plan with a 95% interval; scenarios are paired."""
    diff = det.scenario_cost - stoch.scenario_cost
    half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
    return {
        "mean": round(float(diff.mean())),
        "ci": [round(float(diff.mean() - half)), round(float(diff.mean() + half))],
    }


def solve_day(name: str) -> list[str]:
    fleet, day = load_fleet(), load_day(name)
    written = []
    for wind_mw in WIND_MW:
        det = {a: UC(fleet, day, Scenarios.forecast(day, wind_mw), reserve=a).solve() for a in ALPHA}
        for sigma in SIGMA:
            start = time.perf_counter()
            new = Scenarios.sample(day, wind_mw, sigma, S_OUT, SEED_OUT)
            stoch = UC(fleet, day, Scenarios.sample(day, wind_mw, sigma, S_IN, SEED_IN)).solve()
            plans = {f"det_{round(100 * a)}": p for a, p in det.items()} | {"stoch": stoch}
            tests = {k: UC(fleet, day, new, commitment=p.commitment).solve() for k, p in plans.items()}
            instance = {
                "day": name,
                "wind_mw": wind_mw,
                "sigma": sigma,
                "net_load": mw(day.net_load),
                "wind_forecast": mw(wind_mw * day.wind_cf),
                "wind_band": {q: mw(np.quantile(new.wind, p, axis=0)) for q, p in (("p5", 0.05), ("p95", 0.95))},
                "plans": {k: summarize(plans[k], tests[k]) for k in plans},
                "savings": {k: savings(tests[k], tests["stoch"]) for k in plans if k != "stoch"},
            }
            path = OUT / f"{name}_{wind_mw}_{round(100 * sigma)}.json"
            path.write_text(json.dumps(instance, separators=(",", ":")))
            written.append(path.name)
            best = min(instance["savings"].values(), key=lambda s: s["mean"])
            print(f"{path.name:24s} {time.perf_counter() - start:5.1f}s  saving vs best rule ${best['mean']:>10,}")
    return written


def main():
    OUT.mkdir(exist_ok=True)
    fleet = load_fleet()
    index = {
        "wind_mw": WIND_MW,
        "sigma": SIGMA,
        "clusters": [c.name for c in fleet],
        "slow": [c.name for c in fleet if not c.fast_start],
        "scenarios": S_OUT,
        "quantiles": QUANTILES.round(2).tolist(),
    }
    (OUT / "index.json").write_text(json.dumps(index, indent=1))
    with ProcessPoolExecutor(max_workers=len(DAYS)) as pool:
        files = [f for written in pool.map(solve_day, DAYS) for f in written]
    print(f"wrote {len(files)} instances to {OUT}")


if __name__ == "__main__":
    main()
