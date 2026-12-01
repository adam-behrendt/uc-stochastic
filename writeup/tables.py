"""Write savings.tex and outcomes.tex from the solved instances in results/."""

import json
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
DAYS = {"typical": "Typical", "cold": "Cold snap", "windy": "Windy", "ramp": "Wind ramp"}
FOCUS = (12000, 0.12)  # installed wind (MW) and error size of the instances examined in detail


def read_index() -> dict:
    return json.loads((RESULTS / "index.json").read_text())


def read_instance(day: str, wind: int, sigma: float) -> dict:
    return json.loads((RESULTS / f"{day}_{wind}_{round(100 * sigma)}.json").read_text())


def best_rule(instance: dict) -> str:
    """The deterministic plan with the lowest evaluated cost."""
    rules = {k: v for k, v in instance["plans"].items() if k != "stoch"}
    return min(rules, key=lambda k: rules[k]["cost"]["mean"])


def saving(instance: dict) -> tuple[float, float, bool]:
    """Saving over the best rule: $ per day, percent of the rule's cost, and whether it differs from zero."""
    rule = best_rule(instance)
    s = instance["savings"][rule]
    return s["mean"], 100 * s["mean"] / instance["plans"][rule]["cost"]["mean"], s["ci"][0] > 0 or s["ci"][1] < 0


def saving_entry(instance: dict) -> str:
    dollars, percent, significant = saving(instance)
    text = f"{round(dollars / 1e3):,} ({round(percent, 1) or 0.0:.1f}\\%)".replace("-", "$-$")  # `or` drops -0.0
    return f"\\textbf{{{text}}}" if significant else text


def savings_table() -> str:
    index = read_index()
    sigmas = index["sigma"]
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        (
            r"\caption{Saving of the stochastic plan over the best reserve rule (\$ thousands per day), with the percentage "
            r"of the rule's expected daily cost in parentheses. Values in bold differ from zero at the 95\% level.}"
        ),
        r"\label{tab:savings}",
        r"\begin{tabular}{@{}ll" + "r" * len(sigmas) + "@{}}",
        r"\toprule",
        r"Day & Wind (GW) & " + " & ".join(f"$\\sigma = {s:.2f}$" for s in sigmas) + r" \\",
        r"\midrule",
    ]
    for i, (day, label) in enumerate(DAYS.items()):
        if i:
            lines.append(r"\addlinespace")
        for j, wind in enumerate(index["wind_mw"]):
            entries = [saving_entry(read_instance(day, wind, s)) for s in sigmas]
            lines.append(f"{label if j == 0 else ''} & {wind / 1e3:.1f} & " + " & ".join(entries) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def outcomes_table() -> str:
    wind, sigma = FOCUS
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        (
            f"\\caption{{Expected daily outcomes for the instances with {wind / 1e3:.0f}~GW of wind and $\\sigma = {sigma:.2f}$. "
            r"Unserved is demand that is not served, Shortfall is reserve below its requirement and Curtailed is wind "
            r"that is discarded.}"
        ),
        r"\label{tab:outcomes}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        (
            r"Day & Plan & \makecell[r]{Cost\\(\$M)} & \makecell[r]{Unserved\\(MWh)} & "
            r"\makecell[r]{Shortfall\\(MWh)} & \makecell[r]{Curtailed\\(MWh)} \\"
        ),
        r"\midrule",
    ]
    for i, (day, label) in enumerate(DAYS.items()):
        instance = read_instance(day, wind, sigma)
        rule = best_rule(instance)
        plans = [("det_0", "Rule, $\\alpha = 0$"), ("stoch", "Stochastic")]
        if rule != "det_0":
            plans.insert(1, (rule, f"Best rule, $\\alpha = {int(rule[4:]) / 100:.1f}$"))
        if i:
            lines.append(r"\addlinespace")
        for j, (key, name) in enumerate(plans):
            plan = instance["plans"][key]
            cost, mwh = plan["cost"]["mean"] / 1e6, plan["daily"]
            row = f"{cost:.2f} & {mwh['shed']:,} & {mwh['shortfall']:,} & {mwh['curtail']:,}"
            lines.append(f"{label if j == 0 else ''} & {name} & {row} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


if __name__ == "__main__":
    (HERE / "savings.tex").write_text(savings_table() + "\n")
    (HERE / "outcomes.tex").write_text(outcomes_table() + "\n")
