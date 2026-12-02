"""Write the tables of the report from the solved instances in results/."""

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


BASELINE = "det_0"  # the plan with no wind reserve


def robust() -> str:
    """The robust plan of the report: the one with the reference budget."""
    return f"rob_{read_index()['reference']}"


def best_rule(instance: dict) -> str:
    """The deterministic plan with the lowest evaluated cost."""
    rules = {k: v for k, v in instance["plans"].items() if k.startswith("det")}
    return min(rules, key=lambda k: rules[k]["cost"]["mean"])


def saving(instance: dict) -> tuple[float, float, bool]:
    """Saving of the stochastic plan over the best rule: $ per day, percent of the rule's cost, and whether it
    differs from zero."""
    key = best_rule(instance)
    s = instance["savings"][key]
    return s["mean"], 100 * s["mean"] / instance["plans"][key]["cost"]["mean"], s["ci"][0] > 0 or s["ci"][1] < 0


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


def money(x: float) -> str:
    return f"{x / 1e6:.2f}"


def outcomes_table() -> str:
    wind, sigma = FOCUS
    reference = read_index()["reference"]
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        (
            f"\\caption{{Outcomes for the instances with {wind / 1e3:.0f}~GW of wind and $\\sigma = {sigma:.2f}$. "
            r"Expected is the mean daily cost over the evaluation scenarios. Worst case is the highest daily cost over "
            f"all wind paths with at most {reference} shocks. The baseline is the plan with no wind reserve, and the "
            r"best rule is listed where it differs from the baseline. Unserved is demand that is not served, Shortfall is "
            r"reserve below its requirement and Curtailed is wind that is discarded, all as expected values per day.}"
        ),
        r"\label{tab:outcomes}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        (
            r"Day & Plan & \makecell[r]{Expected\\(\$M)} & \makecell[r]{Worst case\\(\$M)} & "
            r"\makecell[r]{Unserved\\(MWh)} & \makecell[r]{Shortfall\\(MWh)} & \makecell[r]{Curtailed\\(MWh)} \\"
        ),
        r"\midrule",
    ]
    for i, (day, label) in enumerate(DAYS.items()):
        instance = read_instance(day, wind, sigma)
        rule = best_rule(instance)
        plans = [(BASELINE, "Baseline")]
        if rule != BASELINE:
            plans.append((rule, f"Best rule, $\\alpha = {int(rule[4:]) / 100:.1f}$"))
        plans += [(robust(), "Robust"), ("stoch", "Stochastic")]
        if i:
            lines.append(r"\addlinespace")
        for j, (key, name) in enumerate(plans):
            plan = instance["plans"][key]
            mwh = plan["daily"]
            row = f"{money(plan['cost']['mean'])} & {money(plan['worst_case'])}"
            row += f" & {mwh['shed']:,} & {mwh['shortfall']:,} & {mwh['curtail']:,}"
            lines.append(f"{label if j == 0 else ''} & {name} & {row} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def budgets_table() -> str:
    """Expected and worst-case cost of every robust plan in the focus instances, with the stochastic plan for reference."""
    index, (wind, sigma) = read_index(), FOCUS
    instances = {day: read_instance(day, wind, sigma) for day in DAYS}
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        (
            f"\\caption{{Robust plans by shock budget $\\Gamma$ for the instances with {wind / 1e3:.0f}~GW of wind and "
            f"$\\sigma = {sigma:.2f}$. Each cell gives the expected daily cost and, in parentheses, the worst-case cost "
            f"over all paths with at most {index['reference']} shocks (\\$M). Coverage is the share of sampled error "
            r"paths whose largest shortfall is within the set.}"
        ),
        r"\label{tab:budgets}",
        r"\begin{tabular}{@{}lr" + "r" * len(DAYS) + "@{}}",
        r"\toprule",
        "Plan & Coverage & " + " & ".join(DAYS.values()) + r" \\",
        r"\midrule",
    ]

    def cells(key):
        plans = [instances[day]["plans"][key] for day in DAYS]
        return " & ".join(f"{money(p['cost']['mean'])} ({money(p['worst_case'])})" for p in plans)

    for budget, share in zip(index["budget"], index["coverage"]):
        lines.append(f"Robust, $\\Gamma = {budget}$ & {100 * share:.0f}\\% & {cells(f'rob_{budget}')} \\\\")
    lines += [r"\addlinespace", f"Stochastic & -- & {cells('stoch')} \\\\"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


if __name__ == "__main__":
    (HERE / "savings.tex").write_text(savings_table() + "\n")
    (HERE / "outcomes.tex").write_text(outcomes_table() + "\n")
    (HERE / "budgets.tex").write_text(budgets_table() + "\n")
