from dataclasses import dataclass

import linopy
import numpy as np
import pandas as pd
import xarray as xr

from .data import Cluster, Day, Scenarios, shock_response
from .model import CONTINGENCY, MIP_GAP, RESERVE_PENALTY, UC, VOLL, Solution

SHOCK = 2.0  # size of one shock, in standard deviations


class Adversary:
    """Finds the wind path that makes a given commitment most expensive.

    A path is the forecast lowered by at most `budget` shocks of `size` standard deviations,
    each of which decays like a forecast error. The dispatch problem is replaced by its dual
    so that the path and the dual prices are chosen together. Their products are linear
    because a shock is either present or absent.
    """

    def __init__(
        self,
        fleet: tuple[Cluster, ...],
        day: Day,
        wind_mw: float,
        sigma: float,
        budget: int,
        size: float = SHOCK,
        contingency: float = CONTINGENCY,
    ):
        self.fleet, self.day, self.wind_mw, self.sigma = fleet, day, wind_mw, sigma
        self.budget, self.size, self.contingency = budget, size, contingency
        # Borrow the parameter arrays of the dispatch model.
        self.uc = UC(fleet, day, Scenarios.forecast(day, wind_mw), contingency=contingency)

    def start_cost(self, commitment: xr.DataArray) -> float:
        starts = (commitment - commitment.roll(t=1)).clip(min=0)
        return float((self.uc.start_cost.sel(g=self.uc.slow) * starts).sum())

    def solve(self, commitment: xr.DataArray, solver: str = "highs") -> tuple[Scenarios, float]:
        """The worst path for this commitment and the total cost on it, start-ups included."""
        uc, m = self.uc, linopy.Model()
        t, slow, fast = uc.t, uc.slow, uc.fast
        gs, gf = pd.Index(slow, name="g"), pd.Index(fast, name="g")
        tau = pd.RangeIndex(len(t), name="tau")
        on = commitment.sel(g=slow)
        forecast = xr.DataArray(self.wind_mw * self.day.wind_cf, coords=[t])
        response = xr.DataArray(shock_response(len(t)), coords=[t, tau])
        fast_mw = (uc.units * uc.pmax).sel(g=fast)
        capacity = (uc.pmax.sel(g=slow) * on).sum("g") + fast_mw.sum()

        # Dual variables of the dispatch problem, one per constraint. In the report, price is lambda and the
        # others are mu with the matching label.
        price = m.add_variables(0, VOLL, coords=[t], name="price")  # demand must be served
        surplus = m.add_variables(0, coords=[t], name="surplus")  # output cannot exceed the net load
        reserve = m.add_variables(0, RESERVE_PENALTY, coords=[t], name="reserve")
        y_max = m.add_variables(0, coords=[gs, t], name="y_max")
        y_min = m.add_variables(0, coords=[gs, t], name="y_min")
        ramp_up = m.add_variables(0, coords=[gs, t], name="ramp_up")
        ramp_down = m.add_variables(0, coords=[gs, t], name="ramp_down")
        y_max_fast = m.add_variables(0, coords=[gf, t], name="y_max_fast")

        # The path: shock[tau] = 1 places a shock in hour tau (z in the report). priced and lost are the
        # auxiliary variables theta: lost[t] is price[t] times the wind lost in hour t.
        shock = m.add_variables(coords=[tau], name="shock", binary=True)
        priced = m.add_variables(0, coords=[t, tau], name="priced")  # price[t] if shock[tau], else 0
        lost = m.add_variables(0, coords=[t], name="lost")
        m.add_constraints(shock.sum() <= self.budget, name="budget")
        m.add_constraints(priced - price <= 0, name="priced_price")
        m.add_constraints(priced - VOLL * shock <= 0, name="priced_shock")
        m.add_constraints(
            lost - self.wind_mw * self.size * self.sigma * (response * priced).sum("tau") <= 0, name="lost"
        )
        m.add_constraints(lost - forecast * price <= 0, name="no_wind_left")

        energy = price - surplus - reserve
        ramps = ramp_up.roll(t=-1) - ramp_up + ramp_down - ramp_down.roll(t=-1)
        m.add_constraints(energy - y_max + y_min + ramps <= uc.marginal_cost.sel(g=slow), name="slow")
        m.add_constraints(energy - y_max_fast <= uc.marginal_cost.sel(g=fast), name="fast")
        m.add_constraints(price - surplus <= VOLL, name="shed")

        ramp = uc.ramp.sel(g=slow)
        m.add_objective(
            ((uc.load - forecast) * price).sum()
            + lost.sum()
            - (uc.load * surplus).sum()
            + ((self.contingency - capacity) * reserve).sum()
            + (uc.pmin.sel(g=slow) * on * y_min).sum()
            - (uc.pmax.sel(g=slow) * on * y_max).sum()
            - (ramp * on * ramp_up).sum()
            - (ramp * on.roll(t=1) * ramp_down).sum()
            - (fast_mw * y_max_fast).sum(),
            sense="max",
        )
        options = {
            "highs": {"output_flag": False, "mip_rel_gap": MIP_GAP},
            "gurobi": {"OutputFlag": 0, "MIPGap": MIP_GAP},
        }
        status, condition = m.solve(solver, io_api="direct", **options[solver])
        if status != "ok":
            raise RuntimeError(f"{solver}: {status} ({condition})")
        path = Scenarios.shocked(self.day, self.wind_mw, self.sigma, shock.solution.round().values, self.size)
        return path, self.start_cost(commitment) + float(m.objective.value)


@dataclass(frozen=True)
class RobustPlan:
    plan: Solution
    worst_case: float  # $, the highest cost of the plan over all paths
    bounds: tuple[tuple[float, float], ...]  # (lower, upper) at each iteration


def robust_plan(
    fleet: tuple[Cluster, ...],
    day: Day,
    wind_mw: float,
    sigma: float,
    budget: int,
    size: float = SHOCK,
    tolerance: float = 1e-3,
    max_iterations: int = 40,
    solver: str = "highs",
    contingency: float = CONTINGENCY,
) -> RobustPlan:
    """The commitment with the lowest worst-case cost, by column-and-constraint generation.

    The master problem plans against the paths found so far, which gives a lower bound. The
    adversary finds the worst path for that plan, which gives an upper bound and a new path.
    """
    adversary = Adversary(fleet, day, wind_mw, sigma, budget, size, contingency)
    paths, bounds = [wind_mw * day.wind_cf], []
    for _ in range(max_iterations):
        scenarios = Scenarios(np.array(paths), np.full(len(paths), 1 / len(paths)))
        plan = UC(fleet, day, scenarios, contingency=contingency, worst_case=True).solve(solver)
        path, worst = adversary.solve(plan.commitment, solver)
        bounds.append((plan.cost, worst))
        if worst - plan.cost <= tolerance * worst:
            return RobustPlan(plan, worst, tuple(bounds))
        paths.append(path.wind[0])
    raise RuntimeError(f"no convergence in {max_iterations} iterations: {bounds[-1]}")
