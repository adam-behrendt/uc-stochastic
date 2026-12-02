from dataclasses import dataclass

import linopy
import numpy as np
import pandas as pd
import xarray as xr

from .data import Cluster, Day, Scenarios

# Absent terms propagate instead of silently counting as zero.
linopy.options["semantics"] = "v1"

VOLL = 10_000.0  # $/MWh of unserved demand
RESERVE_PENALTY = 1_000.0  # $/MWh of reserve shortfall, the New England penalty for 30-minute reserve
CONTINGENCY = 1_252.0  # MW, the largest single unit (a nuclear unit)
MIP_GAP = 1e-4  # relative optimality gap
SOLVER_OPTIONS = {
    "highs": {"output_flag": False, "mip_rel_gap": MIP_GAP},
    "gurobi": {"OutputFlag": 0, "MIPGap": MIP_GAP},
}


@dataclass(frozen=True)
class Solution:
    cost: float  # expected cost, $
    scenario_cost: np.ndarray  # (S,) $
    commitment: xr.DataArray  # (g, t) slow units on
    dispatch: xr.DataArray  # (g, t, s) MW
    shed: xr.DataArray  # (t, s) MW of unserved demand
    curtail: xr.DataArray  # (t, s) MW of wind discarded
    shortfall: xr.DataArray  # (t, s) MW of reserve
    price: xr.DataArray | None = None  # (t, s) $/MWh, available when the commitment is fixed


class UC:
    """Unit commitment over a set of wind scenarios on a cyclic day.

    Variables follow the report: x is decided a day ahead, y once wind is known.
    Slow units are committed once for all scenarios. Dispatch, fast units, unserved
    demand, curtailment and reserve shortfall adapt to each scenario. One scenario
    plus a wind reserve gives the deterministic plan; a fixed commitment gives the
    evaluation of a plan on new scenarios. With worst_case the objective is the cost
    of the most expensive scenario instead of the expected cost.
    """

    def __init__(
        self,
        fleet: tuple[Cluster, ...],
        day: Day,
        scenarios: Scenarios,
        reserve: float = 0.0,
        commitment: xr.DataArray | None = None,
        contingency: float = CONTINGENCY,
        worst_case: bool = False,
    ):
        self.fleet, self.day, self.scenarios = fleet, day, scenarios
        self.reserve, self.contingency, self.worst_case = reserve, contingency, worst_case
        self.m = linopy.Model()
        self.fixed = False
        self.set_parameters()
        self.add_variables()
        self.add_commitment_constraints()
        self.add_dispatch_constraints()
        self.add_reserve_constraints()
        self.set_objective()
        if commitment is not None:
            self.fix_commitment(commitment)

    def set_parameters(self):
        T, price = len(self.day.net_load), self.day.fuel_price
        self.t = pd.RangeIndex(T, name="t")
        self.s = pd.RangeIndex(len(self.scenarios), name="s")
        self.g = pd.Index([c.name for c in self.fleet], name="g")
        self.slow = [c.name for c in self.fleet if not c.fast_start]
        self.fast = [c.name for c in self.fleet if c.fast_start]

        def per_cluster(f):
            return xr.DataArray([f(c) for c in self.fleet], coords=[self.g])

        self.units = per_cluster(lambda c: c.units)
        self.pmax = per_cluster(lambda c: c.unit_mw)
        self.pmin = per_cluster(lambda c: c.pmin * c.unit_mw)
        self.ramp = per_cluster(lambda c: c.ramp * c.unit_mw)
        self.marginal_cost = per_cluster(lambda c: c.marginal_cost(price[c.fuel]))
        self.start_cost = per_cluster(lambda c: c.start_cost(price[c.fuel]))
        self.load = xr.DataArray(self.day.net_load, coords=[self.t])
        self.wind = xr.DataArray(self.scenarios.wind, coords=[self.s, self.t])
        self.prob = xr.DataArray(self.scenarios.prob, coords=[self.s])

    def add_variables(self):
        m, hours = self.m, xr.ones_like(self.load)
        n_slow = self.units.sel(g=self.slow) * hours
        self.x = m.add_variables(0, n_slow, name="x", integer=True)  # slow units on
        self.x_on = m.add_variables(0, n_slow, name="x_on", integer=True)  # start-ups
        self.x_off = m.add_variables(0, n_slow, name="x_off", integer=True)  # shut-downs
        self.y = m.add_variables(0, coords=[self.g, self.t, self.s], name="y")  # output
        self.shed = m.add_variables(0, self.load * xr.ones_like(self.wind), name="y_unserved")
        self.curtail = m.add_variables(0, self.wind, name="y_curtailed")
        self.short = m.add_variables(0, coords=[self.t, self.s], name="y_shortfall")  # reserve shortfall

    def add_commitment_constraints(self):
        m, x, on, off, T = self.m, self.x, self.x_on, self.x_off, len(self.t)
        m.add_constraints(x - x.roll(t=1) == on - off, name="transition")
        for c in self.fleet:
            if c.fast_start:
                continue
            started = sum(on.sel(g=c.name).roll(t=k) for k in range(min(c.min_up, T)))
            stopped = sum(off.sel(g=c.name).roll(t=k) for k in range(min(c.min_down, T)))
            m.add_constraints(started <= x.sel(g=c.name), name=f"min_up[{c.name}]")
            m.add_constraints(stopped <= c.units - x.sel(g=c.name), name=f"min_down[{c.name}]")

    def add_dispatch_constraints(self):
        """Output limits, ramps and the hourly balance.

        Ramp limits carry no allowance for starts and stops, which is harmless as long as
        every slow cluster has ramp >= pmin, as the fleet does.
        """
        m, slow, fast = self.m, self.slow, self.fast
        y, ramp = self.y.sel(g=slow), self.ramp.sel(g=slow)
        m.add_constraints(y <= self.pmax.sel(g=slow) * self.x, name="y_max")
        m.add_constraints(y >= self.pmin.sel(g=slow) * self.x, name="y_min")
        m.add_constraints(y - y.roll(t=1) <= ramp * self.x, name="ramp_up")
        m.add_constraints(y.roll(t=1) - y <= ramp * self.x.roll(t=1), name="ramp_down")
        m.add_constraints(self.y.sel(g=fast) <= (self.units * self.pmax).sel(g=fast), name="y_max_fast")
        m.add_constraints(self.y.sum("g") + self.shed - self.curtail == self.load - self.wind, name="balance")

    def add_reserve_constraints(self):
        """Spare capacity on slow units that are on, plus all unused fast capacity, covers the requirement."""
        slow, fast = self.slow, self.fast
        spare_slow = (self.pmax.sel(g=slow) * self.x - self.y.sel(g=slow)).sum("g")
        spare_fast = (self.units * self.pmax).sel(g=fast).sum() - self.y.sel(g=fast).sum("g")
        requirement = self.contingency + self.reserve * xr.DataArray(self.scenarios.expected, coords=[self.t])
        self.m.add_constraints(spare_slow + spare_fast + self.short >= requirement, name="reserve")

    def set_objective(self):
        if self.worst_case:
            worst = self.m.add_variables(name="worst")
            self.m.add_constraints(self.scenario_cost() - worst <= 0, name="worst_case")
            self.m.add_objective(self.commitment_cost() + worst)
        else:
            self.m.add_objective(self.commitment_cost() + (self.prob * self.scenario_cost()).sum())

    def commitment_cost(self):
        return (self.start_cost.sel(g=self.slow) * self.x_on).sum()

    def scenario_cost(self):
        fuel = (self.marginal_cost * self.y).sum(["g", "t"])
        penalties = VOLL * self.shed.sum("t") + RESERVE_PENALTY * self.short.sum("t")
        return fuel + penalties

    def fix_commitment(self, commitment: xr.DataArray):
        """Hold the commitment of slow units fixed; what remains is a linear program."""
        self.x.fix(commitment)
        for variable in (self.x, self.x_on, self.x_off):
            variable.relax()
        self.fixed = True

    def solve(self, solver: str = "highs", **options) -> Solution:
        """Solve; with the commitment fixed the problem is an LP and the solution carries prices."""
        status, condition = self.m.solve(solver, io_api="direct", **SOLVER_OPTIONS[solver], **options)
        if status != "ok":
            raise RuntimeError(f"{solver}: {status} ({condition})")
        price = (self.m.constraints["balance"].dual / self.prob).transpose("t", "s") if self.fixed else None
        return self.solution(price)

    def resolve(self, solver: str = "highs") -> Solution:
        """Fix the optimal commitment and solve the remaining LP, whose balance duals are the hourly prices."""
        self.fix_commitment(self.x.solution.round())
        return self.solve(solver)

    def solution(self, price: xr.DataArray | None = None) -> Solution:
        scenario_cost = float(self.commitment_cost().solution) + self.scenario_cost().solution
        return Solution(
            cost=float(self.m.objective.value),
            scenario_cost=scenario_cost.values,
            commitment=self.x.solution.round(),
            dispatch=self.y.solution.transpose("g", "t", "s"),
            shed=self.shed.solution.transpose("t", "s"),
            curtail=self.curtail.solution.transpose("t", "s"),
            shortfall=self.short.solution.transpose("t", "s"),
            price=price,
        )
