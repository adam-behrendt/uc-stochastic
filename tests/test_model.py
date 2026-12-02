from itertools import combinations

import numpy as np
import pytest

from optimization import UC, Adversary, Cluster, Day, Scenarios, load_day, load_fleet, robust_plan
from optimization.model import MIP_GAP


def cluster(
    name, units=1, mw=100.0, heat_rate=10_000.0, pmin=0.5, ramp=1.0, min_up=1, min_down=1, start_fuel=0.0, fast=False
):
    return Cluster(name, "gas", units, mw, heat_rate, pmin, ramp, min_up, min_down, start_fuel, fast)


def day(load, wind_cf=None):
    load = np.asarray(load, dtype=float)
    return Day("test", load, np.zeros_like(load) if wind_cf is None else wind_cf, {"gas": 1.0})


def solve(fleet, d, wind_mw=0.0, **kwargs):
    kwargs.setdefault("contingency", 0.0)
    uc = UC(fleet, d, Scenarios.forecast(d, wind_mw), **kwargs)
    return uc, uc.solve()


# Shape: every constraint row has exactly the terms the formulation says it has.


def rows_and_terms(con):
    active = con.labels.values != -1
    terms = (con.vars.values != -1).sum(axis=-1)
    return active.sum(), set(terms[active].ravel())


@pytest.fixture(scope="module")
def real():
    fleet, d = load_fleet(), load_day("ramp")
    return UC(fleet, d, Scenarios(np.tile(3232 * d.wind_cf, (3, 1)), np.ones(3) / 3), reserve=0.2), fleet


def test_constraint_shapes(real):
    uc, fleet = real
    G, T, S = len(fleet), 24, 3
    slow = [c for c in fleet if not c.fast_start]
    fast = len(fleet) - len(slow)
    expected = {
        "transition": (len(slow) * T, {4}),
        "y_max": (len(slow) * T * S, {2}),
        "y_min": (len(slow) * T * S, {2}),
        "ramp_up": (len(slow) * T * S, {3}),
        "ramp_down": (len(slow) * T * S, {3}),
        "y_max_fast": (fast * T * S, {1}),
        "balance": (T * S, {G + 2}),
        "reserve": (T * S, {2 * len(slow) + fast + 1}),
    }
    for name, shape in expected.items():
        assert rows_and_terms(uc.m.constraints[name]) == shape, name


def test_min_up_down_window_terms(real):
    uc, fleet = real
    for c in fleet:
        if c.fast_start:
            continue
        for kind, hours in (("min_up", c.min_up), ("min_down", c.min_down)):
            assert rows_and_terms(uc.m.constraints[f"{kind}[{c.name}]"]) == (24, {min(hours, 24) + 1}), (kind, c.name)


# Small cases with answers worked out by hand. Gas is $1/MMBtu, so cost in $/MWh = heat rate / 1000.
# The day is cyclic: the hour before the first is the last.


def test_merit_order_and_price():
    fleet = (cluster("cheap", units=2, heat_rate=10_000), cluster("dear", heat_rate=20_000))
    uc, sol = solve(fleet, day([150, 150]))
    assert sol.dispatch.sel(g="cheap").values.ravel() == pytest.approx([150, 150])
    assert sol.cost == pytest.approx(2 * 150 * 10)
    assert uc.resolve().price.values.ravel() == pytest.approx([10, 10])


def test_ramp_limit_sheds_the_gap():
    fleet = (cluster("slow", mw=200, ramp=0.25),)  # 50 MW per hour
    _, sol = solve(fleet, day([100, 200, 150]))  # 150 -> 100 wraps around within the ramp limit
    assert sol.shed.values.ravel() == pytest.approx([0, 50, 0])


def test_price_is_voll_when_shedding():
    uc, sol = solve((cluster("only", mw=100, pmin=0.0),), day([120]))
    assert sol.shed.item() == pytest.approx(20)
    assert uc.resolve().price.item() == pytest.approx(10_000)


@pytest.mark.parametrize("min_up, online", [(1, [0, 1, 0, 0]), (3, [1, 1, 1, 0])])
def test_min_up_keeps_unit_on(min_up, online):
    # Hour 4 load (60) is below base + peak minimum output (100), so the peak unit must be off then.
    fleet = (cluster("base", units=2, min_down=1), cluster("peak", heat_rate=20_000, min_up=min_up, start_fuel=1.0))
    _, sol = solve(fleet, day([100, 250, 100, 60]))
    assert sol.commitment.sel(g="peak").values == pytest.approx(online)


def test_contingency_reserve_commits_spare_unit():
    fleet = (cluster("base", units=3, pmin=0.2),)
    _, sol = solve(fleet, day([150, 150]), contingency=100)
    assert sol.commitment.values.ravel() == pytest.approx([3, 3])


def test_reserve_shortfall_before_shedding():
    uc, sol = solve((cluster("only", pmin=0.0),), day([90]), contingency=50)
    assert sol.shed.item() == pytest.approx(0)
    assert sol.shortfall.item() == pytest.approx(40)
    assert uc.resolve().price.item() == pytest.approx(10 + 1_000)  # energy plus the reserve it displaces


def test_idle_fast_capacity_counts_as_reserve():
    fleet = (cluster("base", units=2, pmin=0.2), cluster("peaker", mw=50, units=2, heat_rate=30_000, fast=True))
    _, sol = solve(fleet, day([150]), contingency=100)
    assert sol.commitment.item() == pytest.approx(2)  # 50 MW spare on the base units + 100 MW of idle peakers
    assert sol.dispatch.sel(g="peaker").item() == pytest.approx(0)


def test_wind_reserve_commits_spare_unit():
    # 80 MW is left after wind. One unit serves it; a second must run at its minimum and displace wind,
    # which only pays off once the wind reserve (50 MW at alpha = 0.5) exceeds the 20 MW spare on one unit.
    fleet, d = (cluster("base", units=3),), day([180], wind_cf=np.ones(1))
    for alpha, units in ((0.0, 1), (0.5, 2)):
        _, sol = solve(fleet, d, wind_mw=100, reserve=alpha)
        assert sol.commitment.item() == pytest.approx(units)


def test_surplus_wind_is_curtailed():
    _, sol = solve((cluster("only"),), day([50], wind_cf=np.ones(1)), wind_mw=80)
    assert sol.curtail.item() == pytest.approx(30)
    assert sol.cost == pytest.approx(0)


@pytest.mark.parametrize("min_down, online", [(1, [1, 1, 0, 1]), (3, [0, 1, 0, 0])])
def test_min_down_wraps_around_midnight(min_down, online):
    # No load in hour 3 forces the unit off. With three hours of down time it can run for one hour only,
    # and it picks hour 2, the hour with the most load.
    _, sol = solve((cluster("only", min_down=min_down),), day([80, 100, 0, 90]))
    assert sol.commitment.values.ravel() == pytest.approx(online)


def test_prices_differ_by_scenario():
    # Wind is 0 or 100 MW, so the last unit dispatched is the dear one in the first scenario and the cheap one in the second.
    fleet = (cluster("cheap", pmin=0.0), cluster("dear", heat_rate=20_000, pmin=0.0))
    uc = UC(fleet, day([150]), Scenarios(np.array([[0.0], [100.0]]), np.array([0.25, 0.75])), contingency=0.0)
    uc.solve()
    assert uc.resolve().price.values.ravel() == pytest.approx([20, 10])


# Identities that hold when the three modes share one formulation.


@pytest.fixture(scope="module")
def plan():
    fleet, d = load_fleet(), load_day("ramp")
    uc = UC(fleet, d, Scenarios.forecast(d, 3232), reserve=0.2)
    return fleet, d, uc, uc.solve()


def test_resolve_reproduces_cost(plan):
    _, _, uc, sol = plan
    assert uc.resolve().cost == pytest.approx(sol.cost, rel=1e-6)


def test_expected_cost_is_probability_weighted(plan):
    fleet, d, _, _ = plan
    rng = np.random.default_rng(0)
    wind = 3232 * np.clip(d.wind_cf + rng.normal(0, 0.1, (4, 24)), 0, 1)
    sol = UC(fleet, d, Scenarios(wind, np.array([0.1, 0.2, 0.3, 0.4]))).solve()
    assert sol.cost == pytest.approx(np.dot([0.1, 0.2, 0.3, 0.4], sol.scenario_cost), rel=1e-6)


def test_copied_scenarios_change_nothing(plan):
    fleet, d, _, _ = plan
    one = UC(fleet, d, Scenarios.forecast(d, 3232)).solve()
    five = UC(fleet, d, Scenarios(np.tile(3232 * d.wind_cf, (5, 1)), np.ones(5) / 5)).solve()
    assert five.cost == pytest.approx(one.cost, rel=2 * MIP_GAP)  # two separate MIP solves


def test_fixed_commitment_reproduces_plan_cost(plan):
    fleet, d, _uc, sol = plan
    replay = UC(fleet, d, Scenarios.forecast(d, 3232), reserve=0.2, commitment=sol.commitment).solve()
    assert replay.cost == pytest.approx(sol.cost, rel=1e-6)


# Scenario sampler.


def test_sampled_errors_have_target_spread_and_persistence():
    d = day(np.full(24, 1000.0), wind_cf=np.full(24, 0.5))  # mid-range forecast, so clipping is rare
    s = Scenarios.sample(d, 1000.0, sigma=0.08, n=20_000, seed=0)
    error = s.wind / 1000.0 - 0.5
    assert error.std() == pytest.approx(0.08, rel=0.02)
    assert np.corrcoef(error[:, 1:].ravel(), error[:, :-1].ravel())[0, 1] == pytest.approx(0.9, abs=0.01)
    assert s.prob.sum() == pytest.approx(1)


# Robust plan. A shock lowers wind by `size` standard deviations and then decays like a forecast error.


def test_worst_case_objective_is_the_dearest_scenario():
    fleet = (cluster("cheap", pmin=0.0), cluster("dear", heat_rate=20_000, pmin=0.0))
    scenarios = Scenarios(np.array([[0.0], [100.0]]), np.array([0.25, 0.75]))  # costs 2000 and 500
    assert UC(fleet, day([150]), scenarios, contingency=0.0).solve().cost == pytest.approx(875)
    assert UC(fleet, day([150]), scenarios, contingency=0.0, worst_case=True).solve().cost == pytest.approx(2000)


def test_shock_decays_and_wind_stays_nonnegative():
    d = day(np.full(6, 1000.0), wind_cf=np.full(6, 0.5))
    wind = Scenarios.shocked(d, 100.0, 0.1, [0, 0, 1, 0, 0, 0], size=2.0).wind[0]
    drop = 100 * 2.0 * 0.1 * np.sqrt(1 - 0.9**2)
    assert wind == pytest.approx([50, 50, 50 - drop, 50 - 0.9 * drop, 50 - 0.81 * drop, 50 - 0.729 * drop])
    first = Scenarios.shocked(d, 100.0, 0.1, [1, 0, 0, 0, 0, 0], size=2.0).wind[0]
    assert first[:2] == pytest.approx([30, 32])  # the first error has the full standard deviation
    low = day(np.full(6, 1000.0), wind_cf=np.full(6, 0.05))
    assert Scenarios.shocked(low, 100.0, 0.1, np.ones(6), size=2.0).wind.min() == 0


def small_system(wind_cf):
    fleet = (
        cluster("base", units=3, ramp=0.6, min_up=2, start_fuel=5.0),
        cluster("peaker", mw=40, units=2, heat_rate=30_000, fast=True),
    )
    d = day([180, 260, 320, 300, 240, 200], wind_cf=np.asarray(wind_cf, dtype=float))
    return fleet, d


@pytest.mark.parametrize("wind_cf", [[0.5, 0.6, 0.7, 0.6, 0.5, 0.4], [0.1, 0.5, 0.05, 0.3, 0.1, 0.6]])
@pytest.mark.parametrize("contingency", [0.0, 60.0])
def test_adversary_matches_enumeration(wind_cf, contingency):
    # The second forecast is low enough that shocks drive wind to zero in some hours.
    fleet, d = small_system(wind_cf)
    wind_mw, sigma, budget = 200.0, 0.2, 2
    u = UC(fleet, d, Scenarios.forecast(d, wind_mw), contingency=contingency).solve().commitment
    costs = []
    for n in range(budget + 1):
        for hours in combinations(range(6), n):
            path = Scenarios.shocked(d, wind_mw, sigma, np.isin(np.arange(6), hours), size=2.0)
            costs.append(UC(fleet, d, path, commitment=u, contingency=contingency).solve().cost)
    adversary = Adversary(fleet, d, wind_mw, sigma, budget, contingency=contingency)
    assert adversary.solve(u)[1] == pytest.approx(max(costs), rel=1e-6)
    assert Adversary(fleet, d, wind_mw, sigma, 0, contingency=contingency).solve(u)[1] == pytest.approx(costs[0])


def test_robust_plan_by_hand():
    # Forecast wind is 60 MW, so 90 MW remains and one unit is enough. One shock removes 40 MW of wind.
    # One unit would then shed 30 MW, so the robust plan runs two and pays 130 MW x $10 in the worst case.
    fleet, d = (cluster("base", units=2),), day([150], wind_cf=np.array([0.6]))
    assert UC(fleet, d, Scenarios.forecast(d, 100.0), contingency=0.0).solve().commitment.item() == pytest.approx(1)
    robust = robust_plan(fleet, d, 100.0, 0.2, budget=1, contingency=0.0)
    assert robust.plan.commitment.item() == pytest.approx(2)
    assert robust.worst_case == pytest.approx(1300)


def test_robust_plan_on_a_real_day():
    fleet, d = load_fleet(), load_day("ramp")
    wind_mw, sigma, budget = 12_000, 0.12, 2
    robust = robust_plan(fleet, d, wind_mw, sigma, budget)
    lower, upper = np.array(robust.bounds).T
    assert np.all(np.diff(lower) >= -2 * MIP_GAP * lower[:-1])  # each added path can only raise the lower bound
    assert upper[-1] - lower[-1] <= 1e-3 * upper[-1]

    adversary = Adversary(fleet, d, wind_mw, sigma, budget)
    path, worst = adversary.solve(robust.plan.commitment)
    assert worst == pytest.approx(robust.worst_case)
    assert UC(fleet, d, path, commitment=robust.plan.commitment).solve().cost == pytest.approx(worst, rel=1e-6)

    forecast_plan = UC(fleet, d, Scenarios.forecast(d, wind_mw)).solve()
    assert robust.worst_case < adversary.solve(forecast_plan.commitment)[1]


def test_robust_plan_matches_direct_solution_over_all_paths():
    # With one shock there are 25 paths, few enough to give each its own dispatch and solve in one step.
    fleet, d = load_fleet(), load_day("windy")
    wind_mw, sigma = 9_000, 0.12
    paths = [Scenarios.shocked(d, wind_mw, sigma, np.arange(24) == h, size=2.0).wind[0] for h in range(24)]
    paths.append(wind_mw * d.wind_cf)
    direct = UC(fleet, d, Scenarios(np.array(paths), np.full(25, 1 / 25)), worst_case=True).solve()
    robust = robust_plan(fleet, d, wind_mw, sigma, budget=1)
    assert robust.worst_case == pytest.approx(direct.cost, rel=2e-3)
    assert len(robust.bounds) < 25
