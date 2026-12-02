from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent.parent / "data"
FUELS = ("gas", "ulsd", "heating_oil", "coal")


def frozen(a) -> np.ndarray:
    a = np.array(a, dtype=float)
    a.flags.writeable = False
    return a


def shock_response(hours: int, persistence: float = 0.9) -> np.ndarray:
    """(t, tau) forecast error in hour t per unit shock in hour tau, for the AR(1) errors of Scenarios.sample."""
    lag = np.subtract.outer(np.arange(hours), np.arange(hours))
    response = np.where(lag >= 0, persistence ** np.abs(lag), 0.0) * np.sqrt(1 - persistence**2)
    response[:, 0] = persistence ** np.arange(hours)
    return response


@dataclass(frozen=True)
class Cluster:
    """A group of identical thermal units."""

    name: str
    fuel: str
    units: int
    unit_mw: float
    heat_rate: float  # Btu/kWh
    pmin: float  # fraction of unit_mw
    ramp: float  # fraction of unit_mw per hour
    min_up: int  # hours
    min_down: int  # hours
    start_fuel: float  # MMBtu per MW started
    fast_start: bool  # can start within the hour, so it needs no day-ahead commitment

    def marginal_cost(self, price: float) -> float:
        """$/MWh at a fuel price in $/MMBtu."""
        return self.heat_rate / 1000 * price

    def start_cost(self, price: float) -> float:
        """$ per unit start at a fuel price in $/MMBtu."""
        return self.start_fuel * self.unit_mw * price


@dataclass(frozen=True)
class Day:
    name: str
    net_load: np.ndarray  # MW: load less imports, nuclear, hydro, solar and other fixed sources
    wind_cf: np.ndarray  # realized wind output per MW of capacity, used as the day-ahead forecast
    fuel_price: dict[str, float]  # $/MMBtu

    def __post_init__(self):
        object.__setattr__(self, "net_load", frozen(self.net_load))
        object.__setattr__(self, "wind_cf", frozen(self.wind_cf))


@dataclass(frozen=True)
class Scenarios:
    wind: np.ndarray  # (S, T) MW
    prob: np.ndarray  # (S,)

    def __post_init__(self):
        object.__setattr__(self, "wind", frozen(np.atleast_2d(self.wind)))
        object.__setattr__(self, "prob", frozen(self.prob))
        assert self.wind.shape[0] == len(self.prob) and np.isclose(self.prob.sum(), 1)

    def __len__(self) -> int:
        return len(self.prob)

    @property
    def expected(self) -> np.ndarray:
        return self.prob @ self.wind

    @classmethod
    def forecast(cls, day: Day, wind_mw: float) -> "Scenarios":
        return cls(wind_mw * day.wind_cf, np.ones(1))

    @classmethod
    def sample(cls, day: Day, wind_mw: float, sigma: float, n: int, seed: int, persistence: float = 0.9) -> "Scenarios":
        """Forecast plus AR(1) errors in output per MW of capacity, clipped to [0, 1], equally likely.

        sigma is the error standard deviation as a fraction of capacity; persistence is the
        hour-to-hour autocorrelation.
        """
        rng = np.random.default_rng(seed)
        shocks = rng.normal(0, sigma, (n, len(day.wind_cf)))
        error = np.empty_like(shocks)
        error[:, 0] = shocks[:, 0]
        for t in range(1, error.shape[1]):
            error[:, t] = persistence * error[:, t - 1] + np.sqrt(1 - persistence**2) * shocks[:, t]
        return cls(wind_mw * np.clip(day.wind_cf + error, 0, 1), np.full(n, 1 / n))

    @classmethod
    def shocked(
        cls, day: Day, wind_mw: float, sigma: float, shocks, size: float, persistence: float = 0.9
    ) -> "Scenarios":
        """The single path with a downward shock of `size` standard deviations in each hour flagged in `shocks`."""
        error = -size * sigma * shock_response(len(day.wind_cf), persistence) @ np.asarray(shocks, dtype=float)
        return cls(wind_mw * np.clip(day.wind_cf + error, 0, 1), np.ones(1))


def load_fleet() -> tuple[Cluster, ...]:
    return tuple(Cluster(**row) for row in pd.read_csv(DATA / "fleet.csv").to_dict("records"))


def load_day(name: str) -> Day:
    h = pd.read_csv(DATA / "days.csv").query("day == @name").sort_values("hour")
    f = pd.read_csv(DATA / "fuel.csv").set_index("day").loc[name]
    return Day(name, h.load - h.fixed, h.wind_cf, {k: float(f[k]) for k in FUELS})
