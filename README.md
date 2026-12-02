# Stochastic Unit Commitment under Wind Uncertainty

Power system operators decide a day ahead which generating units to switch on, before they know how much wind
there will be. This project compares three ways of making that decision:

- a **reserve rule**, which plans for the wind forecast and keeps spare capacity in case the forecast is wrong,
- a **two-stage stochastic program**, which minimizes the expected cost over many possible wind outcomes, and
- a **robust program**, which minimizes the cost of the worst outcome in a given set.

All plans are evaluated on wind scenarios that were not used to compute them. The test system is built from
public data on the New England generating fleet.

**[Read the report (PDF)](writeup/main.pdf)**

## Result

With the wind capacity in service in late 2026 the three plans cost nearly the same. With more wind and larger
forecast errors the stochastic plan lowers the expected daily cost by 2 to 33 percent relative to the best rule.
It does so by hedging: it switches on more low-cost units in advance, which costs slightly more on days with ample
wind and far less on days when wind falls short. The robust plan lowers the cost of unfavorable days as
much as the stochastic plan or slightly more, at an expected cost that is 1 percent higher at the median.

![Saving of each plan over the baseline, the plan with no wind reserve](writeup/figures/savings.png)

![The wind-ramp day: capacity switched on in advance and the spread of daily cost](writeup/figures/ramp.png)

## Layout

| Path | Contents |
|---|---|
| `optimization/` | The model: `UC` in `model.py`, the robust plan in `robust.py`, data classes and scenario sampling in `data.py` |
| `data/` | `build.py` downloads the public sources and writes the three input tables |
| `solve.py` | Solves all 48 instances with every plan and writes `results/` |
| `tests/` | Hand-solved cases and structural checks of the model |
| `results/` | The solved instances, as written by `solve.py` |
| `writeup/` | The report, with scripts that generate its tables and figures from the results |

## Running it

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv run pytest                                  # tests
uv run --group data python data/build.py       # rebuild the input tables from public sources (optional)
uv run python solve.py                         # solve all instances, about 45 minutes
uv run python writeup/tables.py                # tables for the report
uv run --group writeup python writeup/figures.py   # figures for the report
```

The model is written with [linopy](https://linopy.readthedocs.io) and solved with [HiGHS](https://highs.dev).

## Data

All inputs come from the U.S. Energy Information Administration (forms EIA-930, EIA-860M and EIA-923, and
daily spot prices) and the RTS-GMLC test system. The report lists every source.

## License

MIT. The fonts in `writeup/fonts` are distributed under the GUST Font License.
