# Stochastic Unit Commitment under Wind Uncertainty

Power system operators decide a day ahead which generating units to switch on, before they know how much wind
there will be. This project compares two ways of making that decision:

- a **reserve rule**, which plans for the wind forecast and keeps spare capacity in case the forecast is wrong, and
- a **two-stage stochastic program**, which plans against many possible wind outcomes at once.

Both plans are evaluated on wind scenarios that were not used to compute them. The test system is built from
public data on the New England generating fleet.

**[Read the report (PDF)](writeup/main.pdf)**

## Result

With the wind capacity in service in late 2026 the two plans cost nearly the same. With more wind and larger
forecast errors the stochastic plan lowers the expected daily cost by 2 to 33 percent. It does so by hedging: it
switches on more low-cost units in advance, which costs slightly more on days with ample wind and far less on
days when wind falls short.

![Saving of the stochastic plan over the best reserve rule](writeup/figures/savings.png)

![The wind-ramp day: capacity switched on in advance and the spread of daily cost](writeup/figures/ramp.png)

## Layout

| Path | Contents |
|---|---|
| `optimization/` | The model: `UC` in `model.py`, data classes and scenario sampling in `data.py` |
| `data/` | `build.py` downloads the public sources and writes the three input tables |
| `solve.py` | Solves all 48 instances and writes `results/` |
| `tests/` | Hand-solved cases and structural checks of the model |
| `results/` | The solved instances, as written by `solve.py` |
| `writeup/` | The report, with scripts that generate its tables and figures from the results |

## Running it

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv run pytest                                  # tests
uv run --group data python data/build.py       # rebuild the input tables from public sources (optional)
uv run python solve.py                         # solve all instances, about 6 minutes
uv run python writeup/tables.py                # tables for the report
uv run --group writeup python writeup/figures.py   # figures for the report
```

The model is written with [linopy](https://linopy.readthedocs.io) and solved with [HiGHS](https://highs.dev).

## Data

All inputs come from the U.S. Energy Information Administration (forms EIA-930, EIA-860M and EIA-923, and
daily spot prices) and the RTS-GMLC test system. The report lists every source.

## License

MIT. The fonts in `writeup/fonts` are distributed under the GUST Font License.
