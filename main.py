import polars as pl

from approximation.linear_approximation import compute_approximation
from approximation.plotting import plot_saved_layers_by_name
from consts import DEFAULT_SECH4_ARGS

if __name__ == "__main__":
    stats = []
    full_args = DEFAULT_SECH4_ARGS
    res = compute_approximation(full_args)
    stats.append({k: f"{v:.3g}" for k, v in res.as_dict().items()})
    print(pl.DataFrame(stats))
    plot_saved_layers_by_name(full_args["NAME"])
