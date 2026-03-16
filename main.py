import sys

import polars as pl

from approximation.linear_approximation import compute_approximation as linear_compute_approximation
from approximation.plotting import animate_run, plot_saved_layers_by_name
from approximation.quadratic_approximation import compute_approximation as quadratic_compute_approximation
from consts import DEFAULT_SECH4_ARGS


def run_tables() -> None:
    stats = []
    for compute_name, compute_function in [("quadratic", quadratic_compute_approximation), ("linear", linear_compute_approximation)]:
        args = DEFAULT_SECH4_ARGS | {"NAME": f"v2_{compute_name}_sech4_N"}
        res = compute_function(args)
        stats.append({k: f"{v:.3g}" for k, v in res.as_dict().items()} | {"NAME": args["NAME"]})
        plot_saved_layers_by_name(args["NAME"])
    with pl.Config(tbl_rows=100, fmt_str_lengths=100):
        print(pl.DataFrame(stats))


def run_animation(scheme: str = "linear", fps: int = 30) -> None:
    compute_function = linear_compute_approximation if scheme == "linear" else quadratic_compute_approximation
    args = DEFAULT_SECH4_ARGS | {"NAME": f"animation_{scheme}_sech4"}
    print(f"Running {scheme} scheme (N={args['N']}, J={args['J']}, SAVE_EVERY={args['SAVE_EVERY']})...")
    compute_function(args)
    print("Generating animation...")
    path = animate_run(args["NAME"], fps=fps)
    print(f"Animation saved to {path}")


if __name__ == "__main__":
    scheme = sys.argv[1] if len(sys.argv) > 1 else "linear"
    run_animation(scheme=scheme)
