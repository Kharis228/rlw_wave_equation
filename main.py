import polars as pl

from approximation.linear_approximation import compute_approximation as linear_compute_approximation
from approximation.quadratic_approximation import compute_approximation as quadratic_compute_approximation
from approximation.plotting import plot_saved_layers_by_name
from consts import DEFAULT_SECH4_ARGS, DEFAULT_CUSTOM_FUNCTION_ARGS

if __name__ == "__main__":
    stats = []
    for compute_name, compute_function in [("quadratic", quadratic_compute_approximation), ("linear", linear_compute_approximation)]:
        for N, J in [(100, 300), (200, 600), (400, 1200)]:
            part_args = {"N": N, "J": J, "NAME": f"v2_{compute_name}_sech4_N{N}_J{J}"}
            args = DEFAULT_SECH4_ARGS | part_args
            res = compute_function(args)
            stats.append({k: f"{v:.3g}" for k, v in res.as_dict().items()} | {"NAME": args["NAME"]})
            plot_saved_layers_by_name(args["NAME"])
            
    for compute_name, compute_function in [("quadratic", quadratic_compute_approximation), ("linear", linear_compute_approximation)]:
        for N, J in [(1, 10), (2, 20), (4, 40), (8, 80), (16, 80), (32, 80), (8, 160), (8, 320)]:
            part_args = {"N": N, "J": J, "NAME": f"v2_{compute_name}_c_1+c_2*x**2+c_3*t_function_N{N}_J{J}"}
            args = DEFAULT_CUSTOM_FUNCTION_ARGS | part_args
            res = compute_function(args)
            stats.append({k: f"{v:.3g}" for k, v in res.as_dict().items()} | {"NAME": args["NAME"]})
            plot_saved_layers_by_name(args["NAME"])
    with pl.Config(tbl_rows=100, fmt_str_lengths=100):
      print(pl.DataFrame(stats))
