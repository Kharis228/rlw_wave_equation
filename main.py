import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl

from approximation.linear_approximation import compute_approximation as linear_compute_approximation
from approximation.plotting import animate_run, plot_error_by_name, plot_saved_layers_by_name
from approximation.quadratic_approximation import compute_approximation as quadratic_compute_approximation
from approximation.storage import LayerState
from consts import DEFAULT_CUSTOM_FUNCTION_ARGS, DEFAULT_SECH4_ARGS

GRAPHICS_DIR = Path(__file__).resolve().parent.parent / "docs" / "final_work" / "graphics"

NUM_ENERGY_POINTS = 5


def _energy_sample(layer_state: LayerState, T: float) -> dict[str, list]:
    hist = layer_state.energy_history or []
    if len(hist) < 2:
        return {"t": [], "W": []}
    indices = np.linspace(0, len(hist) - 1, NUM_ENERGY_POINTS, dtype=int)
    dt = T / (len(hist) - 1)
    return {
        "t": [f"{i * dt:.4g}" for i in indices],
        "W": [f"{hist[i]:.10g}" for i in indices],
    }


NEWTON_QUANTILES = [0.5, 0.9, 1.0]


def _newton_quantiles(layer_state: LayerState) -> dict[str, str]:
    iters = layer_state.newton_iters
    if not iters:
        return {f"q{q}": "—" for q in NEWTON_QUANTILES}
    arr = np.array(iters)
    return {f"q{q}": str(int(np.quantile(arr, q))) for q in NEWTON_QUANTILES}


def run_tables() -> None:
    stats = []
    energy_rows: list[dict] = []
    newton_rows: list[dict] = []
    add_args = [
        {"NAME": "default"},
        {"NAME": "small_k2", "K_2": 0.1},
        {"NAME": "big_k2", "K_2": 10.0},
        {"NAME": "small_k4", "K_4": 0.1},
        {"NAME": "big_k4", "K_4": 10.0},
        {"NAME": "small_nu", "NU": 0.1},
        {"NAME": "big_nu", "NU": 10.0},
    ]
    GRAPHICS_DIR.mkdir(parents=True, exist_ok=True)
    for additional_args in add_args:
        for compute_name, compute_function in [("quadratic", quadratic_compute_approximation)]:
            args = DEFAULT_SECH4_ARGS | additional_args
            layer_state = compute_function(args)
            stats.append({k: f"{v:.6g}" for k, v in layer_state.errors.as_dict().items()} | {"NAME": args["NAME"]})
            sample = _energy_sample(layer_state, args["T"])
            energy_rows.append({"NAME": args["NAME"]} | {f"W(t={t})": w for t, w in zip(sample["t"], sample["W"], strict=True)})
            if layer_state.newton_iters is not None:
                newton_rows.append({"NAME": args["NAME"]} | _newton_quantiles(layer_state))
            plot_error_by_name(args["NAME"])
            layers_path = plot_saved_layers_by_name(args["NAME"])
            dst = GRAPHICS_DIR / f"layers_{args['NAME']}.png"
            shutil.copy2(layers_path, dst)
            print(f"  -> copied to {dst}")

    with pl.Config(tbl_rows=100, fmt_str_lengths=100):
        print(pl.DataFrame(stats))
        print()
        print(pl.DataFrame(energy_rows))
        if newton_rows:
            print()
            print(pl.DataFrame(newton_rows))

def run_animation(scheme: str = "linear", fps: int = 30) -> None:
    compute_function = linear_compute_approximation if scheme == "linear" else quadratic_compute_approximation
    args = DEFAULT_CUSTOM_FUNCTION_ARGS | {"NAME": f"animation_{scheme}_sech4", "SAVE_EVERY": 1}
    print(f"Running {scheme} scheme (N={args['N']}, J={args['J']}, SAVE_EVERY={args['SAVE_EVERY']})...")
    compute_function(args)
    print("Generating animation...")
    path = animate_run(args["NAME"], fps=fps)
    print(f"Animation saved to {path}")


if __name__ == "__main__":
    scheme = sys.argv[1] if len(sys.argv) > 1 else "linear"
    # run_animation(scheme=scheme)
    run_tables()
