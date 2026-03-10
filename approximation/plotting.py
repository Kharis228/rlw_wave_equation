from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .storage import (
    LayerState,
    get_checkpoints_dir,
    get_run_dir,
    load_layer_state,
    load_meta_data,
)
from .utils import get_rlw_model_from_args


def _get_checkpoint_paths(name: str) -> list[Path]:
    checkpoint_paths = sorted(get_checkpoints_dir(name).glob("layer_*.npz"))
    if not checkpoint_paths:
        raise FileNotFoundError(f"No checkpoints found for run '{name}'")
    return checkpoint_paths


def _build_x(meta_data: dict[str, Any], size: int) -> NDArray[np.float64]:
    return np.array(
        [meta_data["X_L"] + j * meta_data["H"] for j in range(size)],
        dtype=np.float64,
    )


def _build_exact(
    meta_data: dict[str, Any], layer_state: LayerState
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x = _build_x(meta_data, layer_state.U.shape[0])
    t = layer_state.layer * meta_data["TAU"]
    rlw_model = get_rlw_model_from_args(meta_data)
    exact = np.array([rlw_model.f(t, x_j) for x_j in x], dtype=np.float64)
    return x, exact


def plot_saved_layers_by_name(
    name: str, save_path: str | Path | None = None, show: bool = False
) -> Path:
    meta_data = load_meta_data(name)
    checkpoint_paths = _get_checkpoint_paths(name)
    if save_path is None:
        save_path = get_run_dir(name) / "saved_layers.png"
    else:
        save_path = Path(save_path)

    fig, ax = plt.subplots(figsize=(12, 7))
    color_map = plt.get_cmap("viridis")
    denominator = max(len(checkpoint_paths) - 1, 1)

    for index, checkpoint_path in enumerate(checkpoint_paths):
        layer_state = load_layer_state(checkpoint_path)
        x, exact = _build_exact(meta_data, layer_state)
        color = color_map(index / denominator)

        ax.plot(
            x,
            layer_state.U,
            color=color,
            linewidth=1.8,
            label=f"U layer={layer_state.layer}",
        )
        ax.plot(
            x,
            exact,
            color=color,
            linestyle="--",
            linewidth=1.2,
            alpha=0.9,
            label=f"f layer={layer_state.layer}",
        )

    ax.set_title(f"Saved layers for {name}")
    ax.set_xlabel("x")
    ax.set_ylabel("value")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(fig)
    return save_path
