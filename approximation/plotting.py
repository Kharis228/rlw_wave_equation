from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from .storage import (
    LayerState,
    get_checkpoints_dir,
    get_run_dir,
    load_layer_state,
    load_meta_data,
)
from .utils import get_rlw_model_from_args


_PARAM_DEFAULTS = {"K_1": 1.0, "K_2": 1.0, "K_4": 1.0, "NU": 1.0}
_PARAM_LABELS = {"K_1": "k₁", "K_2": "k₂", "K_4": "k₄", "NU": "ν"}


def _build_title(meta_data: dict[str, Any], prefix: str = "") -> str:
    tau = meta_data["TAU"]
    h = meta_data["H"]
    parts = []
    if prefix:
        parts.append(prefix)
    parts.append(f"τ={tau:.4g}, h={h:.4g}")
    changed = []
    for key, default in _PARAM_DEFAULTS.items():
        val = meta_data.get(key)
        if val is not None and val != default:
            changed.append(f"{_PARAM_LABELS[key]}={val:g}")
    if changed:
        parts.append(", ".join(changed))
    return "  ".join(parts)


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


def _build_exact(meta_data: dict[str, Any], layer_state: LayerState) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x = _build_x(meta_data, layer_state.U.shape[0])
    t = layer_state.layer * meta_data["TAU"]
    rlw_model = get_rlw_model_from_args(meta_data)
    exact = np.array([rlw_model.f(t, x_j) for x_j in x], dtype=np.float64)
    return x, exact


def plot_saved_layers_by_name(name: str, save_path: str | Path | None = None, show: bool = False) -> Path:
    meta_data = load_meta_data(name)
    checkpoint_paths = _get_checkpoint_paths(name)
    if save_path is None:
        save_path = get_run_dir(name) / "saved_layers.png"
    else:
        save_path = Path(save_path)

    tau = meta_data["TAU"]
    layers: list[tuple[float, NDArray[np.float64], NDArray[np.float64]]] = []
    for cp in checkpoint_paths:
        ls = load_layer_state(cp)
        x = _build_x(meta_data, ls.U.shape[0])
        t = ls.layer * tau
        layers.append((t, x, ls.U))

    amp_threshold = 0.1 * max(np.max(np.abs(u)) for _, _, u in layers)
    big = [(t, x, u) for t, x, u in layers if np.max(np.abs(u)) >= amp_threshold]
    small = [(t, x, u) for t, x, u in layers if np.max(np.abs(u)) < amp_threshold]

    if not small:
        fig, ax = plt.subplots(figsize=(12, 7))
        cmap = plt.get_cmap("viridis")
        denom = max(len(layers) - 1, 1)
        for i, (t, x, u) in enumerate(layers):
            ax.plot(x, u, color=cmap(i / denom), linewidth=1.8, label=f"t={t:.1f}")
        ax.set_title(_build_title(meta_data))
        ax.set_xlabel("x")
        ax.set_ylabel("u")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)
    else:
        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(12, 9), height_ratios=[3, 2])
        cmap = plt.get_cmap("tab10")

        for i, (t, x, u) in enumerate(big):
            ax_top.plot(x, u, color=cmap(i), linewidth=1.8, label=f"t={t:.1f}")
        ax_top.set_ylabel("u")
        ax_top.set_title(_build_title(meta_data, "Подход солитона к границе"))
        ax_top.grid(True, alpha=0.25)
        ax_top.legend(fontsize=9)

        offset = len(big)
        for i, (t, x, u) in enumerate(small):
            ax_bot.plot(x, u, color=cmap(offset + i), linewidth=1.8, label=f"t={t:.1f}")
        ax_bot.set_xlabel("x")
        ax_bot.set_ylabel("u")
        ax_bot.set_title("После взаимодействия с границей (увеличено)")
        ax_bot.grid(True, alpha=0.25)
        ax_bot.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(fig)
    return save_path


def plot_error_by_name(name: str, save_path: str | Path | None = None, show: bool = False) -> Path:
    meta_data = load_meta_data(name)
    checkpoint_paths = _get_checkpoint_paths(name)
    if save_path is None:
        save_path = get_run_dir(name) / "error_layers.png"
    else:
        save_path = Path(save_path)

    fig, ax = plt.subplots(figsize=(12, 7))
    color_map = plt.get_cmap("viridis")
    denominator = max(len(checkpoint_paths) - 1, 1)

    for index, checkpoint_path in enumerate(checkpoint_paths):
        layer_state = load_layer_state(checkpoint_path)
        x, exact = _build_exact(meta_data, layer_state)
        error = layer_state.U - exact
        color = color_map(index / denominator)
        t = layer_state.layer * meta_data["TAU"]

        ax.plot(
            x,
            error,
            color=color,
            linewidth=1.8,
            label=f"U−f t={t:.2f}",
        )

    ax.set_title(_build_title(meta_data, "U − f"))
    ax.set_xlabel("x")
    ax.set_ylabel("U − f")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(fig)
    return save_path


def animate_run(
    name: str,
    save_path: str | Path | None = None,
    fps: int = 30,
    show: bool = False,
) -> Path:
    """Create an MP4/GIF animation of U(x, t) evolving over time from saved checkpoints."""
    meta_data = load_meta_data(name)
    checkpoint_paths = _get_checkpoint_paths(name)

    has_ffmpeg = shutil.which("ffmpeg") is not None
    extension = ".mp4" if has_ffmpeg else ".gif"

    if save_path is None:
        save_path = get_run_dir(name) / f"animation{extension}"
    else:
        save_path = Path(save_path)

    frames: list[tuple[int, NDArray[np.float64], NDArray[np.float64], float, float]] = []
    for cp_path in checkpoint_paths:
        ls = load_layer_state(cp_path)
        x, exact = _build_exact(meta_data, ls)
        frames.append((ls.layer, ls.U, exact, ls.errors.l_2, ls.errors.l_inf))

    x_grid = _build_x(meta_data, frames[0][1].shape[0])
    all_u = np.array([f[1] for f in frames])
    all_exact = np.array([f[2] for f in frames])
    y_min = min(float(all_u.min()), float(all_exact.min()))
    y_max = max(float(all_u.max()), float(all_exact.max()))
    y_margin = (y_max - y_min) * 0.1 or 0.1
    y_min -= y_margin
    y_max += y_margin

    fig, ax = plt.subplots(figsize=(12, 7))
    (line_u,) = ax.plot([], [], linewidth=1.8, color="#2196F3", label="U (numerical)")
    (line_exact,) = ax.plot([], [], linewidth=1.2, linestyle="--", color="#F44336", alpha=0.9, label="f (exact)")
    ax.set_xlim(float(x_grid[0]), float(x_grid[-1]))
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=10)

    tau = meta_data["TAU"]
    title = ax.set_title("")
    info_text = ax.text(
        0.02,
        0.95,
        "",
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "wheat", "alpha": 0.7},
    )

    def update(frame_idx: int) -> tuple:
        layer, u, exact, l2, linf = frames[frame_idx]
        t = layer * tau
        line_u.set_data(x_grid, u)
        line_exact.set_data(x_grid, exact)
        title.set_text(f"{_build_title(meta_data)}  |  t = {t:.4f}")
        info_text.set_text(f"L2  = {l2:.3e}\nLinf = {linf:.3e}")
        return line_u, line_exact, title, info_text

    anim = FuncAnimation(fig, update, frames=len(frames), blit=True, interval=1000 // fps)

    if has_ffmpeg:
        writer = FFMpegWriter(fps=fps, metadata={"title": name}, bitrate=1800)
    else:
        writer = PillowWriter(fps=fps)

    anim.save(str(save_path), writer=writer, dpi=150)

    if show:
        plt.show()
    plt.close(fig)
    return save_path
