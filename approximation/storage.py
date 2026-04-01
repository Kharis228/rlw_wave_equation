from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from models import RLWModel

from .utils import Errors, compute_W, get_init_U

IMPORTANT_ARG_KEYS = (
    "X_L",
    "X_R",
    "H",
    "TAU",
    "K_1",
    "K_2",
    "K_4",
    "NU",
    "MODEL",
    "F",
)


@dataclass
class LayerState:
    layer: int
    U: NDArray[np.float64]
    errors: Errors
    energy_history: list[float] | None = None
    newton_iters: list[int] | None = None


def get_data_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data"


def get_run_dir(name: str) -> Path:
    return get_data_dir() / name


def get_checkpoints_dir(name: str) -> Path:
    return get_run_dir(name) / "checkpoints"


def _normalize_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _normalize_json_value(val) for key, val in value.items()}
    if isinstance(value, list | tuple):
        return [_normalize_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_meta_data(args: dict[str, Any]) -> dict[str, Any]:
    return {key: _normalize_json_value(args[key]) for key in IMPORTANT_ARG_KEYS}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_meta_data(name: str) -> dict[str, Any]:
    meta_path = get_run_dir(name) / "meta_data.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta_data.json not found for run '{name}'")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def prepare_storage(args: dict[str, Any], warm_restart: bool) -> Path:
    name = args["NAME"]
    run_dir = get_run_dir(name)
    checkpoints_dir = get_checkpoints_dir(name)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "meta_data.json"

    if warm_restart:
        if meta_path.exists():
            validate_warm_restart_args(args)
        else:
            _write_json(meta_path, build_meta_data(args))
        return run_dir

    _write_json(meta_path, build_meta_data(args))
    return run_dir


def validate_warm_restart_args(args: dict[str, Any]) -> None:
    meta_data = load_meta_data(args["NAME"])
    current_meta_data = build_meta_data(args)

    mismatches = []
    for key in IMPORTANT_ARG_KEYS:
        if meta_data.get(key) != current_meta_data.get(key):
            mismatches.append(f"{key}: saved={meta_data.get(key)!r}, current={current_meta_data.get(key)!r}")

    if mismatches:
        mismatch_text = "; ".join(mismatches)
        raise ValueError(f"Warm restart args mismatch for run '{args['NAME']}': {mismatch_text}")


def should_save_layer(layer: int, args: dict[str, Any]) -> bool:
    save_layers = {int(saved_layer) for saved_layer in args.get("SAVE_LAYERS", ())}
    save_every = args.get("SAVE_EVERY")
    if layer == args["N"]:
        return True
    if layer in save_layers:
        return True
    if save_every is not None and layer > 0 and layer % int(save_every) == 0:
        return True
    return False


def save_checkpoint(name: str, layer_state: LayerState) -> None:
    checkpoint_path = get_checkpoints_dir(name) / f"layer_{layer_state.layer:06d}.npz"
    save_kwargs: dict[str, Any] = dict(
        layer=layer_state.layer,
        U=layer_state.U,
        l_2=layer_state.errors.l_2,
        l_inf=layer_state.errors.l_inf,
    )
    if layer_state.energy_history is not None:
        save_kwargs["energy_history"] = np.array(layer_state.energy_history, dtype=np.float64)
    if layer_state.newton_iters is not None:
        save_kwargs["newton_iters"] = np.array(layer_state.newton_iters, dtype=np.int32)
    np.savez(checkpoint_path, **save_kwargs)


def save_checkpoint_if_needed(args: dict[str, Any], layer_state: LayerState) -> None:
    if should_save_layer(layer_state.layer, args):
        save_checkpoint(args["NAME"], layer_state)


def load_layer_state(checkpoint_path: Path) -> LayerState:
    with np.load(checkpoint_path) as data:
        energy_history = data["energy_history"].tolist() if "energy_history" in data else None
        newton_iters = data["newton_iters"].tolist() if "newton_iters" in data else None
        return LayerState(
            layer=int(data["layer"]),
            U=np.array(data["U"], dtype=np.float64),
            errors=Errors(
                l_2=float(data["l_2"]),
                l_inf=float(data["l_inf"]),
            ),
            energy_history=energy_history,
            newton_iters=newton_iters,
        )


def load_latest_checkpoint(name: str) -> LayerState | None:
    checkpoints = sorted(get_checkpoints_dir(name).glob("layer_*.npz"))
    if not checkpoints:
        return None

    checkpoint_path = checkpoints[-1]
    return load_layer_state(checkpoint_path)


def get_initial_layer_state(args, rlw_model: RLWModel, cfg: dict[str, Any]) -> LayerState:
    U = get_init_U(rlw_model, cfg)
    return LayerState(
        layer=0,
        U=U,
        errors=Errors(),
        energy_history=[compute_W(args, U, cfg["H"])],
    )


def load_latest_checkpoint_or_initial(args, rlw_model: RLWModel, cfg: dict[str, Any]) -> LayerState:
    layer_state = load_latest_checkpoint(cfg["NAME"])
    if cfg["WARM_RESTART"] and layer_state is not None:
        return layer_state
    return get_initial_layer_state(args, rlw_model, cfg)
