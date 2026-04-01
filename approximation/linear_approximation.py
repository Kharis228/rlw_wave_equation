from typing import Any

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from consts import INF
from models import RLWModel

from .storage import (
    LayerState,
    load_latest_checkpoint_or_initial,
    prepare_storage,
    save_checkpoint_if_needed,
)
from .utils import (
    Errors,
    build_cfg,
    compute_W,
    get_errors_1d,
    get_rlw_model_from_args,
    solve_pentadiagonal,
)


def next_layer(rlw_model: RLWModel, U: NDArray[np.float64], t_ind: int, cfg: dict[str, Any]) -> NDArray[np.float64]:
    """Один шаг по времени: U^n -> U^{n+1} (линеаризованная схема)."""
    H = cfg["H"]
    TAU = cfg["TAU"]
    X_L = cfg["X_L"]
    X_R = cfg["X_R"]
    K_1 = cfg["K_1"]
    K_2 = cfg["K_2"]
    K_4 = cfg["K_4"]
    NU = cfg["NU"]
    J = cfg["J"]

    # --- Продолжение за границу: U_{-1}, U_{J+1} ---
    U_left = 2 * U[0] - U[1] + H**2 * rlw_model.f_xx(t_ind * TAU, X_L)
    U_right = 2 * U[J] - U[J - 1] + H**2 * rlw_model.f_xx(t_ind * TAU, X_R)
    U_p1 = np.concatenate((U[1:], [U_right]))     # U_{j+1}
    U_m1 = np.concatenate(([U_left], U[:-1]))      # U_{j-1}
    U_p2 = np.concatenate((U[2:], [U_right, INF])) # U_{j+2}
    U_m2 = np.concatenate(([INF, U_left], U[:-2])) # U_{j-2}

    # --- Разностные производные U^n ---
    U_xhat = (U_p1 - U_m1) / (2 * H)        # (U^n)_{\hat{x}}
    U_x_barx = (U_p1 - 2 * U + U_m1) / (H**2)  # (U^n)_{x\bar{x}}
    U_x_barx_2 = (U_p2 - 4 * U_p1 + 6 * U - 4 * U_m1 + U_m2) / (H**4)  # (U^n)_{xx\bar{x}\bar{x}}

    # --- Пятидиагональная СЛАУ: A V_{j-2} + B V_{j-1} + C V_j + D V_{j+1} + E V_{j+2} = F_j ---
    # Линеаризация нелинейного слагаемого: u u_x ≈ U^n (U^{n+1})_{\hat{x}}
    # Вклад в B, D: -/+ nu U^n_j / (4h);  в C: (nu/2)(U^n)_{\hat{x}}
    A = np.full_like(U, K_4 / (TAU * H**4))
    B = -K_2 / (TAU * H**2) - 4 * K_4 / (TAU * H**4) - K_1 / (4 * H) - NU * U / (4 * H)
    C = 1 / TAU + (K_2 * 2) / (TAU * H**2) + 6 * K_4 / (TAU * H**4) + (NU * 0.5) * U_xhat
    D = -K_2 / (TAU * H**2) - 4 * K_4 / (TAU * H**4) + K_1 / (4 * H) + NU * U / (4 * H)
    E = np.full_like(U, K_4 / (TAU * H**4))
    F = U / TAU - K_2 * U_x_barx / TAU + K_4 * U_x_barx_2 / TAU - (K_1 * 0.5) * U_xhat
    F += np.array([rlw_model.get_rlw((t_ind + 0.5) * TAU, X_L + j * H) for j in range(J + 1)])

    # --- Граничные условия (mesh bound cond) ---
    V = np.zeros_like(U)
    V[0] = rlw_model.f((t_ind + 1) * TAU, X_L)
    V[J] = rlw_model.f((t_ind + 1) * TAU, X_R)
    V[0] = V[J] = 0
    d_l = rlw_model.f_xx((t_ind + 1) * TAU, X_L)
    d_r = rlw_model.f_xx((t_ind + 1) * TAU, X_R)

    # Исключение граничных узлов j=0 из строк j=1,2
    C[1] = C[1] - A[1]
    F[1] = F[1] - (B[1] + 2 * A[1]) * V[0] - A[1] * (H**2) * d_l
    A[1] = 0
    B[1] = 0
    F[2] = F[2] - A[2] * V[0]
    A[2] = 0

    # Исключение граничных узлов j=J из строк j=J-1,J-2
    C[J - 1] = C[J - 1] - E[J - 1]
    F[J - 1] = F[J - 1] - (D[J - 1] + 2 * E[J - 1]) * V[J] - E[J - 1] * (H**2) * d_r
    D[J - 1] = 0
    E[J - 1] = 0
    F[J - 2] = F[J - 2] - E[J - 2] * V[J]
    E[J - 2] = 0

    # Решение пятидиагональной СЛАУ (scipy.linalg.solve_banded)
    V[1:-1] = solve_pentadiagonal(
        lower2=A[3:-1],
        lower1=B[2:-1],
        main=C[1:-1],
        upper1=D[1:-2],
        upper2=E[1:-3],
        rhs=F[1:-1],
    )
    return V


def compute_approximation(args: dict[str, Any] | None = None) -> LayerState:
    cfg = build_cfg(args)
    warm_restart = bool(cfg.get("WARM_RESTART", False))
    prepare_storage(cfg, warm_restart=warm_restart)
    rlw_model = get_rlw_model_from_args(cfg)
    layer_state = load_latest_checkpoint_or_initial(args, rlw_model, cfg)
    save_checkpoint_if_needed(cfg, layer_state)

    layer_range = range(layer_state.layer, cfg["N"])
    iterator = tqdm(layer_range, desc="Computing linear approximation") if cfg["SHOW_PROGRESS"] else layer_range
    for i in iterator:
        new_U = next_layer(rlw_model, layer_state.U, i, cfg)
        cur_errors = get_errors_1d(rlw_model, new_U, i + 1, cfg)
        energy_hist = layer_state.energy_history if layer_state.energy_history is not None else []
        energy_hist.append(compute_W(args, new_U, cfg["H"]))
        layer_state = LayerState(
            layer=i + 1,
            U=new_U,
            errors=layer_state.errors.merged_max(cur_errors),
            energy_history=energy_hist,
        )
        save_checkpoint_if_needed(cfg, layer_state)
    return layer_state
