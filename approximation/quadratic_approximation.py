import logging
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
from .utils import build_cfg, compute_W, get_errors_1d, get_rlw_model_from_args, solve_pentadiagonal

EPS = 1e-9


def next_layer(rlw_model: RLWModel, U_n: NDArray[np.float64], U_guess: NDArray[np.float64], n: int, cfg: dict[str, Any]) -> NDArray[np.float64]:
    """Одна итерация: U^n, U^{n+1,k} -> U^{n+1,k+1} (нелинейная схема)."""
    H = cfg["H"]
    TAU = cfg["TAU"]
    X_L = cfg["X_L"]
    X_R = cfg["X_R"]
    K_1 = cfg["K_1"]
    K_2 = cfg["K_2"]
    K_4 = cfg["K_4"]
    NU = cfg["NU"]
    J = cfg["J"]

    # --- Продолжение сеточной функции за границу ---
    # U_{-1} = 2U_0 - U_1 + h^2 f_xx,  U_{J+1} = 2U_J - U_{J-1} + h^2 f_xx
    # следует из (U_j)_{x\bar{x}}|_{boundary} = f_xx
    def get_shifted(
        U: NDArray[np.float64],
        t_ind: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        U_left = 2 * U[0] - U[1] + H**2 * rlw_model.f_xx(t_ind * TAU, X_L)
        U_right = 2 * U[J] - U[J - 1] + H**2 * rlw_model.f_xx(t_ind * TAU, X_R)
        U_p1 = np.concatenate((U[1:], [U_right]))
        U_m1 = np.concatenate(([U_left], U[:-1]))
        return U_m1, U_p1

    # b1_j(U) = U_{j-1} + U_j + U_{j+1},  b2_j(U) = U_{j+1} - U_{j-1}
    def b1(
        U: NDArray[np.float64],
        t_ind: int,
    ) -> NDArray[np.float64]:
        U_m1, U_p1 = get_shifted(U, t_ind)
        return U_m1 + U + U_p1

    def b2(
        U: NDArray[np.float64],
        t_ind: int,
    ) -> NDArray[np.float64]:
        U_m1, U_p1 = get_shifted(U, t_ind)
        return U_p1 - U_m1

    # --- Нелинейное слагаемое Phi (eq:def-phi) ---
    # Phi_j(U^{n+1/2}) = (1/3)[ ((U^{n+1/2})^2)_{\hat{x}} + U^{n+1/2} (U^{n+1/2})_{\hat{x}} ]
    # Раскладывается через b1, b2 с alpha = nu/(24h)
    b1_mid = b1(U_n, n) + b1(U_guess, n + 1)
    b2_mid = b2(U_n, n) + b2(U_guess, n + 1)

    alpha = NU / (24 * H)
    q_mid = alpha * b1_mid * b2_mid

    # Линеаризация Phi по U^{n+1}: вклад в диагонали матрицы и правую часть
    nonlinear_B = alpha * (b2_mid - b1_mid)
    nonlinear_C = alpha * b2_mid
    nonlinear_D = alpha * (b2_mid + b1_mid)
    U_guess_m1, U_guess_p1 = get_shifted(U_guess, n + 1)
    nonlinear_rhs = nonlinear_B * U_guess_m1 + nonlinear_C * U_guess + nonlinear_D * U_guess_p1 - q_mid

    U_left = 2 * U_n[0] - U_n[1] + H**2 * rlw_model.f_xx(n * TAU, X_L)
    U_right = 2 * U_n[J] - U_n[J - 1] + H**2 * rlw_model.f_xx(n * TAU, X_R)
    U_p1 = np.concatenate((U_n[1:], [U_right]))
    U_m1 = np.concatenate(([U_left], U_n[:-1]))
    U_p2 = np.concatenate((U_n[2:], [U_right, INF]))
    U_m2 = np.concatenate(([INF, U_left], U_n[:-2]))

    U_xhat = (U_p1 - U_m1) / (2 * H)        # (U^n)_{\hat{x}}
    U_x_barx = (U_p1 - 2 * U_n + U_m1) / (H**2)  # (U^n)_{x\bar{x}}
    U_x_barx_2 = (U_p2 - 4 * U_p1 + 6 * U_n - 4 * U_m1 + U_m2) / (H**4)  # (U^n)_{xx\bar{x}\bar{x}}

    # --- Пятидиагональная СЛАУ: A V_{j-2} + B V_{j-1} + C V_j + D V_{j+1} + E V_{j+2} = F_j ---
    # Из схемы (eq:scheme-full) с коэффициентами k1, k2, k4, nu
    A = np.full_like(U_n, K_4 / (TAU * H**4))
    B = -K_2 / (TAU * H**2) - 4 * K_4 / (TAU * H**4) - K_1 / (4 * H) + nonlinear_B
    C = 1 / TAU + (K_2 * 2) / (TAU * H**2) + 6 * K_4 / (TAU * H**4) + nonlinear_C
    D = -K_2 / (TAU * H**2) - 4 * K_4 / (TAU * H**4) + K_1 / (4 * H) + nonlinear_D
    E = np.full_like(U_n, K_4 / (TAU * H**4))
    F = U_n / TAU - K_2 * U_x_barx / TAU + K_4 * U_x_barx_2 / TAU - (K_1 * 0.5) * U_xhat + nonlinear_rhs
    F += np.array([rlw_model.get_rlw((n + 0.5) * TAU, X_L + j * H) for j in range(J + 1)])

    # --- Граничные условия (mesh bound cond) ---
    # V_0 = f(t_{n+1}, x_L),  V_J = f(t_{n+1}, x_R)
    V = np.zeros_like(U_n)
    V[0] = rlw_model.f((n + 1) * TAU, X_L)
    V[J] = rlw_model.f((n + 1) * TAU, X_R)
    V[0] = V[J] = 0
    d_l = rlw_model.f_xx((n + 1) * TAU, X_L)
    d_r = rlw_model.f_xx((n + 1) * TAU, X_R)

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
    iterator = tqdm(layer_range, desc="Computing quadratic approximation") if cfg["SHOW_PROGRESS"] else layer_range
    for i in iterator:
        new_U = layer_state.U

        iter_count = 0
        while True:
            new_U_j = next_layer(rlw_model, layer_state.U, new_U, i, cfg)
            max_diff = np.max(np.abs(new_U_j - new_U))  # new_U - U^{n+1, k}, new_U_j - U^{n+1, k+1}
            if max_diff < EPS:
                break
            new_U = new_U_j
            iter_count += 1
            if iter_count > 100:
                logging.info("bad convergence at layer %d, max_diff=%.2e", i + 1, max_diff)
                break
        cur_errors = get_errors_1d(rlw_model, new_U, i + 1, cfg)
        energy_hist = layer_state.energy_history if layer_state.energy_history is not None else []
        energy_hist.append(compute_W(args, new_U, cfg["H"]))
        newton_hist = layer_state.newton_iters if layer_state.newton_iters is not None else []
        newton_hist.append(iter_count)
        layer_state = LayerState(
            layer=i + 1,
            U=new_U,
            errors=layer_state.errors.merged_max(cur_errors),
            energy_history=energy_hist,
            newton_iters=newton_hist,
        )
        save_checkpoint_if_needed(cfg, layer_state)
    return layer_state
