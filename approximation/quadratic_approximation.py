from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from tqdm import tqdm

from consts import INF
from models import RLWModel

from .storage import (
    LayerState,
    load_latest_checkpoint_or_initial,
    prepare_storage,
    save_checkpoint_if_needed,
)
from .utils import Errors, build_cfg, get_errors_1d, get_rlw_model_from_args

EPS = 1e-9


def next_layer(rlw_model: RLWModel, U_n: NDArray[np.float64], U_guess: NDArray[np.float64], n: int, cfg: dict[str, Any]) -> NDArray[np.float64]:
    H = cfg["H"]
    TAU = cfg["TAU"]
    X_L = cfg["X_L"]
    X_R = cfg["X_R"]
    K_1 = cfg["K_1"]
    K_2 = cfg["K_2"]
    K_4 = cfg["K_4"]
    NU = cfg["NU"]
    J = cfg["J"]
    
    def get_shifted(
        U: NDArray[np.float64],
        t_ind: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        U_left = 2 * U[0] - U[1] + H**2 * rlw_model.f_xx(t_ind * TAU, X_L)
        U_right = 2 * U[J] - U[J - 1] + H**2 * rlw_model.f_xx(t_ind * TAU, X_R)
        U_p1 = np.concatenate((U[1:], [U_right]))
        U_m1 = np.concatenate(([U_left], U[:-1]))
        return U_m1, U_p1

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

    b1_mid = b1(U_n, n) + b1(U_guess, n + 1)
    b2_mid = b2(U_n, n) + b2(U_guess, n + 1)

    # Conservative midpoint approximation of
    # nu / 3 * (((U^{n+1/2})^2)_{xhat} + U^{n+1/2} (U^{n+1/2})_{xhat}).
    # With U^{n+1/2} = (U^n + U^{n+1}) / 2 this becomes
    # nu * b1_mid * b2_mid / (24 H).
    alpha = NU / (24 * H)
    q_mid = alpha * b1_mid * b2_mid

    # Newton linearization for q_mid at the current iterate U^{n+1, k}.
    nonlinear_B = alpha * (b2_mid - b1_mid)
    nonlinear_C = alpha * b2_mid
    nonlinear_D = alpha * (b2_mid + b1_mid)
    U_guess_m1, U_guess_p1 = get_shifted(U_guess, n + 1)
    nonlinear_rhs = (
        nonlinear_B * U_guess_m1
        + nonlinear_C * U_guess
        + nonlinear_D * U_guess_p1
        - q_mid
    )
    
    U_left = 2 * U_n[0] - U_n[1] + H**2 * rlw_model.f_xx(n * TAU, X_L)
    U_right = 2 * U_n[J] - U_n[J - 1] + H**2 * rlw_model.f_xx(n * TAU, X_R)
    U_p1 = np.concatenate((U_n[1:], [U_right]))
    U_m1 = np.concatenate(([U_left], U_n[:-1]))
    U_p2 = np.concatenate((U_n[2:], [U_right, INF]))
    U_m2 = np.concatenate(([INF, U_left], U_n[:-2]))

    U_xhat = (U_p1 - U_m1) / (2 * H)
    U_x_barx = (U_p1 - 2 * U_n + U_m1) / (H**2)
    U_x_barx_2 = (U_p2 - 4 * U_p1 + 6 * U_n - 4 * U_m1 + U_m2) / (H**4)

    A = np.full_like(U_n, K_4 / (TAU * H**4))
    B = -K_2 / (TAU * H**2) - 4 * K_4 / (TAU * H**4) - K_1 / (4 * H) + nonlinear_B
    C = 1 / TAU + (K_2 * 2) / (TAU * H**2) + 6 * K_4 / (TAU * H**4) + nonlinear_C
    D = -K_2 / (TAU * H**2) - 4 * K_4 / (TAU * H**4) + K_1 / (4 * H) + nonlinear_D
    E = np.full_like(U_n, K_4 / (TAU * H**4))
    F = U_n / TAU - K_2 * U_x_barx / TAU + K_4 * U_x_barx_2 / TAU - (K_1 * 0.5) * U_xhat + nonlinear_rhs
    F += np.array([rlw_model.get_rlw((n + 0.5) * TAU, X_L + j * H) for j in range(J + 1)])

    V = np.zeros_like(U_n)
    V[0] = rlw_model.f((n + 1) * TAU, X_L)
    V[J] = rlw_model.f((n + 1) * TAU, X_R)
    d_l = rlw_model.f_xx((n + 1) * TAU, X_L)
    d_r = rlw_model.f_xx((n + 1) * TAU, X_R)

    C[1] = C[1] - A[1]
    F[1] = F[1] - (B[1] + 2 * A[1]) * V[0] - A[1] * (H**2) * d_l
    A[1] = 0
    B[1] = 0
    F[2] = F[2] - A[2] * V[0]
    A[2] = 0

    C[J - 1] = C[J - 1] - E[J - 1]
    F[J - 1] = F[J - 1] - (D[J - 1] + 2 * E[J - 1]) * V[J] - E[J - 1] * (H**2) * d_r
    D[J - 1] = 0
    E[J - 1] = 0
    F[J - 2] = F[J - 2] - E[J - 2] * V[J]
    E[J - 2] = 0

    M = diags(
        [A[3:-1], B[2:-1], C[1:-1], D[1:-2], E[1:-3]],
        offsets=[-2, -1, 0, 1, 2],
        format="csc",
    )
    V[1:-1] = spsolve(M, F[1:-1])
    return V


def compute_approximation(args: dict[str, Any] | None = None) -> Errors:
    cfg = build_cfg(args)
    warm_restart = bool(cfg.get("WARM_RESTART", False))
    prepare_storage(cfg, warm_restart=warm_restart)
    rlw_model = get_rlw_model_from_args(cfg)
    layer_state = load_latest_checkpoint_or_initial(rlw_model, cfg)

    layer_range = range(layer_state.layer, cfg["N"])
    iterator = tqdm(layer_range, desc="Computing quadratic approximation") if cfg["SHOW_PROGRESS"] else layer_range
    for i in iterator:
        new_U = layer_state.U

        while True:
            new_U_j = next_layer(rlw_model, layer_state.U, new_U, i, cfg)
            max_diff = np.max(np.abs(new_U_j - new_U))
            # print(max_diff)
            if max_diff < EPS:
                break
            new_U = new_U_j

        cur_errors = get_errors_1d(rlw_model, new_U, i + 1, cfg)
        layer_state = LayerState(
            layer=i + 1,
            U=new_U,
            errors=layer_state.errors.merged_max(cur_errors),
        )
        save_checkpoint_if_needed(cfg, layer_state)
    return layer_state.errors
