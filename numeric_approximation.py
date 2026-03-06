from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from tqdm import tqdm

from models import MainFormulaRLWModel, RLWModel, ZeroRLWModel, linear_f, sech4_wave_f

DEFAULT_ARGS: dict[str, Any] = {
  "INF": 1e18,
  "X_L": -40.0,
  "X_R": 80.0,
  "T": 40.0,
  # "TAU": 1.0,
  # "H": 1.0,
  "K_2": 1.0,
  "K_4": 1.0,
  "K_1": 1.0,
  "NU": 1.0,
  "MODEL": "zero",   # "zero" | "main"
  "F": "sech4",      # "sech4" | "linear"
  "SHOW_PROGRESS": True,
}

def _build_cfg(args: dict[str, Any] | None) -> dict[str, Any]:
  cfg = {**DEFAULT_ARGS, **(args or {})}
  cfg["H"] = (cfg["X_R"] - cfg["X_L"]) / cfg["J"]
  cfg["TAU"] = cfg["T"] / cfg["N"]
  return cfg


def get_init_U(rlw_model: RLWModel, cfg: dict[str, Any]) -> NDArray[np.float64]:
  U = np.zeros(cfg["J"] + 1, dtype=np.float64)
  for j in range(cfg["J"] + 1):
    U[j] = rlw_model.f(0, cfg["X_L"] + j * cfg["H"])
  return U


def next_layer(rlw_model: RLWModel, U: NDArray[np.float64], t_i: int, cfg: dict[str, Any]) -> NDArray[np.float64]:
  H = cfg["H"]
  TAU = cfg["TAU"]
  X_L = cfg["X_L"]
  X_R = cfg["X_R"]
  INF = cfg["INF"]
  K_1 = cfg["K_1"]
  K_2 = cfg["K_2"]
  K_4 = cfg["K_4"]
  NU = cfg["NU"]
  J = cfg["J"]

  U_left = 2 * U[0] - U[1] + H ** 2 * rlw_model.f_xx(t_i * TAU, X_L)
  U_right = 2 * U[J] - U[J - 1] + H ** 2 * rlw_model.f_xx(t_i * TAU, X_R)
  U_p1 = np.concatenate((U[1:], [U_right]))
  U_m1 = np.concatenate(([U_left], U[:-1]))
  U_p2 = np.concatenate((U[2:], [U_right, INF]))
  U_m2 = np.concatenate(([INF, U_left], U[:-2]))

  U_xhat = (U_p1 - U_m1) / (2 * H)
  U_x_barx = (U_p1 - 2 * U + U_m1) / (H ** 2)
  U_x_barx_2 = (U_p2 - 4 * U_p1 + 6 * U - 4 * U_m1 + U_m2) / (H ** 4)

  A = np.full_like(U, K_4 / (TAU * H ** 4))
  B = -K_2 / (TAU * H ** 2) - 4 * K_4 / (TAU * H ** 4) - K_1 / (4 * H) - NU * U / (4 * H)
  C = 1 / TAU + (K_2 * 2) / (TAU * H ** 2) + 6 * K_4 / (TAU * H ** 4) + (NU * 0.5) * U_xhat
  D = -K_2 / (TAU * H ** 2) - 4 * K_4 / (TAU * H ** 4) + K_1 / (4 * H) + NU * U / (4 * H)
  E = np.full_like(U, K_4 / (TAU * H ** 4))
  F = U / TAU - K_2 * U_x_barx / TAU + K_4 * U_x_barx_2 / TAU - (K_1 * 0.5) * U_xhat
  F += np.array([rlw_model.get_rlw((t_i + 0.5) * TAU, X_L + j * H) for j in range(J + 1)])

  V = np.zeros_like(U)
  V[0] = rlw_model.f((t_i + 1) * TAU, X_L)
  V[J] = rlw_model.f((t_i + 1) * TAU, X_R)
  d_l = rlw_model.f_xx((t_i + 1) * TAU, X_L)
  d_r = rlw_model.f_xx((t_i + 1) * TAU, X_R)

  C[1] = C[1] - A[1]
  F[1] = F[1] - (B[1] + 2 * A[1]) * V[0] - A[1] * (H ** 2) * d_l
  A[1] = 0
  B[1] = 0
  F[2] = F[2] - A[2] * V[0]
  A[2] = 0

  C[J - 1] = C[J - 1] - E[J - 1]
  F[J - 1] = F[J - 1] - (D[J - 1] + 2 * E[J - 1]) * V[J] - E[J - 1] * (H ** 2) * d_r
  D[J - 1] = 0
  E[J - 1] = 0
  F[J - 2] = F[J - 2] - E[J - 2] * V[J]
  E[J - 2] = 0

  M = diags([A[3:-1], B[2:-1], C[1:-1], D[1:-2], E[1:-3]], offsets=[-2, -1, 0, 1, 2], format="csc")
  V[1:-1] = spsolve(M, F[1:-1])
  return V


def get_errors_1d(rlw_model: RLWModel, U: NDArray[np.float64], t_i: int, cfg: dict[str, Any]) -> dict[str, float]:
  e = np.abs(U - np.array([rlw_model.f(t_i * cfg["TAU"], cfg["X_L"] + j * cfg["H"]) for j in range(cfg["J"] + 1)]))
  return {"L_2": np.sqrt(cfg["H"]) * float(np.linalg.norm(e)), "L_inf": float(np.max(e))}


def compute_approximation_errors(args: dict[str, Any] | None = None) -> dict[str, float]:
  cfg = _build_cfg(args)
  f = linear_f if cfg["F"] == "linear" else sech4_wave_f
  rlw_model = (
    MainFormulaRLWModel(f, k_1=cfg["K_1"], k_2=cfg["K_2"], k_4=cfg["K_4"], mu=cfg["NU"])
    if cfg["MODEL"] == "main"
    else ZeroRLWModel(f)
  )

  res_U = np.zeros((cfg["N"] + 1, cfg["J"] + 1), dtype=np.float64)
  res_U[0] = get_init_U(rlw_model, cfg)
  errors = {"L_2": 0.0, "L_inf": 0.0}
  iterator = tqdm(range(cfg["N"]), desc="Computing approximation errors") if cfg["SHOW_PROGRESS"] else range(cfg["N"])
  for i in iterator:
    res_U[i + 1] = next_layer(rlw_model, res_U[i], i, cfg)
    cur = get_errors_1d(rlw_model, res_U[i + 1], i + 1, cfg)
    errors = {k: max(errors[k], cur[k]) for k in errors}
  return errors


# TODO: make warm_restart, save infos and draw them when wanted.
