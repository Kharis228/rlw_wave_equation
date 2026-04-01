from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded

from models import MainFormulaRLWModel, RLWModel, ZeroRLWModel, custom_f, sech4_wave_f


@dataclass
class Errors:
    l_2: float = 0.0
    l_inf: float = 0.0

    def update_max(self, other: "Errors") -> None:
        self.l_2 = max(self.l_2, other.l_2)
        self.l_inf = max(self.l_inf, other.l_inf)

    def as_dict(self) -> dict[str, float]:
        return {
            "L_2": self.l_2,
            "L_inf": self.l_inf,
        }

    def merged_max(self, other: "Errors") -> "Errors":
        return Errors(
            l_2=max(self.l_2, other.l_2),
            l_inf=max(self.l_inf, other.l_inf),
        )


def get_f_from_args(args: dict[str, Any]) -> Any:
    f = custom_f if args["F"] == "custom" else sech4_wave_f
    return f


def get_rlw_model_from_args(args: dict[str, Any]) -> RLWModel:
    f = get_f_from_args(args)
    rlw_model = (
        MainFormulaRLWModel(f, k_1=args["K_1"], k_2=args["K_2"], k_4=args["K_4"], mu=args["NU"]) if args["MODEL"] == "main" else ZeroRLWModel(f)
    )
    return rlw_model


def build_cfg(args: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(args or {})
    cfg["H"] = (cfg["X_R"] - cfg["X_L"]) / cfg["J"]
    cfg["TAU"] = cfg["T"] / cfg["N"]
    return cfg


def get_init_U(rlw_model: RLWModel, cfg: dict[str, Any]) -> NDArray[np.float64]:
    U = np.zeros(cfg["J"] + 1, dtype=np.float64)
    for j in range(cfg["J"] + 1):
        U[j] = rlw_model.f(0, cfg["X_L"] + j * cfg["H"])
    return U


def compute_W(args: dict[str, Any], U: NDArray[np.float64], h: float) -> float:
    """Discrete energy W^n = ||U||^2 + ||U_x||^2 + ||U_{x bar_x}||^2."""
    inner = U[1:-1]
    norm_U_sq = h * np.sum(inner**2)
    U_x = (U[1:] - U[:-1]) / h
    norm_Ux_sq = args["K_2"] * h * np.sum(U_x**2)
    U_xbx = (U[2:] - 2 * U[1:-1] + U[:-2]) / h**2
    norm_Uxbx_sq = args["K_4"] * h * np.sum(U_xbx**2)
    return float(norm_U_sq + norm_Ux_sq + norm_Uxbx_sq)


def get_errors_1d(rlw_model: RLWModel, U: NDArray[np.float64], t_i: int, cfg: dict[str, Any]) -> Errors:
    e = np.abs(U - np.array([rlw_model.f(t_i * cfg["TAU"], cfg["X_L"] + j * cfg["H"]) for j in range(cfg["J"] + 1)]))
    return Errors(
        l_2=np.sqrt(cfg["H"]) * float(np.linalg.norm(e)),
        l_inf=float(np.max(e)),
    )


def solve_pentadiagonal(
    lower2: NDArray[np.float64],
    lower1: NDArray[np.float64],
    main: NDArray[np.float64],
    upper1: NDArray[np.float64],
    upper2: NDArray[np.float64],
    rhs: NDArray[np.float64],
) -> NDArray[np.float64]:
    n = rhs.size
    ab = np.zeros((5, n), dtype=np.float64)
    ab[0, 2:] = upper2
    ab[1, 1:] = upper1
    ab[2, :] = main
    ab[3, :-1] = lower1
    ab[4, :-2] = lower2
    return solve_banded(
        (2, 2),
        ab,
        rhs.copy(),
        overwrite_ab=True,
        overwrite_b=True,
        check_finite=False,
    )
