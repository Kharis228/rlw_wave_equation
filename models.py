from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.core import Tracer

jax.config.update("jax_enable_x64", True)


ScalarFn = Callable[[float, float], float]

SECH4_K = math.sqrt(13.0) / 26.0
SECH4_C = 169.0 / 133.0
SECH4_SCALE = 15.0 / 19.0


def nth_partial(fun: ScalarFn, ns: list[int]) -> ScalarFn:
    g = fun
    for i, n in enumerate(ns):
        for _ in range(n):
            g = jax.grad(g, argnums=i)
    g = jax.jit(g)
    return lambda t, x: float(g(float(t), float(x)))


class RLWModel(ABC):
    """Interface for exact model function and its PDE right-hand side."""

    @abstractmethod
    def f(self, t: float, x: float) -> float:
        raise NotImplementedError

    @abstractmethod
    def f_xx(self, t: float, x: float) -> float:
        raise NotImplementedError

    @abstractmethod
    def get_rlw(self, t: float, x: float) -> float:
        raise NotImplementedError

    # Backward-compatible alias with previous name in code.
    def g(self, t: float, x: float) -> float:
        return self.get_rlw(t, x)


class ZeroRLWModel(RLWModel):
    """Model with zero f_xx and zero PDE source."""

    def __init__(self, f: ScalarFn):
        self._f = f

    def f(self, t: float, x: float) -> float:
        return float(self._f(float(t), float(x)))

    def f_xx(self, t: float, x: float) -> float:
        return 0.0

    def get_rlw(self, t: float, x: float) -> float:
        return 0.0


class MainFormulaRLWModel(RLWModel):
    """
    Model that computes f_xx and RLW source by formulas from main.py:
      f_t - k2 f_xxt + k4 f_xxxxt + k1 f_x + mu f f_x
    """

    def __init__(
        self,
        f: ScalarFn,
        k_1: float = 0.0,
        k_2: float = 0.0,
        k_4: float = 0.0,
        mu: float = 0.0,
    ) -> None:
        self._f = f
        self.k_1 = k_1
        self.k_2 = k_2
        self.k_4 = k_4
        self.mu = mu

        self._f_xx = nth_partial(self._f, [0, 2])
        self._f_t = nth_partial(self._f, [1, 0])
        self._f_xxt = nth_partial(self._f, [1, 2]) if self.k_2 != 0.0 else None
        self._f_xxxxt = nth_partial(self._f, [1, 4]) if self.k_4 != 0.0 else None
        self._f_x = nth_partial(self._f, [0, 1]) if self.k_1 != 0.0 or self.mu != 0.0 else None

    def f(self, t: float, x: float) -> float:
        return float(self._f(float(t), float(x)))

    def f_xx(self, t: float, x: float) -> float:
        return self._f_xx(t, x)

    def get_rlw(self, t: float, x: float) -> float:
        u_t = self._f_t(t, x)
        u_xxt = self._f_xxt(t, x) if self._f_xxt is not None else 0.0
        u_xxxxt = self._f_xxxxt(t, x) if self._f_xxxxt is not None else 0.0
        needs_u_x = self.k_1 != 0.0 or self.mu != 0.0
        u_x = self._f_x(t, x) if needs_u_x and self._f_x is not None else 0.0
        nonlinear_term = self.mu * self.f(t, x) * u_x if self.mu != 0.0 else 0.0
        transport_term = self.k_1 * u_x if self.k_1 != 0.0 else 0.0
        return u_t - self.k_2 * u_xxt + self.k_4 * u_xxxxt + transport_term + nonlinear_term


def custom_f(t: float, x: float) -> float:
    # return 1.3 + 3.5 * x + 0.53 * t
    return 3.0 + 2.73 * x**2 + 1.32 * t


def sech(x):
    if isinstance(x, Tracer | jax.Array):
        return 1.0 / jnp.cosh(x)
    return 1.0 / math.cosh(float(x))


def sech4_wave_f(t: float, x: float) -> float:
    if isinstance(x, Tracer | jax.Array):
        z = SECH4_K * (x - SECH4_C * t)
        return SECH4_SCALE * sech(z) ** 4
    z = SECH4_K * (float(x) - SECH4_C * float(t))
    sech_z = 1.0 / math.cosh(z)
    return SECH4_SCALE * sech_z * sech_z * sech_z * sech_z
