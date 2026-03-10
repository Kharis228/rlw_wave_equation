from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


ScalarFn = Callable[[float, float], float]


def nth_partial(fun: ScalarFn, ns: list[int]) -> ScalarFn:
    g = fun
    for i, n in enumerate(ns):
        for _ in range(n):
            g = jax.grad(g, argnums=i)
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
        self._f_xxt = nth_partial(self._f, [1, 2])
        self._f_xxxxt = nth_partial(self._f, [1, 4])
        self._f_x = nth_partial(self._f, [0, 1])

    def f(self, t: float, x: float) -> float:
        return float(self._f(float(t), float(x)))

    def f_xx(self, t: float, x: float) -> float:
        return self._f_xx(t, x)

    def get_rlw(self, t: float, x: float) -> float:
        u_t = self._f_t(t, x)
        u_xxt = self._f_xxt(t, x)
        u_xxxxt = self._f_xxxxt(t, x)
        u_x = self._f_x(t, x)
        return u_t - self.k_2 * u_xxt + self.k_4 * u_xxxxt + self.k_1 * u_x + self.mu * self.f(t, x) * u_x


def custom_f(t: float, x: float) -> float:
    # return 3.0 + 2.73 * x + 1.32 * t
    return 3.0 + 2.73 * x**2 + 1.32 * t


def sech(x):
    return 1.0 / jnp.cosh(x)


def sech4_wave_f(t: float, x: float) -> float:
    k = jnp.sqrt(13.0) / 26.0
    c = 169.0 / 133.0
    z = k * (float(x) - c * float(t))
    return (15.0 / 19.0) * sech(z) ** 4
