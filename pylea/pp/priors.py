"""Prior distributions of parameters: Beta, Gamma and Dirichlet.

A prior is the distribution a `pylea.pp.ir.Draw` draws from.  Its arguments are numbers,
checked when it is made, and it is hashable, so that equal draws make equal bodies.

    >>> Beta(2.48, 7220).support, Gamma(1.26, 7.17e6).support
    ((0.0, 1.0), (0.0, inf))
    >>> Dirichlet((80.0, 15.0, 5.0)).size
    3

`Beta(a, b)` has the density ``u**(a - 1) (1 - u)**(b - 1) / B(a, b)`` on ``[0, 1]``.
`Gamma(shape, rate)` has the density ``rate**shape x**(shape - 1) exp(-rate x) /
Gamma(shape)`` on ``[0, inf)``, with mean ``shape / rate``, which is how the industry data
of probabilistic risk assessment publish a failure rate.  `Dirichlet(concentrations)` is
the distribution on the simplex over ``len(concentrations)`` elements with density
proportional to the product of ``w_i**(c_i - 1)``.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass


def _positive(value, what: str) -> float:
    """`value` as a float, or `TypeError` or `ValueError` naming `what` unless it is a finite
    positive real number."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{what} must be a real number; got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{what} must be finite and positive; got {value!r}")
    return number


@dataclass(frozen=True, slots=True)
class Beta:
    """The Beta distribution with shape parameters `a` and `b`, on ``[0, 1]``.

        >>> Beta(0, 1)
        Traceback (most recent call last):
          ...
        ValueError: Beta: a must be finite and positive; got 0
    """

    a: float
    b: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "a", _positive(self.a, "Beta: a"))
        object.__setattr__(self, "b", _positive(self.b, "Beta: b"))

    @property
    def size(self) -> int:
        """0: a draw is one real number."""
        return 0

    @property
    def support(self) -> tuple[float, float]:
        """The interval holding every value of a draw."""
        return (0.0, 1.0)


@dataclass(frozen=True, slots=True)
class Gamma:
    """The Gamma distribution with `shape` and `rate`, on ``[0, inf)``, with mean
    ``shape / rate``."""

    shape: float
    rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _positive(self.shape, "Gamma: shape"))
        object.__setattr__(self, "rate", _positive(self.rate, "Gamma: rate"))

    @property
    def size(self) -> int:
        """0: a draw is one real number."""
        return 0

    @property
    def support(self) -> tuple[float, float]:
        """The interval holding every value of a draw."""
        return (0.0, math.inf)


@dataclass(frozen=True, slots=True)
class Dirichlet:
    """The Dirichlet distribution with `concentrations`, on the simplex over as many
    elements, at least two.

        >>> Dirichlet((1.0,))
        Traceback (most recent call last):
          ...
        ValueError: Dirichlet: needs at least two concentrations; got 1
    """

    concentrations: tuple[float, ...]

    def __post_init__(self) -> None:
        values = tuple(self.concentrations)
        if len(values) < 2:
            raise ValueError(f"Dirichlet: needs at least two concentrations; got "
                             f"{len(values)}")
        object.__setattr__(self, "concentrations", tuple(
            _positive(c, f"Dirichlet: concentration {i}") for i, c in enumerate(values)))

    @property
    def size(self) -> int:
        """The number of elements of the simplex a draw is a point of."""
        return len(self.concentrations)

    @property
    def support(self) -> tuple[float, float]:
        """The interval holding every component of a draw."""
        return (0.0, 1.0)


type Prior = Beta | Gamma | Dirichlet
