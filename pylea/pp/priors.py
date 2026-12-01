"""Prior distributions of parameters: Beta, Gamma, Dirichlet, uniform, normal and lognormal.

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

`DirichletRows(rows)` is the prior of a table of parameters: independent Dirichlet
distributions, one per row, each row's concentrations giving 0 to the elements the row
does not allow, whose components are then 0.

    >>> DirichletRows(((1.0, 1.0, 0.0), (2.0, 0.0, 3.0))).count
    2

`Uniform(low, high)` is the uniform distribution on ``[low, high]``, `Normal(mean, sd)`
the normal distribution, and `LogNormal(median, error_factor)` the distribution of
``exp(Z)`` for a normal `Z` of mean ``log(median)``, where `error_factor` is the ratio of
the 95th percentile to the median, as the industry data publish a lognormal:

    >>> round(LogNormal(1, 3).sigma, 6)
    0.667909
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
    """The Dirichlet distribution with the positive entries of `concentrations`, on the
    face of the simplex over ``len(concentrations)`` elements, at least two, where the
    components of the other entries, which are 0, are 0.  With one positive entry it is
    that element's vertex.

        >>> Dirichlet((1.0,))
        Traceback (most recent call last):
          ...
        ValueError: Dirichlet: needs at least two concentrations; got 1
        >>> Dirichlet((0.0, 0.0))
        Traceback (most recent call last):
          ...
        ValueError: Dirichlet: every concentration is 0, so no element has probability
    """

    concentrations: tuple[float, ...]

    def __post_init__(self) -> None:
        values = tuple(self.concentrations)
        if len(values) < 2:
            raise ValueError(f"Dirichlet: needs at least two concentrations; got "
                             f"{len(values)}")
        checked = tuple(_non_negative(c, f"Dirichlet: concentration {i}")
                        for i, c in enumerate(values))
        if not any(checked):
            raise ValueError("Dirichlet: every concentration is 0, so no element has "
                             "probability")
        object.__setattr__(self, "concentrations", checked)

    @property
    def positive(self) -> tuple[int, ...]:
        """The elements whose components are not always 0."""
        return tuple(i for i, c in enumerate(self.concentrations) if c > 0)

    @property
    def size(self) -> int:
        """The number of elements of the simplex a draw is a point of."""
        return len(self.concentrations)

    @property
    def support(self) -> tuple[float, float]:
        """The interval holding every component of a draw."""
        return (0.0, 1.0)


@dataclass(frozen=True, slots=True)
class DirichletRows:
    """Independent Dirichlet distributions, one per row of a table: row `r` is the
    Dirichlet distribution with the positive entries of ``rows[r]`` as concentrations, on
    the face of the simplex over ``len(rows[r])`` elements where the others are 0.  A row
    with one positive entry is that element's vertex.

        >>> DirichletRows(((1.0, 0.0), (0.0, 0.0)))
        Traceback (most recent call last):
          ...
        ValueError: DirichletRows: row 1 allows no element
    """

    rows: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        rows = tuple(tuple(r) for r in self.rows)
        if not rows:
            raise ValueError("DirichletRows: needs at least one row")
        size = len(rows[0])
        if size < 2 or any(len(r) != size for r in rows):
            raise ValueError(f"DirichletRows: every row needs the same number of "
                             f"concentrations, at least two; got {[len(r) for r in rows]}")
        checked = []
        for i, r in enumerate(rows):
            values = tuple(_non_negative(c, f"DirichletRows: row {i}, concentration {k}")
                           for k, c in enumerate(r))
            positive = sum(c > 0 for c in values)
            if positive == 0:
                raise ValueError(f"DirichletRows: row {i} allows no element")
            checked.append(values)
        object.__setattr__(self, "rows", tuple(checked))

    @property
    def size(self) -> int:
        """The number of elements of the simplex each row is a point of."""
        return len(self.rows[0])

    @property
    def count(self) -> int:
        """The number of rows."""
        return len(self.rows)

    @property
    def support(self) -> tuple[float, float]:
        """The interval holding every component of every row."""
        return (0.0, 1.0)


def _non_negative(value, what: str) -> float:
    """`value` as a float, or `TypeError` or `ValueError` naming `what` unless it is a finite
    non-negative real number."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{what} must be a real number; got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number >= 0):
        raise ValueError(f"{what} must be finite and non-negative; got {value!r}")
    return number


def _finite(value, what: str) -> float:
    """`value` as a float, or `TypeError` or `ValueError` naming `what` unless it is a finite
    real number."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{what} must be a real number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite; got {value!r}")
    return number


@dataclass(frozen=True, slots=True)
class Uniform:
    """The uniform distribution on ``[low, high]``.

        >>> Uniform(1, 1)
        Traceback (most recent call last):
          ...
        ValueError: Uniform: low must be below high; got 1 and 1
    """

    low: float
    high: float

    def __post_init__(self) -> None:
        low, high = _finite(self.low, "Uniform: low"), _finite(self.high, "Uniform: high")
        if not low < high:
            raise ValueError(f"Uniform: low must be below high; got {self.low!r} and "
                             f"{self.high!r}")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    @property
    def size(self) -> int:
        """0: a draw is one real number."""
        return 0

    @property
    def support(self) -> tuple[float, float]:
        """The interval holding every value of a draw."""
        return (self.low, self.high)


@dataclass(frozen=True, slots=True)
class Normal:
    """The normal distribution with `mean` and standard deviation `sd`."""

    mean: float
    sd: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", _finite(self.mean, "Normal: mean"))
        object.__setattr__(self, "sd", _positive(self.sd, "Normal: sd"))

    @property
    def size(self) -> int:
        """0: a draw is one real number."""
        return 0

    @property
    def support(self) -> tuple[float, float]:
        """The interval holding every value of a draw."""
        return (-math.inf, math.inf)


# The 95th percentile of the standard normal distribution, which relates the error factor
# of a lognormal distribution to the standard deviation of its logarithm.
_Z95 = 1.6448536269514722


@dataclass(frozen=True, slots=True)
class LogNormal:
    """The lognormal distribution with `median` and `error_factor`, the ratio of its 95th
    percentile to its median, which is above 1.

        >>> LogNormal(1, 1)
        Traceback (most recent call last):
          ...
        ValueError: LogNormal: the error factor must be above 1; got 1
    """

    median: float
    error_factor: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "median", _positive(self.median, "LogNormal: median"))
        factor = _positive(self.error_factor, "LogNormal: error factor")
        if not factor > 1:
            raise ValueError(f"LogNormal: the error factor must be above 1; got "
                             f"{self.error_factor!r}")
        object.__setattr__(self, "error_factor", factor)

    @property
    def mu(self) -> float:
        """The mean of the logarithm of a draw."""
        return math.log(self.median)

    @property
    def sigma(self) -> float:
        """The standard deviation of the logarithm of a draw."""
        return math.log(self.error_factor) / _Z95

    @property
    def size(self) -> int:
        """0: a draw is one real number."""
        return 0

    @property
    def support(self) -> tuple[float, float]:
        """The interval holding every value of a draw."""
        return (0.0, math.inf)


type Prior = Beta | Gamma | Dirichlet | DirichletRows | Uniform | Normal | LogNormal
