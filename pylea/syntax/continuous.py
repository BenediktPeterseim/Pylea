"""Continuous variables: real numbers and points of a simplex, the parameters of a PP.

A continuous variable exists only inside a `pylea.syntax.pp.PP`.  `Probability`, `Rate`
and `Real` are real numbers within ``[0, 1]``, ``[0, inf)`` and the real line, and
`Probabilities[E]` is a point of the probability simplex over the elements of the `Enum`
`E`.  A parameter is drawn from its prior, as a coin flip is drawn:

    >>> from pylea import PP, Bool, Enum, flip, prob, probability_mass_function
    >>> @PP
    ... def line_fails() -> Bool:
    ...     fails_to_open = Probability.beta(2.48, 7220)
    ...     per_hour = Rate.gamma(1.26, 7.17e6)
    ...     return flip(fails_to_open) | flip(1 - exp(-24 * per_hour))
    >>> print(line_fails)
    @PP
    def line_fails() -> Bool:
        fails_to_open = Probability.beta(2.48, 7220)
        per_hour = Rate.gamma(1.26, 7170000)
        w2 = flip(fails_to_open)
        w3 = -24
        w4 = w3 * per_hour
        w5 = exp(w4)
        w6 = 1
        w7 = w6 - w5
        w8 = flip(w7)
        w9 = w2 | w8
        return w9

**Every continuous variable has a range**, an interval holding every value it can take:
that of its prior, or one computed from the ranges of the operands by interval
arithmetic, rounded outwards where a bound is not exact.  The class of a result is the
narrowest of `Probability`, `Rate` and `Real` containing its range, and a variable is
accepted where a type is declared, as by `flip` or by a parameter, if its range lies
within the declared one.  So ``1 - exp(-24 * per_hour)`` is a `Probability`:

    >>> @PP
    ... def ranges() -> Bool:
    ...     lam = Rate.gamma(1.26, 7.17e6)
    ...     p = 1 - exp(-24 * lam)
    ...     assert type(p) is Probability and p.range == (0.0, 1.0)
    ...     assert type(2 * p).__name__ == "Rate"
    ...     return flip(p)

A value that is not a parameter is a constant; arithmetic with numbers makes constants
of them.  The operations are ``+``, ``-``, ``*``, ``/``, negation, `exp`, `log`, `Phi`,
`minimum` and `maximum`, the components ``w[e]`` of a `Probabilities`, `map` with any
Python function (`mapped`), and `flip` and `E.random`, whose probabilities may be
continuous variables.  The comparisons ``<``, ``<=``, ``>`` and ``>=`` give `Bool`s:

    >>> @PP
    ... def safe() -> Bool:
    ...     return Probability.beta(2.48, 7220) <= 1e-3
    >>> print(safe)
    @PP
    def safe() -> Bool:
        w0 = Probability.beta(2.48, 7220)
        w1 = 0.001
        w2 = w0 <= w1
        return w2

A division by 0, the logarithm of 0 and a `map` value its declared type cannot hold are
not values of a PP; computing one raises `ValueError`.

**A continuous value that depends on a discrete one.**  A prior takes numbers, so a draw
never depends on a discrete variable; a value does through `match` with continuous values,
which selects the value its selector chooses (`selected`), and through `map` with discrete
arguments, whose function receives their values (`mapped`):

    >>> @PP
    ... def mixture() -> Bool:
    ...     wide = flip(0.3)
    ...     x = wide.match({True: Real.normal(0.0, 3.0), False: Real.normal(0.0, 1.0)})
    ...     return x > 2.0
    >>> mixture.names()["x"].__name__
    'Real'

Besides the priors above, `Real.uniform` draws from an interval, which elimination covers
where the interval lies within ``[0, 1]``, and `Real.normal` and `Rate.lognormal` draw
parameters that have no Gauss rule.

**A table of parameters** holds one point of a simplex per value of its parents: its type
is ``Probabilities[E, P_1, ..., P_k]``.  ``E.cpt_prior(parents, concentration, allowed)``
draws one, each row from a Dirichlet distribution over the values `allowed` gives it;
``E.cpt(table)(p_1, ..., p_k)`` draws from the row its arguments choose, and
``table[(v_1, ..., v_k)]`` is a row:

    >>> class Party(Enum):
    ...     elements = ["Con", "Lab", "SNP"]
    >>> class Nation(Enum):
    ...     elements = ["England", "Scotland"]
    >>> @PP
    ... def vote() -> Party:
    ...     table = Party.cpt_prior([Nation], 1, allowed=lambda nation: (
    ...         ["Con", "Lab", "SNP"] if nation == "Scotland" else ["Con", "Lab"]))
    ...     return Party.cpt(table)("England")
    >>> probability_mass_function(vote)
    {'Con': 0.5, 'Lab': 0.5, 'SNP': 0.0}
"""
from __future__ import annotations

import itertools
import math
import numbers
import sys
from fractions import Fraction
from collections.abc import Callable
from typing import Any, ClassVar, Self, overload

from pylea.pp.ir import (SCALAR, Apply, Categorical, Compare, Component, Constant, Draw,
                         Flip, Map, Operation, Row, Rows, Select, Simplex, Term, phi)
from pylea.pp.priors import Beta, Dirichlet, DirichletRows, Gamma, LogNormal, Normal, Uniform
from pylea.syntax.dpp import Bool
from pylea.syntax.traced import Traced, active_definition
from pylea.syntax.variable import (Continuous, Variable, is_bool, require_variable_type)


# -- ranges -----------------------------------------------------------------------------

def _down(q: Fraction | float) -> float:
    """The largest float at most `q`."""
    if isinstance(q, float):
        return q
    f = float(q)
    return math.nextafter(f, -math.inf) if Fraction(f) > q else f


def _up(q: Fraction | float) -> float:
    """The smallest float at least `q`."""
    if isinstance(q, float):
        return q
    f = float(q)
    return math.nextafter(f, math.inf) if Fraction(f) < q else f


def _exact(x: float) -> Fraction | float:
    """`x` as an exact rational, or itself where it is infinite."""
    return Fraction(x) if math.isfinite(x) else x


def _product(a: float | Fraction, b: float | Fraction) -> Fraction | float:
    """``a * b``, exactly where both are finite; a zero times an infinity is 0, as the
    bound of a product of intervals needs."""
    if a == 0 or b == 0:
        return Fraction(0)
    if math.isfinite(a) and math.isfinite(b):
        return Fraction(a) * Fraction(b)
    return a * b


def _range_of(operation: Operation, ranges: list[tuple[float, float]]
              ) -> tuple[float, float]:
    """The interval holding every value of `operation` on arguments within `ranges`.

        >>> _range_of(Operation.SUB, [(1.0, 1.0), (0.0, 1.0)])
        (0.0, 1.0)
        >>> _range_of(Operation.MUL, [(0.1, 0.1), (0.0, 1.0)])
        (0.0, 0.1)
        >>> _range_of(Operation.EXP, [(-math.inf, 0.0)])
        (0.0, 1.0)
    """
    if operation is Operation.NEG:
        (low, high), = ranges
        return -high, -low
    if operation is Operation.EXP:
        (low, high), = ranges
        return max(_exp_bound(low, -math.inf), 0.0), _exp_bound(high, math.inf)
    if operation is Operation.LOG:
        (low, high), = ranges
        assert 0 <= low <= high and high > 0
        return (-math.inf if low == 0 else _log_bound(low, -math.inf),
                _log_bound(high, math.inf))
    if operation is Operation.PHI:
        (low, high), = ranges
        return _phi_bound(low, -math.inf), _phi_bound(high, math.inf)
    (a, b), (c, d) = ranges
    if operation is Operation.MIN:
        return min(a, c), min(b, d)
    if operation is Operation.MAX:
        return max(a, c), max(b, d)
    if operation is Operation.ADD:
        return _down(_exact(a) + _exact(c)), _up(_exact(b) + _exact(d))
    if operation is Operation.SUB:
        return _down(_exact(a) - _exact(d)), _up(_exact(b) - _exact(c))
    if operation is Operation.MUL:
        corners = [_product(x, y) for x in (a, b) for y in (c, d)]
        return _down(min(corners)), _up(max(corners))
    assert operation is Operation.DIV
    if c <= 0 <= d:
        return -math.inf, math.inf
    # [a, b] / [c, d] is [a, b] times [1/d, 1/c], with 1/inf = 0.
    reciprocals = [Fraction(0) if math.isinf(y) else 1 / Fraction(y) for y in (d, c)]
    corners = [_product(x, r) for x in (a, b) for r in reciprocals]
    return _down(min(corners)), _up(max(corners))


def _exp_bound(x: float, outwards: float) -> float:
    """``exp(x)`` rounded towards `outwards`: exact at minus infinity, 0 and infinity, the
    largest float or infinity beyond the float range, and one step out otherwise, since
    `math.exp` is within a step of the true value."""
    exact = {-math.inf: 0.0, 0.0: 1.0, math.inf: math.inf}
    if x in exact:
        return exact[x]
    try:
        return math.nextafter(math.exp(x), outwards)
    except OverflowError:
        return math.inf if outwards > 0 else sys.float_info.max


def _log_bound(x: float, outwards: float) -> float:
    """``log(x)`` for ``x > 0`` rounded towards `outwards`: exact at 1 and infinity, and one
    step out otherwise, as `_exp_bound` takes `math.exp` to be."""
    if x == 1.0 or math.isinf(x):
        return math.log(x)
    return math.nextafter(math.log(x), outwards)


def _phi_bound(x: float, outwards: float) -> float:
    """`Phi` at `x` rounded towards `outwards`, within ``[0, 1]``: exact at the infinities
    and at 0, otherwise computed with 80 bits by mpmath and moved one step out, since the
    float nearest to that value is within half a step of the true one."""
    if math.isinf(x):
        return 0.0 if x < 0 else 1.0
    if x == 0:
        return 0.5
    from mpmath import mp

    with mp.workprec(80):
        nearest = float(mp.ncdf(mp.mpf(x)))
    return min(1.0, max(0.0, math.nextafter(nearest, outwards)))


def _class_of(low: float, high: float) -> type[Real]:
    """The narrowest of `Probability`, `Rate` and `Real` whose range holds
    ``[low, high]``."""
    if low >= 0 and high <= 1:
        return Probability
    if low >= 0:
        return Rate
    return Real


# -- recording --------------------------------------------------------------------------

class _Operation:
    """A continuous operation as a callable recorded by `pylea.syntax.traced.Traced`: its
    types, its op of `pylea.pp.ir` as `prim`, and how a listing writes it as `label`."""

    def __init__(self, input_types: tuple, output_types: tuple, prim, label: str) -> None:
        self.prim = prim
        self.label = label
        self._input_types = input_types
        self._output_types = output_types

    def input_types(self) -> tuple:
        return self._input_types

    def output_types(self) -> tuple:
        return self._output_types

    def parameter_names(self) -> tuple[str, ...]:
        return ()

    def name(self) -> str:
        return self.label


def _single(result) -> Any:
    """The one variable a call with one output gives."""
    assert result is not None and not isinstance(result, tuple)
    return result


def _definition(what: str) -> Traced:
    """The active definition, checked to be one that holds continuous variables.  Raises
    `RuntimeError` outside a definition and `TypeError` inside a DPP."""
    definition = active_definition()
    if definition is None:
        raise RuntimeError(f"{what} was called outside a definition: continuous variables "
                           "exist only inside a function decorated with @PP.")
    if not definition._accepts(Real):
        raise TypeError(f"{what}: {definition.name()!r} is a {type(definition).__name__}, "
                        "and continuous variables exist only in a PP; define it with @PP.")
    return definition


def _recorded(prim, args: tuple, result: type, label: str,
              low: float, high: float):
    """The variable of type `result`, of range ``[low, high]``, that `prim` computes from
    `args`, now recorded in the active definition."""
    definition = _definition(label)
    operation = _Operation(tuple(type(x) for x in args), (result,), prim, label)
    out = _single(definition._record(operation, args, calls_a_definition=False))
    out._narrow(low, high)
    return out


def _operand(x, what: str) -> Real:
    """`x` as a real variable: itself, or a constant made of a number.  Raises `TypeError`
    for anything else."""
    if isinstance(x, Real):
        return x
    if is_bool(x) or not isinstance(x, numbers.Real):
        raise TypeError(f"{what}: expected a real number or a real variable; got "
                        f"{type(x).__name__}")
    return Real.const(float(x))


def _applied(operation: Operation, *xs, symbol: str) -> Real:
    """`operation` of the real variables or numbers `xs`, recorded."""
    args = tuple(_operand(x, symbol) for x in xs)
    low, high = _range_of(operation, [x.range for x in args])
    return _recorded(Apply(operation), args, _class_of(low, high), symbol, low, high)


# -- the types --------------------------------------------------------------------------

class Real(Continuous):
    """A real number of a PP, with its range.

    The class says what the range at most is, ``(-inf, inf)`` for a `Real`, ``[0, 1]``
    for a `Probability` and ``[0, inf)`` for a `Rate`; `range` gives the interval of this
    variable, which may be narrower.
    """

    _bounds: ClassVar[tuple[float, float]] = (-math.inf, math.inf)

    def __init__(self, definition: Traced, wire: int) -> None:
        self.__definition = definition
        self.wire = wire
        self.__range = type(self)._bounds

    @property
    def range(self) -> tuple[float, float]:
        """The interval holding every value this variable can take."""
        return self.__range

    def _narrow(self, low: float, high: float) -> None:
        """Nothing, having set the range of this variable to ``[low, high]``, which lies
        within the bounds of its class."""
        bound_low, bound_high = type(self)._bounds
        assert bound_low <= low <= high <= bound_high, (low, high, type(self))
        self.__range = (low, high)

    def to_be_used_within(self) -> Traced:
        """The definition this variable belongs to."""
        return self.__definition

    def _wires(self) -> tuple[int, ...]:
        return (self.wire,)

    @classmethod
    def _wire_kinds(cls) -> tuple:
        return (SCALAR,)

    @classmethod
    def _on(cls, definition: Traced, wires: tuple[int, ...]) -> Self:
        (wire,) = wires
        return cls(definition, wire)

    @classmethod
    def uniform(cls, low: float, high: float) -> Real:
        """A parameter drawn from the uniform distribution on ``[low, high]``, of the
        narrowest class holding that interval, so that ``Real.uniform(0, 1)`` is a
        `Probability`.

        Raises `ValueError` unless both are finite, `low` is below `high`, and the interval
        lies within the bounds of `cls`.
        """
        prior = Uniform(low, high)
        bound_low, bound_high = cls._bounds
        if not bound_low <= prior.low < prior.high <= bound_high:
            raise ValueError(f"{cls.__name__}.uniform: [{low}, {high}] is not within "
                             f"[{bound_low}, {bound_high}]")
        label = f"{cls.__name__}.uniform({_number(low)}, {_number(high)})"
        return _recorded(Draw(prior), (), _class_of(prior.low, prior.high), label,
                         prior.low, prior.high)

    @classmethod
    def normal(cls, mean: float, sd: float) -> Real:
        """A parameter drawn from the normal distribution with `mean` and standard
        deviation `sd`, a `Real`.

        Raises `ValueError` unless `mean` is finite and `sd` finite and positive, and
        `TypeError` where called as `Probability.normal` or `Rate.normal`, whose bounds a
        normal draw does not keep.
        """
        if cls is not Real:
            raise TypeError(f"{cls.__name__}.normal: a normal draw can take any real value; "
                            "draw it as Real.normal")
        prior = Normal(mean, sd)
        label = f"Real.normal({_number(mean)}, {_number(sd)})"
        return _recorded(Draw(prior), (), Real, label, -math.inf, math.inf)

    @classmethod
    def const(cls, value: float) -> Real:
        """The number `value` as a constant of a PP; its class is the narrowest holding it.

        Raises `ValueError` for a value that is not finite or lies outside the bounds of
        `cls`, and `TypeError` for anything but a real number.
        """
        what = f"{cls.__name__}.const({value!r})"
        if is_bool(value) or not isinstance(value, numbers.Real):
            raise TypeError(f"{what}: expected a real number; got {type(value).__name__}")
        number = float(value)
        low, high = cls._bounds
        if not (math.isfinite(number) and low <= number <= high):
            raise ValueError(f"{what}: the value must be finite and within [{low}, {high}]")
        written = int(number) if number.is_integer() else number
        return _recorded(Constant(number), (), _class_of(number, number), repr(written),
                         number, number)

    @classmethod
    def _accepted(cls, value, what: str) -> Real:
        """`value` where a `cls` is expected: a real variable whose range lies within the
        bounds of `cls`, or a number, which becomes a constant.  Raises `TypeError` for
        anything else, and `ValueError` for a range or a number outside the bounds."""
        if isinstance(value, Continuous):
            if not isinstance(value, Real):
                raise TypeError(f"{what} must be a {cls.__name__}; got a "
                                f"{type(value).__name__}")
            low, high = cls._bounds
            if not low <= value.range[0] <= value.range[1] <= high:
                raise ValueError(f"{what} must be a {cls.__name__}, within [{low}, {high}]; "
                                 f"got a variable of range [{value.range[0]}, "
                                 f"{value.range[1]}]")
            return value
        if isinstance(value, Variable) or is_bool(value) or not isinstance(value,
                                                                           numbers.Real):
            raise TypeError(f"{what} must be a {cls.__name__}; got a "
                            f"{type(value).__name__}")
        low, high = cls._bounds
        if not (math.isfinite(float(value)) and low <= float(value) <= high):
            raise ValueError(f"{what} must be a {cls.__name__}, within [{low}, {high}]; "
                             f"got {value!r}")
        return cls.const(float(value))

    def _constants(self, value, what: str) -> tuple[Constant]:
        """The op computing this variable set to the number `value`.  Raises `TypeError`
        for anything but a real number and `ValueError` for a value outside its range."""
        if is_bool(value) or not isinstance(value, numbers.Real):
            raise TypeError(f"{what}: expected a real number; got {type(value).__name__}")
        number = float(value)
        low, high = self.range
        if not (math.isfinite(number) and low <= number <= high):
            raise ValueError(f"{what}: {value!r} is outside the range [{low}, {high}] of the "
                             "variable")
        return (Constant(number),)

    def __add__(self, other) -> Real:
        return _applied(Operation.ADD, self, other, symbol="+")

    def __radd__(self, other) -> Real:
        return _applied(Operation.ADD, other, self, symbol="+")

    def __sub__(self, other) -> Real:
        return _applied(Operation.SUB, self, other, symbol="-")

    def __rsub__(self, other) -> Real:
        return _applied(Operation.SUB, other, self, symbol="-")

    def __mul__(self, other) -> Real:
        return _applied(Operation.MUL, self, other, symbol="*")

    def __rmul__(self, other) -> Real:
        return _applied(Operation.MUL, other, self, symbol="*")

    def __truediv__(self, other) -> Real:
        """This variable divided by `other`, a number or a real variable.  Raises
        `ZeroDivisionError` for the number 0.  A divisor whose range holds 0 gives a result
        of range the real line, and a division by 0 when the value is computed raises
        `ValueError`."""
        if not isinstance(other, Continuous) and not is_bool(other) and isinstance(
                other, numbers.Real) and float(other) == 0:
            raise ZeroDivisionError(f"a continuous variable divided by {other!r}")
        return _applied(Operation.DIV, self, other, symbol="/")

    def __rtruediv__(self, other) -> Real:
        """The number `other` divided by this variable."""
        return _applied(Operation.DIV, other, self, symbol="/")

    def __neg__(self) -> Real:
        return _applied(Operation.NEG, self, symbol="neg")

    def __lt__(self, other: Real | float) -> Bool:
        """The event that this variable is below `other`, a number or a real variable."""
        return _compared("<", self, other)

    def __le__(self, other: Real | float) -> Bool:
        """The event that this variable is at most `other`."""
        return _compared("<=", self, other)

    def __gt__(self, other: Real | float) -> Bool:
        """The event that this variable is above `other`."""
        return _compared(">", self, other)

    def __ge__(self, other: Real | float) -> Bool:
        """The event that this variable is at least `other`."""
        return _compared(">=", self, other)

    def map(self, f: Callable[..., Any], *others: Real | Probabilities | Variable | float,
            data_type: type):
        """`f` applied to this variable's value, and to those of `others` alongside it; see
        `mapped`."""
        return mapped(f, self, *others, data_type=data_type)

    def __bool__(self) -> bool:
        raise TypeError("a continuous variable has no truth value while the PP is traced; "
                        "it becomes a Bool through flip")

    def __repr__(self) -> str:
        return f"<{type(self).__name__} of range [{self.range[0]}, {self.range[1]}]>"


class Probability(Real):
    """A real number within ``[0, 1]``, such as the probability of a coin flip."""

    _bounds = (0.0, 1.0)

    @classmethod
    def beta(cls, a: float, b: float) -> Probability:
        """A parameter drawn from ``Beta(a, b)``, with mean ``a / (a + b)``.

        Raises `ValueError` unless both are finite and positive.
        """
        prior = Beta(a, b)
        label = f"Probability.beta({_number(a)}, {_number(b)})"
        return _recorded(Draw(prior), (), Probability, label, 0.0, 1.0)


class Rate(Real):
    """A real number within ``[0, inf)``, such as a failure rate per hour."""

    _bounds = (0.0, math.inf)

    @classmethod
    def gamma(cls, shape: float, rate: float) -> Rate:
        """A parameter drawn from ``Gamma(shape, rate)``, with mean ``shape / rate``, which
        is how the industry data of probabilistic risk assessment publish a failure rate.

        Raises `ValueError` unless both are finite and positive.
        """
        prior = Gamma(shape, rate)
        label = f"Rate.gamma({_number(shape)}, {_number(rate)})"
        return _recorded(Draw(prior), (), Rate, label, 0.0, math.inf)

    @classmethod
    def lognormal(cls, median: float, error_factor: float) -> Rate:
        """A parameter drawn from the lognormal distribution with `median` and
        `error_factor`, the ratio of its 95th percentile to its median, which is how the
        industry data publish a lognormal.

        Raises `ValueError` unless `median` is finite and positive and `error_factor`
        finite and above 1.  A probability with a lognormal distribution is not a prior of
        its own, since its values above 1 must be dealt with: a PP clips it to 1 with
        ``minimum(q, 1)``, or leaves them out with ``observe(q <= 1)``, which are two
        different distributions.
        """
        prior = LogNormal(median, error_factor)
        label = f"Rate.lognormal({_number(median)}, {_number(error_factor)})"
        return _recorded(Draw(prior), (), Rate, label, 0.0, math.inf)


def _number(x) -> str:
    """`x` as a listing writes it: an integer without a decimal point."""
    number = float(x)
    return repr(int(number)) if number.is_integer() and abs(number) < 1e15 else repr(number)


def _elements_of(t) -> tuple:
    """The values of the `Enum` or `Bool` `t`, in order: `elements`, or ``(False, True)``."""
    if t is Bool:
        return (False, True)
    return tuple(t.elements)


def _noun(t) -> str:
    """What a message calls the values of `t`: an `Enum`'s elements, `Bool`'s values."""
    return "values" if t is Bool else "elements"


def _patterns_of(t) -> tuple[int, ...]:
    """The bit pattern of each value of the `Enum` or `Bool` `t`, in order."""
    return tuple(t._pattern(t.encoding()(e)) for e in _elements_of(t))


class Probabilities(Continuous):
    """A point of the probability simplex over the values of an `Enum` or of `Bool`: one
    probability per value, summing to 1; or a table of such points, one per value of some
    parents.

    The type of a point over `E` is ``Probabilities[E]``; a variable of it is drawn with
    `dirichlet` and read by ``E.random(w)``, and ``w[e]`` is the `Probability` of the
    value `e`.  The type of a table over `E` with parents ``P_1, ..., P_k`` is
    ``Probabilities[E, P_1, ..., P_k]``; a variable of it is drawn with ``E.cpt_prior``
    and read by ``E.cpt(t)(p_1, ..., p_k)``, and ``t[(v_1, ..., v_k)]`` is the row of the
    parent values ``v_1, ..., v_k``, a ``Probabilities[E]``.  A point is the table without
    parents.
    """

    over: ClassVar[type | None] = None
    parents: ClassVar[tuple[type, ...]] = ()
    _types: ClassVar[dict[tuple, type[Probabilities]]] = {}

    def __class_getitem__(cls, key) -> type[Probabilities]:
        element_type, *parents = key if isinstance(key, tuple) else (key,)
        found = Probabilities._types.get((element_type, *parents))
        if found is None:
            if not (element_type is Bool or (
                    isinstance(element_type, type) and hasattr(element_type, "elements")
                    and element_type.elements is not None
                    and len(element_type.elements) >= 2)):
                raise TypeError(f"Probabilities[E] needs an Enum of at least two elements, "
                                f"or Bool; got {element_type!r}")
            for i, parent in enumerate(parents):
                require_variable_type(parent, f"Probabilities: parent {i + 1}")
            name = ", ".join(t.__name__ for t in (element_type, *parents))
            found = type(f"Probabilities[{name}]", (Probabilities,),
                         {"over": element_type, "parents": tuple(parents),
                          "__module__": __name__})
            Probabilities._types[(element_type, *parents)] = found
        return found

    def __init__(self, definition: Traced, wire: int) -> None:
        if type(self).over is None:
            raise TypeError("Probabilities needs its Enum, as Probabilities[E]")
        self.__definition = definition
        self.wire = wire

    @classmethod
    def _size(cls) -> int:
        assert cls.over is not None
        return len(_elements_of(cls.over))

    @classmethod
    def _rows(cls) -> int:
        """The number of rows: of combinations of values of the parents."""
        return math.prod(p.encoding().n_values() for p in cls.parents)

    @classmethod
    def _row_of(cls) -> tuple[int, ...]:
        """The row each bit pattern of the parents reads, a pattern encoding no value of a
        parent reading the row of its first value, as `pylea.syntax.enum.Enum.cpt` does."""
        from pylea.syntax.enum import _value_rows
        return tuple(int(r) for r in _value_rows(cls.parents)[0])

    def to_be_used_within(self) -> Traced:
        """The definition this variable belongs to."""
        return self.__definition

    def _wires(self) -> tuple[int, ...]:
        return (self.wire,)

    @classmethod
    def _wire_kinds(cls) -> tuple:
        if cls.parents:
            return (Rows(cls._rows(), cls._size()),)
        return (Simplex(cls._size()),)

    @classmethod
    def _on(cls, definition: Traced, wires: tuple[int, ...]) -> Self:
        (wire,) = wires
        return cls(definition, wire)

    @classmethod
    def _accepted(cls, value, what: str) -> Probabilities:
        """`value` where a `cls` is expected: a variable of `cls`, or a constant: a point
        of the simplex given as a list of probabilities in the order of the values or as a
        mapping from value to probability, or for a table a mapping from a tuple of parent
        values to such a point.  Raises `TypeError` for any other variable and `ValueError`
        for a point that is not one."""
        if isinstance(value, Probabilities) and type(value) is cls:
            return value
        if isinstance(value, (Variable, Continuous)) or not isinstance(value, (
                list, tuple, dict)):
            raise TypeError(f"{what} must be a {cls.__name__}; got "
                            f"{type(value).__name__}")
        return cls.const(value, what)

    @classmethod
    def const(cls, value, what: str = "Probabilities.const") -> Probabilities:
        """The point `value` of the simplex as a constant of a PP: a list of probabilities
        in the order of the values, or a mapping from value to probability; for a table, a
        mapping from a tuple of parent values to such a point, one for every combination.
        Raises `ValueError` for a negative probability, probabilities not summing to 1, a
        list or mapping that does not match the values, or a row missing."""
        (constant,) = cls._point(value, what)
        shown = (f"{cls.__name__}(...)" if cls.parents
                 else f"{cls.__name__}({list(constant.value)})")  # type: ignore[arg-type]
        return _recorded(constant, (), cls, shown, 0.0, 1.0)

    @staticmethod
    def dirichlet(element_type, concentrations) -> Probabilities:
        """A parameter drawn from the Dirichlet distribution over the values of the `Enum`
        or `Bool` `element_type`, with one concentration per value, in order, or a mapping
        from value to concentration.

        Raises `ValueError` for a concentration that is not finite and positive, a
        mapping missing a value or naming another, or a list of another length.
        """
        cls = Probabilities[element_type]
        elements = _elements_of(element_type)
        values = _per_element(concentrations, element_type, "Probabilities.dirichlet")
        for e, c in zip(elements, values):
            if is_bool(c) or not isinstance(c, numbers.Real) or not (
                    math.isfinite(float(c)) and float(c) > 0):
                raise ValueError(f"Probabilities.dirichlet: the concentration of {e!r} must "
                                 f"be finite and positive; got {c!r}")
        prior = Dirichlet(values)
        label = (f"Probabilities.dirichlet({element_type.__name__}, "
                 f"[{', '.join(_number(c) for c in prior.concentrations)}])")
        assert len(prior.concentrations) == len(elements)
        return _recorded(Draw(prior), (), cls, label, 0.0, 1.0)

    def __getitem__(self, key) -> Any:
        """For a point, the probability of the value `key`, a `Probability`; for a table,
        the row of the parent values `key`, a tuple of one value per parent, a
        ``Probabilities[E]``.  Raises `KeyError` for a value that is not one, and for a key
        that names no row."""
        cls = type(self)
        over = cls.over
        assert over is not None
        if cls.parents:
            from pylea.syntax.enum import _lookup, _value_rows
            _, positions = _value_rows(cls.parents)
            if not (isinstance(key, tuple) and len(key) == len(cls.parents)):
                raise KeyError(f"a row of {cls.__name__} is named by a tuple of one value "
                               f"per parent; got {key!r}")
            row = 0
            for value, position in zip(key, positions):
                j = _lookup(position, value)
                if j is None:
                    raise KeyError(f"{key!r} names no row of {cls.__name__}")
                row = row * len(position) + j
            return _recorded(Row(row, cls._rows(), cls._size()), (self,),
                             Probabilities[over], repr(key), 0.0, 1.0)
        elements = list(_elements_of(over))
        if key not in elements:
            raise KeyError(f"{key!r} is not a value of {over.__name__}")
        index = elements.index(key)
        return _recorded(Component(index, len(elements)), (self,), Probability,
                         repr(key), 0.0, 1.0)

    def map(self, f: Callable[..., Any], *others: Real | Probabilities | Variable | float,
            data_type: type):
        """`f` applied to this point, as a mapping from value to probability, and to the
        values of `others` alongside it; see `mapped`."""
        return mapped(f, self, *others, data_type=data_type)

    def _narrow(self, low: float, high: float) -> None:
        """Nothing: a point of a simplex has no range of its own."""

    def _constants(self, value, what: str) -> tuple[Constant]:
        """The op computing this variable set to `value`, as `const` takes it.  Raises
        `ValueError` as `const` does."""
        return type(self)._point(value, what)

    @classmethod
    def _point(cls, value, what: str) -> tuple[Constant]:
        """The constant op of the point or table `value`, checked as `const` says."""
        over = cls.over
        assert over is not None
        if not cls.parents:
            return (Constant(_checked_point(value, over, what)),)
        from pylea.syntax.enum import _parent_rows
        if not isinstance(value, dict):
            raise ValueError(f"{what}: a table is a mapping from a tuple of parent values to "
                             f"a point; got a {type(value).__name__}")
        _, _, found = _parent_rows(what, list(cls.parents), value)
        return (Constant(tuple(_checked_point(spec, over, f"{what}: row {key!r}")
                               for _, key, spec in found)),)

    def __bool__(self) -> bool:
        raise TypeError("a continuous variable has no truth value while the PP is traced")


def _checked_point(value, over, what: str) -> tuple[float, ...]:
    """`value`, a list of probabilities in the order of the values of `over` or a mapping
    from value to probability, as a point of the simplex.  Raises `ValueError` for a
    negative probability, probabilities not summing to 1, or a list or mapping that does
    not match the values."""
    elements = list(_elements_of(over))
    if isinstance(value, dict):
        if set(value) - set(elements):
            raise ValueError(f"{what}: {sorted(map(repr, set(value) - set(elements)))} "
                             f"are not {_noun(over)} of {over.__name__}")
        values = [value.get(e, 0.0) for e in elements]
    else:
        values = list(value)
        if len(values) != len(elements):
            raise ValueError(f"{what}: {over.__name__} has {len(elements)} {_noun(over)}; "
                             f"got {len(values)} probabilities")
    point = tuple(float(v) for v in values)
    if any(not (math.isfinite(v) and v >= 0) for v in point) or not math.isclose(
            math.fsum(point), 1.0, rel_tol=1e-12):
        raise ValueError(f"{what}: the probabilities must be non-negative and sum to 1; "
                         f"got {point}")
    return point


def _per_element(concentrations, element_type, where: str) -> tuple[float, ...]:
    """One concentration per value of `element_type`, from a list in the order of its
    values or a mapping from value to concentration.  Raises `ValueError` for a mapping
    missing a value or naming another, or a list of another length."""
    elements = _elements_of(element_type)
    if isinstance(concentrations, dict):
        unknown = [k for k in concentrations if k not in elements]
        missing = [e for e in elements if e not in concentrations]
        if unknown or missing:
            raise ValueError(f"{where}: the concentrations name {unknown} that are not "
                             f"{_noun(element_type)} of {element_type.__name__} and miss "
                             f"{missing}")
        return tuple(concentrations[e] for e in elements)
    values = tuple(concentrations)
    if len(values) != len(elements):
        raise ValueError(f"{where}: {element_type.__name__} has {len(elements)} "
                         f"{_noun(element_type)}; got {len(values)} concentrations")
    return values


def cpt_prior_of(child, parent_types, concentration, allowed=None) -> Probabilities:
    """A table of parameters drawn from its prior: one row per combination of values of
    `parent_types`, each drawn from the Dirichlet distribution over the values `allowed`
    gives for it, the others having probability 0;
    `pylea.syntax.enum.Enum.cpt_prior` and `pylea.syntax.dpp.Bool.cpt_prior` call this.

    `concentration` is a number, the concentration of every allowed value, or one per
    value, as a list in their order or a mapping from value to concentration.  `allowed`
    is `None`, every value allowed in every row, or a function of the parents' values,
    one argument per parent, returning the values its row allows.  Raises `ValueError` for
    a concentration that is not finite and positive, a row allowing no value, and an
    allowed value that is not one; `TypeError` for `parent_types` not a list of types.
    """
    from pylea.syntax.enum import _listed, _value_rows

    where = f"{child.__name__}.cpt_prior"
    if isinstance(parent_types, type) or not isinstance(parent_types, (list, tuple)):
        shown = (parent_types.__name__ if isinstance(parent_types, type)
                 else type(parent_types).__name__)
        raise TypeError(f"{where}: parent_types must be a list of types, such as "
                        f"[{shown}]; got {shown}")
    parents = tuple(parent_types)
    for i, t in enumerate(parents):
        require_variable_type(t, f"{where}: parent_types[{i}]")
    elements = _elements_of(child)
    if isinstance(concentration, numbers.Real) and not is_bool(concentration):
        per = (concentration,) * len(elements)
    else:
        per = _per_element(concentration, child, where)
    for e, c in zip(elements, per):
        if is_bool(c) or not isinstance(c, numbers.Real) or not (
                math.isfinite(float(c)) and float(c) > 0):
            raise ValueError(f"{where}: the concentration of {e!r} must be finite and "
                             f"positive; got {c!r}")
    _, positions = _value_rows(parents)
    combinations = itertools.product(*(list(p) for p in positions))
    rows = []
    for values in combinations:
        if allowed is None:
            permitted = set(range(len(elements)))
        else:
            chosen = list(allowed(*values))
            unknown = [v for v in chosen if v not in elements]
            if unknown:
                raise ValueError(f"{where}: allowed{values!r} gives {_listed(unknown)}, "
                                 f"not values of {child.__name__}")
            permitted = {elements.index(v) for v in chosen}
            if not permitted:
                raise ValueError(f"{where}: allowed{values!r} allows no value, so the "
                                 "row has no distribution")
        rows.append(tuple(float(c) if i in permitted else 0.0 for i, c in enumerate(per)))
    names = ", ".join(t.__name__ for t in parents)
    shown = (_number(concentration) if isinstance(concentration, numbers.Real)
             else repr(concentration))
    label = (f"{child.__name__}.cpt_prior([{names}], {shown}"
             f"{', allowed=' + getattr(allowed, '__name__', 'allowed') if allowed else ''})")
    cls = Probabilities[(child, *parents)]
    prior = DirichletRows(tuple(rows)) if parents else Dirichlet(rows[0])
    return _recorded(Draw(prior), (), cls, label, 0.0, 1.0)


class _TableReader:
    """``E.cpt(t)``: a draw of `E` from the row of the table `t` that the parents'
    values choose, recorded when called with them."""

    def __init__(self, child, table: Probabilities) -> None:
        cls = type(table)
        self._child = child
        self._table = table
        self._operation = _Operation(
            (cls, *cls.parents), (child,),
            Categorical(_patterns_of(child), child.nbits(),
                        cls._row_of() if cls.parents else (), cls._rows()),
            f"{child.__name__}.cpt")

    def __call__(self, *parents):
        definition = _definition(self._operation.label)
        return _single(definition._record(self._operation, (self._table, *parents),
                                          calls_a_definition=False))


def cpt_of(child, table) -> _TableReader:
    """``child.cpt(table)``: a callable drawing `child` from the row of `table` that its
    arguments, the values of the table's parents, choose; `pylea.syntax.enum.Enum.cpt`
    and `pylea.syntax.dpp.Bool.cpt` call this for a table.  Raises `TypeError` for a table
    over another type."""
    if not isinstance(table, Probabilities) or type(table).over is not child:
        raise TypeError(f"{child.__name__}.cpt: the table must be a Probabilities"
                        f"[{child.__name__}, ...]; got a {type(table).__name__}")
    return _TableReader(child, table)


@overload
def exp(x: Real) -> Real: ...
@overload
def exp(x: float) -> float: ...
def exp(x: Real | float) -> Real | float:
    """``e**x``: a number for a number, a recorded operation for a real variable, whose
    range is ``[exp(low), exp(high)]``.

        >>> exp(0.0)
        1.0
    """
    if isinstance(x, Real):
        return _applied(Operation.EXP, x, symbol="exp")
    return math.exp(x)


@overload
def log(x: Real) -> Real: ...
@overload
def log(x: float) -> float: ...
def log(x: Real | float) -> Real | float:
    """The natural logarithm: a number for a number, a recorded operation for a real
    variable, whose range is ``[log(low), log(high)]``.

        >>> log(1.0)
        0.0

    Raises `ValueError` for a variable whose range reaches below 0, or is ``[0, 0]``; a
    value of 0 when the PP is computed raises `ValueError` then.
    """
    if isinstance(x, Real):
        low, high = x.range
        if low < 0 or high <= 0:
            raise ValueError(f"log: the variable must lie within [0, inf) and take a "
                             f"positive value; it has range [{low}, {high}]")
        return _applied(Operation.LOG, x, symbol="log")
    return math.log(x)


@overload
def Phi(x: Real) -> Probability: ...
@overload
def Phi(x: float) -> float: ...
def Phi(x: Real | float) -> Probability | float:
    """The distribution function of the standard normal distribution: a number for a
    number, a recorded operation for a real variable, a `Probability`.

        >>> Phi(0.0)
        0.5
    """
    if isinstance(x, Real):
        result = _applied(Operation.PHI, x, symbol="Phi")
        assert isinstance(result, Probability)
        return result
    return phi(float(x))


@overload
def minimum(x: Real, y: Real | float) -> Real: ...
@overload
def minimum(x: float, y: Real) -> Real: ...
@overload
def minimum(x: float, y: float) -> float: ...
def minimum(x: Real | float, y: Real | float) -> Real | float:
    """The smaller of `x` and `y`: a number for two numbers, a recorded operation where one
    is a real variable.

        >>> minimum(2.0, 3.0)
        2.0
    """
    if isinstance(x, Real) or isinstance(y, Real):
        return _applied(Operation.MIN, x, y, symbol="minimum")
    return min(x, y)


@overload
def maximum(x: Real, y: Real | float) -> Real: ...
@overload
def maximum(x: float, y: Real) -> Real: ...
@overload
def maximum(x: float, y: float) -> float: ...
def maximum(x: Real | float, y: Real | float) -> Real | float:
    """The larger of `x` and `y`: a number for two numbers, a recorded operation where one
    is a real variable.

        >>> maximum(2.0, 3.0)
        3.0
    """
    if isinstance(x, Real) or isinstance(y, Real):
        return _applied(Operation.MAX, x, y, symbol="maximum")
    return max(x, y)


def _compared(relation: str, x, y) -> Bool:
    """The `Bool` that `x` stands in `relation` to `y`, recorded."""
    args = (_operand(x, relation), _operand(y, relation))
    definition = _definition(relation)
    operation = _Operation((Real, Real), (Bool,), Compare(relation), relation)
    return _single(definition._record(operation, args, calls_a_definition=False))


def mapped(f: Callable[..., Any], *args, data_type: type):
    """`f` applied to the values of `args`, recorded as one step of the PP, with a result of
    type `data_type`.

    Each argument is a real variable, a `Probabilities` variable, a number or a discrete
    variable; `f` receives a float for a real argument, a mapping from element to
    probability for a `Probabilities` one, and the value of a discrete one (an element of
    its `Enum`, a `bool`, a bit pattern encoding no value counting as the first value),
    and returns a value of `data_type`: a number for `Real`,
    `Probability` or `Rate`, a mapping from element to probability, or a list in the
    order of the elements, for ``Probabilities[E]``, and a value of the type for a discrete
    type such as `pylea.syntax.dpp.Bool` or an `pylea.syntax.enum.Enum`.  `f` is called
    when the PP is computed, once per value of the arguments; it must be a function of
    them, drawing no randomness of its own.  The rules that eliminate parameters do not
    see through it, so a parameter read through `map` is sampled.

        >>> import math
        >>> from pylea import PP, Bool, Real, flip, Probability
        >>> def logistic(x):
        ...     return 1 / (1 + math.exp(-x))
        >>> @PP
        ... def dies() -> Bool:
        ...     alpha = Real.uniform(-4, 8)
        ...     return flip(alpha.map(logistic, data_type=Probability))
        >>> print(dies)
        @PP
        def dies() -> Bool:
            alpha = Real.uniform(-4, 8)
            w1 = map(logistic, alpha)
            w2 = flip(w1)
            return w2

    The result has the range of `data_type`.  A value it cannot hold raises `ValueError`
    when the PP is computed; a `data_type` that is no variable type raises `TypeError`
    now.
    """
    if not callable(f):
        raise TypeError(f"map: f must be a function; got {type(f).__name__}")
    xs = tuple(x if isinstance(x, (Continuous, Variable)) else _operand(x, "map")
               for x in args)
    # Per argument, the number of wires it takes and how its values become f's argument.
    readers: list[tuple[int, Callable[[Any], Any]]] = []
    takes: list = []
    for x in xs:
        if isinstance(x, Variable):
            decoded = type(x).encoding().decoded()
            first = next(iter(decoded.values()))
            n = type(x).nbits()

            def element(bits, decoded=decoded, first=first, n=n):
                pattern = 0
                for bit in bits:
                    pattern = (pattern << 1) | int(bit)
                return decoded.get(pattern, first)
            readers.append((n, element))
            takes.extend((1,) * n)
        elif isinstance(x, Real):
            readers.append((1, lambda raw: float(raw[0])))
            takes.append(SCALAR)
        elif isinstance(x, Probabilities):
            over = type(x).over
            assert over is not None
            if type(x).parents:
                raise TypeError(f"map: {type(x).__name__} is a table; map a row of it, "
                                "t[(v_1, ..., v_k)]")
            elements = _elements_of(over)
            readers.append((1, lambda raw, elements=elements: dict(
                zip(elements, map(float, raw[0])))))
            takes.append(Simplex(len(elements)))
        else:
            raise TypeError(f"map: an argument must be a variable or a number; got "
                            f"{type(x).__name__}")
    name = getattr(f, "__name__", "f")

    def values(raw) -> list:
        out, at = [], 0
        for width, read in readers:
            out.append(read(raw[at:at + width]))
            at += width
        return out

    if isinstance(data_type, type) and issubclass(data_type, Real):
        low, high = data_type._bounds

        def to_number(*raw) -> float:
            value = f(*values(raw))
            if is_bool(value) or not isinstance(value, numbers.Real) or not (
                    math.isfinite(float(value)) and low <= float(value) <= high):
                raise ValueError(f"map: {name} returned {value!r}, which a "
                                 f"{data_type.__name__} cannot hold")
            return float(value)
        prim = Map(to_number, tuple(takes), (SCALAR,), name)
        return _recorded(prim, xs, data_type, name, low, high)
    if isinstance(data_type, type) and issubclass(data_type, Probabilities):
        if data_type.over is None:
            raise TypeError("map: Probabilities needs its Enum, as Probabilities[E]")
        if data_type.parents:
            raise TypeError(f"map: {data_type.__name__} is a table, which map does not give")
        target = data_type

        def to_point(*raw) -> tuple[float, ...]:
            value = f(*values(raw))
            return _checked_point(value, target.over, f"map: {name} returned {value!r}, "
                                  "which")
        prim = Map(to_point, tuple(takes), (Simplex(target._size()),), name)
        return _recorded(prim, xs, target, name, 0.0, 1.0)
    require_variable_type(data_type, "map: data_type")
    discrete: Any = data_type

    def to_pattern(*raw) -> int:
        value = f(*values(raw))
        try:
            return discrete._pattern(discrete.encoding()(value))
        except (TypeError, ValueError):
            raise ValueError(f"map: {name} returned {value!r}, which "
                             f"{discrete.__name__} cannot hold") from None
    prim = Map(to_pattern, tuple(takes), (1,) * discrete.nbits(), name)
    definition = _definition("map")
    operation = _Operation(tuple(type(x) for x in xs), (discrete,), prim, name)
    return _single(definition._record(operation, xs, calls_a_definition=False))


def selected(selector: Variable, values: list, keys: tuple[str, ...], data_type,
             where: str):
    """The value `selector` chooses among `values`, recorded as one step of the PP, as
    `pylea.syntax.dpp.Bool.match` and `pylea.syntax.enum.Enum.match` write it for
    continuous values: `values` holds one value per bit pattern of the selector's type, in
    order, a pattern that encodes no value holding the first value, and `keys` how a
    listing writes the patterns that encode one.

    The result is of `data_type` where given, and otherwise of the class of the values:
    for real variables and numbers the narrowest of `Probability`, `Rate` and `Real`
    holding all of their ranges, for `Probabilities` variables their one class.  Its range
    is the smallest interval holding the values' ranges.  Raises `TypeError` for values of
    several classes, for a discrete value, and for a `data_type` that is not continuous;
    `ValueError` for a value outside `data_type`.
    """
    if data_type is not None and not (isinstance(data_type, type)
                                      and issubclass(data_type, Continuous)):
        raise TypeError(f"{where}: the values are continuous, so data_type must be a "
                        f"continuous type; got {data_type!r}")
    if any(isinstance(v, Variable) for v in values):
        raise TypeError(f"{where}: the values mix continuous and discrete variables")
    def bounds(v) -> tuple[float, float]:
        if isinstance(v, Real):
            return v.range
        if is_bool(v) or not isinstance(v, numbers.Real):
            raise TypeError(f"{where}: expected a real number or a continuous variable; "
                            f"got {type(v).__name__}")
        return float(v), float(v)

    cls: Any
    if data_type is not None:
        cls = data_type
    elif all(isinstance(v, Real) or not isinstance(v, Continuous) for v in values):
        ranges = [bounds(v) for v in values]
        cls = _class_of(min(r[0] for r in ranges), max(r[1] for r in ranges))
    else:
        classes = list(dict.fromkeys(type(v) for v in values if isinstance(v, Continuous)))
        if len(classes) > 1:
            raise TypeError(f"{where}: the values are of several types, "
                            f"{', '.join(c.__name__ for c in classes)}; give data_type")
        cls = classes[0]
    if issubclass(cls, Probabilities) and cls.over is None:
        raise TypeError(f"{where}: Probabilities needs its Enum, as Probabilities[E]")
    chosen = [cls._accepted(v, f"{where}: a value") for v in values]
    reals = [v for v in chosen if isinstance(v, Real)]
    if reals:
        low = min(v.range[0] for v in reals)
        high = max(v.range[1] for v in reals)
    else:
        low, high = 0.0, 1.0
    prim = Select(type(selector).nbits(), cls._wire_kinds()[0], keys)
    return _recorded(prim, (selector, *chosen), cls, "match", low, high)


class _TermOperation:
    """A term of the program `f` as the operation `pylea.syntax.traced.Traced` records:
    the types of `f`'s inputs, one output of `result`, and `prim` the
    `pylea.pp.ir.Term`; a listing writes it with the name of `f`."""

    def __init__(self, f: Traced, prim: Term, result: type) -> None:
        self._f = f
        self.prim = prim
        self.label = f.name()
        self._result = result

    def input_types(self) -> tuple:
        return self._f.input_types()

    def output_types(self) -> tuple:
        return (self._result,)

    def parameter_names(self) -> tuple[str, ...]:
        return self._f._input_names()

    def name(self) -> str:
        return self.label


def recorded_term(kind: str, f, args: tuple, options: dict):
    """The term `kind` of the program `f` at `args`, recorded in the active definition: a
    `Probability` for ``"prob"``, ``Probabilities[E]`` for ``"probability_mass_function"``
    of a program with the `Enum` output `E`, and a real variable whose range holds the
    output's values for ``"expectation"``.  `pylea.syntax.prob.prob`,
    `pylea.syntax.pmf.probability_mass_function` and
    `pylea.syntax.expectation.expectation` call this when a definition is being traced.

    `options` holds the query options the call was given; any of them set raises
    `TypeError`, since a term has no options.  So does a term inside a DPP, and a program
    that is no DPP or PP, or that has a continuous output; one whose outputs do not suit
    `kind` raises `ValueError`, as the query does.
    """
    from pylea.syntax.method import MAX_OUTPUT_BITS, query_target

    given = sorted(name for name, value in options.items()
                   if value is not None and value is not False)
    if given:
        raise TypeError(f"{kind}: {', '.join(given)} configure(s) a query; inside a "
                        f"definition, {kind} is a term of the program, which takes only "
                        "the program and its arguments")
    definition = active_definition()
    assert definition is not None
    if not definition._accepts(Real):
        raise TypeError(f"{kind}: {definition.name()!r} is a {type(definition).__name__}, and "
                        f"{kind} inside a definition is a term, a continuous variable, which "
                        "exists only in a PP; define it with @PP.")
    query_target(f, kind)
    outputs = f.output_types()
    if any(issubclass(t, Continuous) for t in outputs):
        raise TypeError(f"{kind}: {f.name()!r} has a continuous output; the program of a "
                        "term has discrete outputs")
    if kind == "prob":
        if outputs != (Bool,):
            raise ValueError(f"prob needs a program with one Bool output; {f.name()!r} "
                             f"returns {', '.join(t.__name__ for t in outputs) or 'nothing'}")
        term = lambda slot: Term("prob", slot, (0, 1), (0.0, 1.0))  # noqa: E731
        result, low, high = Probability, 0.0, 1.0
    else:
        if len(outputs) != 1:
            raise ValueError(f"{kind} needs a program with a single output; {f.name()!r} "
                             f"returns {len(outputs)}")
        (output,) = outputs
        if output.nbits() > MAX_OUTPUT_BITS:
            raise ValueError(f"{kind} of {f.name()!r}: its output has {output.nbits()} bits, "
                             f"more than the {MAX_OUTPUT_BITS} a term may have")
        if kind == "probability_mass_function":
            elements = getattr(output, "elements", None)
            if elements is None or len(elements) < 2:
                raise ValueError(f"probability_mass_function needs a program whose output "
                                 f"is an Enum of at least two elements; {f.name()!r} returns "
                                 f"{output.__name__}")
            patterns = tuple(output._pattern(output.encoding()(e)) for e in elements)
            term = lambda slot: Term(kind, slot, patterns)  # noqa: E731
            result, low, high = Probabilities[output], 0.0, 1.0
        else:
            from pylea.syntax.expectation import _declared_values

            decoded = output.encoding().decoded()
            found, declared = _declared_values(decoded, output.__name__)
            pairs = tuple(sorted(zip((int(p) for p in found), (float(v) for v in declared))))
            term = lambda slot: Term(kind, slot, tuple(p for p, _ in pairs),  # noqa: E731
                                     tuple(v for _, v in pairs))
            low, high = min(v for _, v in pairs), max(v for _, v in pairs)
            result = _class_of(low, high)
    out = _single(definition._record_term(f, args, lambda slot: _TermOperation(
        f, term(slot), result)))
    out._narrow(low, high)
    return out


def flip_of(p: Real):
    """The coin flip of probability `p`, a real variable whose range lies within
    ``[0, 1]``; `pylea.syntax.flip.flip` calls this for a continuous argument.  Raises
    `ValueError` for a range outside ``[0, 1]``."""
    from pylea.syntax.dpp import Bool

    low, high = p.range
    if not 0 <= low <= high <= 1:
        raise ValueError(f"flip: the probability must lie within [0, 1]; this variable "
                         f"has range [{low}, {high}]")
    definition = _definition("flip")
    return _single(definition._record(_Operation((Probability,), (Bool,), Flip(), "flip"),
                                      (p,), calls_a_definition=False))


def random_of(element_type, w: Probabilities):
    """The element of `element_type` drawn with the probabilities `w`;
    `pylea.syntax.enum.Enum.random` calls this for a continuous argument.  Raises
    `TypeError` where `w` is over another `Enum`."""
    if type(w).parents:
        raise TypeError(f"{element_type.__name__}.random: {type(w).__name__} is a table, "
                        f"one row per value of its parents; draw from it with "
                        f"{element_type.__name__}.cpt(table)(parents...)")
    if type(w).over is not element_type:
        raise TypeError(f"{element_type.__name__}.random: the probabilities are over "
                        f"{getattr(type(w).over, '__name__', None)}, not "
                        f"{element_type.__name__}")
    patterns = tuple(element_type._pattern(element_type.encoding()(e))
                     for e in element_type.elements)
    definition = _definition(f"{element_type.__name__}.random")
    operation = _Operation((type(w),), (element_type,),
                           Categorical(patterns, element_type.nbits()),
                           f"{element_type.__name__}.random")
    return _single(definition._record(operation, (w,), calls_a_definition=False))

