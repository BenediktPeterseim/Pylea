"""Elimination of parameters: a PP with a discrete interface as a DPP of the same semantics.

Let a parameter be read by coin flips whose probabilities are polynomials of total degree
`m` in its basis function `u`: the parameter itself for a Beta prior and for each stick of
a Dirichlet prior, the probability ``u = 1 - exp(-t0 lam)`` of a failure within a time
`t0` for a Gamma rate.  Given the parameter the coin flips are independent, so the
semantics is a polynomial of degree `m` in `u`, integrated against the law of `u`, and
depends on that law only through its first `m` moments.  Three rules replace parameters
by discrete variables with these moments, each preserving the semantics:

1. A parameter of degree 1 is replaced by the mean of `u`, the Gauss rule of one point.
2. A coin flip of ``u`` or ``1 - u`` (Beta, stick), or of the survival ``exp(-t lam)`` of a
   Gamma rate, whose result observations fix, is removed, and the prior updated:
   ``Beta(a, b)`` to ``Beta(a + 1, b)`` or ``Beta(a, b + 1)``, ``Gamma(shape, rate)`` to
   ``Gamma(shape, rate + t)``.  The normalising constant, the probability of the
   observation under the prior, is kept as an observation of constant weight.  A
   categorical draw observed to equal one element updates its sticks likewise.
3. A parameter of degree `m` is replaced by its Gauss rule of ``ceil((m + 1) / 2)`` points
   (`pylea.pp.gauss`): an index drawn with the weights, read by every coin flip that read
   the parameter, as a table over the index.

Rule 1 is rule 3 with one point.  The degree counts every coin flip reading the parameter
in every call, as if every call of a PP were spliced in, and so does the analysis behind
the rules; the result keeps the calls, one DPP body per call, and interning merges the
bodies of calls in equal contexts, so that a PP of systems and trains gives a DPP of the
same systems and trains.

**What fixes a coin flip's result for rule 2.**  Each call is analysed for what its caller
knows about it: the constant bits of its inputs, and for each output whether the caller
observes it to a value, reads it, or ignores it (`pylea.pp.partial`).  Within the call,
observations, those the caller makes of its outputs included, fix (*pin*) results: one or
several coin flips observed together, as in ``observe(a & b)``, or through a `match` whose
selector they fix.  A pinned result is its value for every other step reading it, and a
step whose results nothing reads, such as a draw in a branch a known selector does not
choose, is dropped.  A record of `pylea.syntax.given` is such a call, repeated as often as
the record occurs: its updates are counted as often.

**Updates per choice.**  Where the observations reach a coin flip through a variable drawn
with numbers that no parameter reaches, as a variable choosing which table a draw reads,
rule 2 applies for each value of that *choosing variable*: the parameter's updates, its
Gauss rule and its factor become tables over the choice, and the factors give the exact
marginal likelihood of each structure.  This needs the choosing variable where the
parameter is drawn; otherwise the coin flips stay, and rule 3 gives the same answer at a
higher cost.

**Which coin flips are covered.**  A coin flip's probability is computed exactly, in
rational arithmetic, as a polynomial in the basis functions of the parameters it reads;
it is covered where the polynomial and its complement have non-negative coefficients in
the Bernstein basis.  Every multilinear expression with values in ``[0, 1]`` is, such as
``p``, ``1 - p``, ``p * q`` and ``1 - exp(-24 * lam)``.  The semantics is then a
combination with non-negative coefficients of the Bernstein moments the Gauss rules
reproduce, so the error of a rule bounds the error it adds to every answer, and every
table entry is a sum of positive terms.  A coin flip that is not covered, such as one of
``exp(-p)`` for a Beta parameter `p`, or of ``(2 * p - 1)**2``, makes elimination raise
`pylea.compile.lower.ExactInferenceInfeasible`, naming the parameter.

A uniform prior on an interval within ``[0, 1]`` is ``low + (high - low) v`` with ``v ~
Beta(1, 1)``.  The rules do not see through a comparison, `map`, `log`, `Phi`, `minimum`,
`maximum` or a division by a parameter, nor through a normal or lognormal prior: a
parameter read through one of them makes elimination raise likewise.  Where their
arguments are numbers, their values are computed instead.

The analysis behind the rules also serves the two engines that sample: the batched
evaluation (`pylea.pp.batched`) samples the parameters it does not cover and computes the
rest by the rules, and particles (`pylea.pp.particles`) sample every parameter, from its
prior as rule 2 updated it, with a selection (`pylea.pp.selections`) a value the rules do
not see through rather than a refusal.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np

from pylea.compile.lower import ExactInferenceInfeasible
from pylea.pp.fragment import BatchedEvaluationInfeasible
from pylea.ir.body import Body, BodyBuilder, Op
from pylea.ir.prim import Prim, Tag
from pylea.ir.program import Program, discardable, intern
from pylea.pp import gauss
from pylea.pp.partial import READ, UNREAD, DppTables, Facts, facts
from pylea.pp.ir import (Apply, Categorical, Compare, Component, Constant, Draw, Flip, Given,
                         Map, Operation, PPBody, PPProgram, Row, Scalar, Select, Simplex,
                         Term, kinds_of)
from pylea.pp.priors import Beta, Dirichlet, DirichletRows, Gamma, Uniform


# -- parameters and the values of continuous wires --------------------------------------

class Param:
    """One drawn parameter in one call: a Beta parameter, a Dirichlet stick or the
    ``Beta(1, 1)`` variable of a uniform prior (`kind` ``"beta"``, `prior` ``(a, b)``), a
    Gamma rate (``"gamma"``, ``(shape, rate)``), or a draw from a prior without a Gauss rule
    (``"sampled"``, the prior itself); or an argument of a term, given per sample
    (``"argument"``, no prior).  It carries the degree its readers add up to, the times at
    which a rate is read, the updates of rule 2, and whether the batched evaluation samples
    it.  A Beta parameter whose updates depend on choosing variables (`Choice`) has a rule
    and a factor for each of their patterns; its index is then the choices' wires and the
    index of the rule chosen, so that every reader reads both."""

    __slots__ = ("index", "kind", "prior", "where", "degree", "times", "observed_true",
                 "observed_false", "survived", "rule", "base", "log_factor", "sampled",
                 "count", "instance", "choices", "conditional", "by_choice",
                 "log_factors_by")

    def __init__(self, index: int, kind: str, prior, where: str):
        self.index = index
        self.kind = kind
        self.prior = prior
        self.where = where
        self.degree = 0
        self.times: set[Fraction] = set()
        self.observed_true = 0
        self.observed_false = 0
        self.survived = Fraction(0)
        self.rule: gauss.Rule | None = None
        self.base = Fraction(1)
        # The logarithm of the probability of its observations absorbed by rule 2.
        self.log_factor = 0.0
        # Whether the batched evaluation samples it rather than giving it a Gauss rule.
        self.sampled = kind in ("sampled", "argument")
        # How many times the call drawing it is repeated, as records of `given` are.
        self.count = 1
        # The call drawing it.
        self.instance: _Instance | None = None
        # The choosing variables its updates depend on, in order; each update made for a
        # pattern of some of them, with the counts of true and false it adds; and the rule
        # and the logarithm of the factor of each pattern of all of them.
        self.choices: list[Choice] = []
        self.conditional: list[tuple[dict[Choice, int], int, int]] = []
        self.by_choice: list[gauss.Rule] | None = None
        self.log_factors_by: list[float] = []

    @property
    def points(self) -> int:
        """The number of patterns of its index read: the points of its rule, or every
        pattern of its choices and its rules' indices."""
        if self.by_choice is not None:
            return 1 << self.index_bits
        assert self.rule is not None
        return len(self.rule.points)

    @property
    def index_bits(self) -> int:
        """The number of one-bit wires of the index of its rule, 0 for one point; with
        choices, theirs first."""
        if self.by_choice is not None:
            widest = max(len(r.points) for r in self.by_choice)
            return len(self.choices) + (widest - 1).bit_length()
        return (self.points - 1).bit_length()


class Choice:
    """A bit of a choosing variable: a wire of a call holding a value drawn with numbers,
    which no parameter reaches, followed through the calls it is passed to by identity."""

    __slots__ = ("instance", "wire")

    def __init__(self, instance: _Instance, wire: int):
        self.instance = instance
        self.wire = wire

    @property
    def once(self) -> bool:
        """Whether its call stands for one call only, so that the batched evaluation can
        draw it once per sample: not a call that calls with a discrete interface share,
        nor in a record that occurs several times."""
        return not self.instance.shared and self.instance.count == 1


# An atom is a basis of the polynomials: (param, None) for a Beta parameter or a stick,
# (param, t) for exp(-t lam) of a Gamma rate.
type Atom = tuple[Param, Fraction | None]
type Monomial = tuple[tuple[Atom, int], ...]


def _key(atom: Atom) -> tuple[int, Fraction]:
    return atom[0].index, atom[1] if atom[1] is not None else Fraction(-1)


class Poly:
    """A polynomial with rational coefficients in atoms."""

    __slots__ = ("terms",)

    def __init__(self, terms: dict[Monomial, Fraction]):
        self.terms = {m: c for m, c in terms.items() if c != 0}

    @staticmethod
    def const(value) -> Poly:
        return Poly({(): Fraction(value)})

    @staticmethod
    def atom(atom: Atom) -> Poly:
        return Poly({((atom, 1),): Fraction(1)})

    def constant(self) -> Fraction | None:
        """The value of a constant polynomial, `None` for any other."""
        if not self.terms:
            return Fraction(0)
        if set(self.terms) == {()}:
            return self.terms[()]
        return None

    def __add__(self, other: Poly) -> Poly:
        terms = dict(self.terms)
        for m, c in other.terms.items():
            terms[m] = terms.get(m, Fraction(0)) + c
        return Poly(terms)

    def scaled(self, factor: Fraction) -> Poly:
        return Poly({m: c * factor for m, c in self.terms.items()})

    def __mul__(self, other: Poly) -> Poly:
        terms: dict[Monomial, Fraction] = {}
        for (m1, c1), (m2, c2) in itertools.product(self.terms.items(), other.terms.items()):
            powers: dict[Atom, int] = dict(m1)
            for atom, e in m2:
                powers[atom] = powers.get(atom, 0) + e
            m = tuple(sorted(powers.items(), key=lambda item: _key(item[0])))
            terms[m] = terms.get(m, Fraction(0)) + c1 * c2
        return Poly(terms)

    def params(self) -> list[Param]:
        """The parameters it reads, in the order of their indices."""
        found = {atom[0] for m in self.terms for atom, _ in m}
        return sorted(found, key=lambda p: p.index)


class Linear:
    """A constant plus a linear combination of Gamma rates, which `exp` turns into atoms."""

    __slots__ = ("constant", "coefficients")

    def __init__(self, constant: Fraction, coefficients: dict[Param, Fraction]):
        self.constant = constant
        self.coefficients = {p: c for p, c in coefficients.items() if c != 0}


class Point:
    """A point of a simplex: the stick parameters of a Dirichlet draw over the elements
    `support`, every other component being 0, or a constant."""

    __slots__ = ("sticks", "value", "support")

    def __init__(self, sticks: tuple[Param, ...] = (), value: tuple[Fraction, ...] = (),
                 support: tuple[int, ...] | None = None):
        self.sticks = sticks
        self.value = value
        self.support: tuple[int, ...] = (
            support if support is not None
            else tuple(range(len(sticks) + 1)) if sticks else ())


class Table:
    """A table of points of a simplex, one per row, as a table draw gives."""

    __slots__ = ("points",)

    def __init__(self, points: tuple[Point, ...]):
        self.points = points

    def sticks(self) -> list[Param]:
        """The stick parameters of every row, in the order of the rows."""
        return [p for point in self.points for p in point.sticks]


class Opaque:
    """A value the rules do not see through, with the reason and the parameters it read."""

    __slots__ = ("reason", "params")

    def __init__(self, reason: str, read=()):
        self.reason = reason
        read = list(read)
        found = dict.fromkeys(_params_of(read))
        for v in read:
            if isinstance(v, Opaque):
                found.update(dict.fromkeys(v.params))
        self.params: list[Param] = list(found)


type Value = Poly | Linear | Point | Table | Opaque


def _sticks_read(v: Point | Table, rows: list[int] | None = None) -> list[Param]:
    """The stick parameters a categorical draw reading `v` reads: those of the point, or
    of the rows `rows` of the table, every row where `rows` is `None`."""
    if isinstance(v, Point):
        return list(v.sticks)
    if rows is None:
        return v.sticks()
    return [p for r in rows for p in v.points[r].sticks]


def _rows_chosen(callee: Categorical, known: tuple[int | None, ...]) -> list[int]:
    """The row of the table that each pattern of the parents' bits not known chooses,
    with the known bits `known` (`None` where not known), in the order of the patterns."""
    unknown = [i for i, b in enumerate(known) if b is None]
    n = len(known)
    base = sum(b << (n - 1 - i) for i, b in enumerate(known) if b is not None)
    rows = []
    for assignment in range(1 << len(unknown)):
        pattern = base
        for k, i in enumerate(unknown):
            pattern |= ((assignment >> (len(unknown) - 1 - k)) & 1) << (n - 1 - i)
        rows.append(callee.row_of[pattern])
    return rows


def _constant_point(value) -> Point | Table:
    """The constant `value` of a simplex, a tuple of numbers, or of a table, a tuple of
    such points."""
    if value and isinstance(value[0], tuple):
        return Table(tuple(Point(value=tuple(Fraction(v) for v in row)) for row in value))
    return Point(value=tuple(Fraction(v) for v in value))


def _as_poly(v: Value) -> Poly | Opaque:
    if isinstance(v, Poly):
        return v
    if isinstance(v, Linear) and not v.coefficients:
        return Poly.const(v.constant)
    if isinstance(v, Opaque):
        return v
    return Opaque("a rate itself, rather than exp of a negative multiple of it", [v])


def _as_linear(v: Value) -> Linear | None:
    if isinstance(v, Linear):
        return v
    if isinstance(v, Poly) and v.constant() is not None:
        return Linear(v.constant() or Fraction(0), {})
    return None


def _applied(operation: Operation, args: list[Value]) -> Value:
    """The value of `operation` of `args`; opaque where one of them is, reading the
    parameters of all of them."""
    for a in args:
        if isinstance(a, Opaque):
            return Opaque(a.reason, args)
    if operation is Operation.EXP:
        (x,) = args
        linear = _as_linear(x)
        if linear is None:
            return Opaque("exp of a parameter that is not a rate", [x])
        if any(c > 0 for c in linear.coefficients.values()):
            return Opaque("exp of a positive multiple of a rate", [x])
        result = Poly.const(1)
        for p, c in linear.coefficients.items():
            result = result * Poly.atom((p, -c))
        if linear.constant != 0:
            # exp of a constant is not rational; it scales by a float made exact.
            result = result.scaled(Fraction(math.exp(linear.constant)))
        return result
    if operation in (Operation.LOG, Operation.PHI, Operation.MIN, Operation.MAX):
        numbers = [_number_of(a) for a in args]
        if any(x is None for x in numbers):
            return Opaque(f"{operation.value[0]} of a parameter", args)
        return Poly.const(Fraction(operation.evaluate(*(float(x) for x in numbers
                                                         if x is not None))))
    if operation is Operation.NEG:
        (x,) = args
        if isinstance(x, Linear):
            return Linear(-x.constant, {p: -c for p, c in x.coefficients.items()})
        poly = _as_poly(x)
        return poly.scaled(Fraction(-1)) if isinstance(poly, Poly) else poly
    a, b = args
    if operation in (Operation.ADD, Operation.SUB):
        sign = Fraction(1) if operation is Operation.ADD else Fraction(-1)
        if isinstance(a, Linear) or isinstance(b, Linear):
            la, lb = _as_linear(a), _as_linear(b)
            if la is None or lb is None:
                return Opaque("a rate added to a parameter that is not a rate", [a, b])
            coefficients = dict(la.coefficients)
            for p, c in lb.coefficients.items():
                coefficients[p] = coefficients.get(p, Fraction(0)) + sign * c
            return Linear(la.constant + sign * lb.constant, coefficients)
        pa, pb = _as_poly(a), _as_poly(b)
        assert isinstance(pa, Poly) and isinstance(pb, Poly)
        return pa + pb.scaled(sign)
    if operation is Operation.MUL:
        if isinstance(a, Linear) or isinstance(b, Linear):
            linear, other = (a, b) if isinstance(a, Linear) else (b, a)
            assert isinstance(linear, Linear)
            factor = _as_poly(other)
            c = factor.constant() if isinstance(factor, Poly) else None
            if c is None:
                return Opaque("a rate times a parameter", [a, b])
            return Linear(linear.constant * c, {p: k * c for p, k in
                                                  linear.coefficients.items()})
        pa, pb = _as_poly(a), _as_poly(b)
        assert isinstance(pa, Poly) and isinstance(pb, Poly)
        return pa * pb
    assert operation is Operation.DIV
    divisor = _as_poly(b)
    c = divisor.constant() if isinstance(divisor, Poly) else None
    if c is None or c == 0:
        return Opaque("division by a parameter", [a, b])
    return _applied(Operation.MUL, [a, Poly.const(1 / c)])


def _number_of(v: Value) -> Fraction | None:
    """`v` as a number where it is one, a constant rather than a function of parameters."""
    if isinstance(v, Poly):
        return v.constant()
    if isinstance(v, Linear) and not v.coefficients:
        return v.constant
    return None


def _raw(v: Value) -> float | tuple | None:
    """`v` as `pylea.pp.ir.Map` takes it, a float or a tuple of floats, or a tuple of such
    tuples for a table, where it is a constant."""
    if isinstance(v, Point):
        return tuple(float(x) for x in v.value) if not v.sticks else None
    if isinstance(v, Table):
        return (None if v.sticks() else
                tuple(tuple(float(x) for x in point.value) for point in v.points))
    number = _number_of(v)
    return None if number is None else float(number)


def _component(point: Point, index: int) -> Poly:
    """Component `index` of `point`: for the element at position `k` of its support,
    ``V_k (1 - V_0) ... (1 - V_{k - 1})`` for sticks ``V``, the last stick being 1; 0 for
    an element outside the support."""
    if not point.sticks:
        return Poly.const(point.value[index])
    if index not in point.support:
        return Poly.const(0)
    position = point.support.index(index)
    result = Poly.const(1)
    for k in range(position):
        result = result * (Poly.const(1) + Poly.atom((point.sticks[k], None)).scaled(
            Fraction(-1)))
    if position < len(point.sticks):
        result = result * Poly.atom((point.sticks[position], None))
    return result


# -- Bernstein forms ---------------------------------------------------------------------

class Form:
    """A probability as a Bernstein form in the basis functions of `params`: ``sum_J
    b[J] prod_l C(d_l, J_l) u_l**J_l (1 - u_l)**(d_l - J_l)``, with the coefficients `b`
    exact, keyed by `J`."""

    __slots__ = ("params", "degrees", "coefficients")

    def __init__(self, params: list[Param], degrees: list[int],
                 coefficients: dict[tuple[int, ...], Fraction]):
        self.params = params
        self.degrees = degrees
        self.coefficients = coefficients

    def covered(self) -> bool:
        """Whether every coefficient lies in ``[0, 1]``, so that the form and its
        complement are sums of non-negative terms."""
        return all(0 <= b <= 1 for b in self.coefficients.values())

    def at(self, points: list[tuple[float, float]]) -> tuple[float, float]:
        """The probability and its complement with each ``u_l`` and ``1 - u_l`` given."""
        true = false = 0.0
        for J, b in self.coefficients.items():
            basis = 1.0
            for (u, c), d, j in zip(points, self.degrees, J):
                basis *= math.comb(d, j) * u ** j * c ** (d - j)
            true += float(b) * basis
            false += float(1 - b) * basis
        return true, false


def _form(poly: Poly) -> Form:
    """`poly` as a Bernstein form in the basis functions of its parameters.  A Gamma
    atom ``exp(-t lam)`` is ``(1 - u)**(t / t0)`` with ``u = 1 - exp(-t0 lam)``."""
    params = poly.params()
    position = {p: i for i, p in enumerate(params)}
    # The polynomial in the u's, keyed by exponents.
    in_u: dict[tuple[int, ...], Fraction] = {}
    for monomial, coefficient in poly.terms.items():
        factors: list[dict[tuple[int, ...], Fraction]] = [{(0,) * len(params): coefficient}]
        for (param, t), e in monomial:
            i = position[param]
            if t is None:
                exps = [0] * len(params)
                exps[i] = e
                factors.append({tuple(exps): Fraction(1)})
            else:
                r = t / param.base * e
                assert r.denominator == 1
                # (1 - u)**r expanded.
                expanded: dict[tuple[int, ...], Fraction] = {}
                for k in range(int(r) + 1):
                    exps = [0] * len(params)
                    exps[i] = k
                    expanded[tuple(exps)] = Fraction((-1) ** k * math.comb(int(r), k))
                factors.append(expanded)
        product: dict[tuple[int, ...], Fraction] = {(0,) * len(params): Fraction(1)}
        for factor in factors:
            new: dict[tuple[int, ...], Fraction] = {}
            for (e1, c1), (e2, c2) in itertools.product(product.items(), factor.items()):
                e = tuple(x + y for x, y in zip(e1, e2))
                new[e] = new.get(e, Fraction(0)) + c1 * c2
            product = new
        for e, c in product.items():
            in_u[e] = in_u.get(e, Fraction(0)) + c
    in_u = {e: c for e, c in in_u.items() if c != 0}
    degrees = [max((e[i] for e in in_u), default=0) for i in range(len(params))]
    coefficients: dict[tuple[int, ...], Fraction] = {}
    for J in itertools.product(*(range(d + 1) for d in degrees)):
        b = Fraction(0)
        for e, c in in_u.items():
            if all(i <= j for i, j in zip(e, J)):
                term = c
                for i, j, d in zip(e, J, degrees):
                    term *= Fraction(math.comb(j, i), math.comb(d, i))
                b += term
        coefficients[J] = b
    return Form(params, degrees, coefficients)


# -- the passes --------------------------------------------------------------------------

class _Instance:
    """What the analysis found in one call of a PP body: the value of each continuous
    wire, the parameters of each draw, the form of each coin flip, the point of each
    categorical draw, and the ops rule 2 removes."""

    __slots__ = ("body", "values", "draws", "flips", "forms", "categoricals", "rows", "reading",
                 "removed", "calls", "log_factors", "constants", "zero", "data", "terms",
                 "known", "contexts", "facts", "call_contexts", "moved", "absorbed",
                 "accounted", "weighty", "count", "given", "choice_of", "choice_factors",
                 "shared", "sampled_choices", "nested", "merged", "zero_where")

    def __init__(self, body: int):
        self.body = body
        self.values: dict[int, Value] = {}
        self.draws: dict[int, tuple[Param, ...]] = {}
        self.flips: dict[int, Poly] = {}
        self.forms: dict[int, Form] = {}
        self.categoricals: dict[int, Point | Table] = {}
        # The row each categorical draw from a table reads where its parents are known,
        # and the bits known of the parents of one that reads several rows.
        self.rows: dict[int, int] = {}
        self.reading: dict[int, tuple[int | None, ...]] = {}
        # The bit pattern and width of each comparison and map into discrete wires whose
        # arguments are constants.
        self.constants: dict[int, tuple[int, int]] = {}
        # Whether a term here has a program of total probability 0 at its arguments, which
        # gives every run through it weight 0.
        self.zero = False
        # For the batched evaluation: the ops computed per sample, which turn values the
        # rules do not see through, or sampled parameters, into discrete ones, each with
        # the value it reads; and the terms whose arguments are not numbers, each with
        # the analysis of its program.
        self.data: dict[int, Value] = {}
        # The constant bit each discrete input is known to hold, or None.
        self.known: tuple[int | None, ...] = ()
        self.terms: dict[int, tuple[Term, _Eliminator, _Instance]] = {}
        # For the batched evaluation: the terms of `terms` whose programs draw parameters
        # that are sampled, which each sample estimates by sampling them (nested).
        self.nested: set[int] = set()
        # For the batched evaluation: the groups of `pylea.pp.selections` lowered as one
        # data table, by the position of their first copy.
        self.merged: dict = {}
        # The terms at numbers whose programs have total probability 0 there and that are
        # copies of a term read through a selection (`pylea.pp.selections.Rewritten`): by
        # op position, the selector bits and the pattern where the run has weight 0.
        self.zero_where: dict[int, tuple[tuple[int, ...], int]] = {}
        self.removed: set[int] = set()
        self.calls: dict[int, _Instance] = {}
        # The logarithms of the constants of the observations rule 2 removed here.
        self.log_factors: list[float] = []
        # What the caller knows of each output: read, not read, or observed to a bit.
        self.contexts: tuple[int | None, ...] = ()
        # The known bits, effective arguments and pins of the discrete steps.
        self.facts: Facts = Facts()
        # The contexts each call of a PP body here is analysed with.
        self.call_contexts: dict[int, tuple[int | None, ...]] = {}
        # The cones passed into the calls whose results they observe, by index.
        self.moved: set[int] = set()
        # The steps whose pinned results rule 2 absorbed.
        self.absorbed: set[int] = set()
        # The outputs whose observation by the caller a removed or passed-on cone's
        # weight includes, so that the lowering does not make it again.
        self.accounted: set[int] = set()
        # Whether the lowered call carries weight: an observation, a factor, or a call
        # that does.
        self.weighty = False
        # How many times this call is repeated, as a record of `given` is, times the count
        # of its caller; 1 for a call with a discrete interface, which calls share.
        self.count = 1
        # For each `Given` here, each distinct record's call with its count; `None` for a
        # record of a DPP.
        self.given: dict[int, list[tuple[_Instance | None, int]]] = {}
        # The choosing variable's bit each wire holding one holds.
        self.choice_of: dict[int, Choice] = {}
        # The factors of cones rule 2 absorbed per pattern of the choosing wires they
        # read: the wires and the logarithm of the factor at each pattern.
        self.choice_factors: list[tuple[tuple[int, ...], list[float]]] = []
        # Whether calls with a discrete interface share this analysis.
        self.shared = False
        # For the batched evaluation: the draws of choosing variables drawn per sample from
        # their posterior, which become data tables over the sample index.
        self.sampled_choices: set[int] = set()


class _Eliminator:
    """Elimination of one PP program; `describe` says, for a body and an op position, what
    a message calls the draw there."""

    def __init__(self, program: PPProgram, describe: Callable[[int, int], str],
                 sampling: bool = False, selections: bool = False):
        self.program = program
        self.describe = describe
        # Whether the analysis is that of the batched evaluation, in which what the rules
        # do not cover is sampled rather than refused.
        self.sampling = sampling
        # Whether a continuous value computed from a discrete variable, a selection, is a
        # value the rules do not see through, as for particles (`pylea.pp.particles`),
        # which compute it per particle; otherwise it is refused, the rewrite of
        # selections (`pylea.pp.selections`) having removed every one it spells out.
        self.selections = selections
        # The groups of steps read through selections, by body, and the guards of the copies
        # of terms read through them (`pylea.pp.selections.Rewritten`).
        self.groups: dict = {}
        self.guards: dict = {}
        self._changed = False
        self._analysed_root = False
        self.params: list[Param] = []
        # The analysis of each PP body called with no continuous input and returning no
        # continuous output: it depends on the body alone, so every such call shares it.
        self._closed: dict[tuple, tuple[_Instance, list[Value | None]]] = {}
        # The DPP bodies as a table of their own, for the observation cones.
        self.dpp_index = {i: k for k, i in enumerate(
            i for i, b in enumerate(program.bodies) if isinstance(b, Body))}
        self.dpp_table = tuple(b.with_callees(self.dpp_index.__getitem__)
                               for b in program.bodies if isinstance(b, Body))
        # Whether each DPP body, by its index in the program, has columns summing to 1.
        whole: dict[int, bool] = {}
        for k in range(len(self.dpp_table)):
            if k not in whole:
                whole.update(discardable(Program(self.dpp_table, k)))
        self._dpp_discardable = {i: whole[k] for i, k in self.dpp_index.items()}
        # The value of each term at numbers computed so far.
        self._terms: dict[tuple, float | tuple[float, ...] | None] = {}
        # The matrices of the DPP bodies the cones of the discrete pass call.
        self._dpp_tables = DppTables(program)

    # pass 1 -----------------------------------------------------------------------------

    def analyse(self, index: int, inputs: list[Value | None],
                input_bits: list[int | None] | None = None,
                contexts: tuple[int | None, ...] | None = None, count: int = 1,
                choices: list[Choice | None] | None = None
                ) -> tuple[_Instance, list[Value | None]]:
        """The analysis of a call of body `index` with the values `inputs` of its
        continuous inputs, the bits `input_bits` its caller knows its discrete inputs to
        hold, and the `contexts` of its outputs (`pylea.pp.partial`), and the values of its
        continuous outputs.  `count` is the number of times the call is repeated, its
        caller's count included, and `choices` the choosing variable each discrete input
        holds, where it holds one.  A call with a discrete interface is analysed once for
        each distinct body, known bits and contexts, and counts once: its parameters are
        its own, and so are the choices it reads."""
        body = self.program.bodies[index]
        assert isinstance(body, PPBody)
        kinds = kinds_of(body)
        closed = all(isinstance(kinds[w], int) for w in body.inputs + body.outputs)
        known = tuple(input_bits or [None] * len(body.inputs))
        contexts = tuple(contexts) if contexts is not None else (READ,) * len(body.outputs)
        key = (index, known, contexts)
        if closed and key in self._closed:
            return self._closed[key]
        instance = _Instance(index)
        instance.known = known
        instance.contexts = contexts
        instance.count = 1 if closed else count
        # The main body is called once, whatever its interface.
        instance.shared = closed and self._analysed_root
        self._analysed_root = True
        if not closed and choices:
            instance.choice_of = {w: c for w, c in zip(body.inputs, choices) if c is not None}
        for j, op in enumerate(body.ops):
            callee = op.callee
            if (isinstance(callee, Prim) and callee.in_bits == 0 and callee.tag is not Tag.CONST
                    and not callee.is_deterministic):
                instance.choice_of.update((w, Choice(instance, w)) for w in op.outs)
        values: dict[int, Value | None] = dict(zip(body.inputs, inputs))
        numbers = {w: raw for w in body.inputs if values.get(w) is not None
                   and (raw := _raw(values[w])) is not None}  # type: ignore[arg-type]
        found = instance.facts = facts(self.program, index, known, contexts,
                                       self._dpp_tables, numbers,
                                       frozenset(instance.choice_of))
        self._contexts_of_calls(instance, body)
        # The bits each step knows: those of the discrete steps, and those comparisons and
        # maps of numbers give.
        bits: dict[int, int] = {}

        def seen(j: int, w: int) -> int | None:
            found_bit = found.seen(j, w)
            return found_bit if found_bit is not None else bits.get(w)

        for j, op in enumerate(body.ops):
            callee = op.callee
            if isinstance(callee, Prim) and callee.tag is Tag.CONST:
                value, n = callee.params
                bits.update((w, (value >> (n - 1 - i)) & 1) for i, w in enumerate(op.outs))
            elif isinstance(callee, Term):
                values[op.outs[0]] = self._term(callee, op.args, values,
                                                {w: b for w in op.args
                                                 if (b := seen(j, w)) is not None},
                                                index, j, instance)
            elif isinstance(callee, int):
                callee_body = self.program.bodies[callee]
                if isinstance(callee_body, PPBody):
                    inner, outs = self.analyse(callee, [values.get(w) for w in op.args],
                                               [seen(j, w) for w in op.args],
                                               instance.call_contexts[j], instance.count,
                                               [instance.choice_of.get(w) for w in op.args])
                    instance.calls[j] = inner
                    values.update(zip(op.outs, outs))
                    # A choosing variable the call returns, unless calls share its analysis
                    # and so each draws a variable of its own under one name.
                    if not inner.shared:
                        instance.choice_of.update(
                            (w, inner.choice_of[v]) for w, v in zip(op.outs, callee_body.outputs)
                            if v in inner.choice_of)
            elif isinstance(callee, Given):
                self._given(callee, op.args, values, seen, j, instance)
            elif isinstance(callee, Draw):
                values[op.outs[0]] = self._drawn(callee, index, j, instance)
                for param in instance.draws.get(j, ()):
                    param.instance = instance
            elif isinstance(callee, Constant):
                value = callee.value
                values[op.outs[0]] = (_constant_point(value) if isinstance(value, tuple)
                                      else Poly.const(value))
            elif isinstance(callee, Apply):
                args = [v for v in (values[w] for w in op.args) if v is not None]
                assert len(args) == len(op.args)            # continuous wires have values
                try:
                    values[op.outs[0]] = _applied(callee.operation, args)
                except ValueError as exc:
                    raise ValueError(f"{self.describe(index, j)}: {exc}") from None
            elif isinstance(callee, Compare):
                x, y = (values[w] for w in op.args)
                assert x is not None and y is not None      # continuous wires have values
                a, b = _number_of(x), _number_of(y)
                if a is None or b is None:
                    self._opaque_reader(Opaque("a comparison", [x, y]), index, j, instance)
                else:
                    instance.constants[j] = (int(callee.evaluate(float(a), float(b))), 1)
                    bits[op.outs[0]] = instance.constants[j][0]
            elif (isinstance(callee, Select) or isinstance(callee, Map) and any(
                    isinstance(k, int) for k in callee.takes)) and not self.selections:
                self._discrete_dependence(index, j)
            elif isinstance(callee, Select):
                values[op.outs[0]] = Opaque("a selection", [
                    v for v in (values.get(w) for w in op.args) if v is not None])
            elif isinstance(callee, Map):
                args = [values.get(w) for w in op.args]
                raws = [_raw(v) for v in args if v is not None]
                if len(raws) < len(args) or any(r is None for r in raws):
                    opaque = Opaque(f"map({callee.label})", args)
                    if isinstance(callee.gives[0], int):
                        self._opaque_reader(opaque, index, j, instance)
                    else:
                        values[op.outs[0]] = opaque
                    continue
                try:
                    result = callee.function(*raws)
                except ValueError as exc:
                    raise ValueError(f"{self.describe(index, j)}: {exc}") from None
                kind = callee.gives[0]
                if isinstance(kind, int):
                    assert isinstance(result, int)
                    instance.constants[j] = (result, len(callee.gives))
                    n = len(callee.gives)
                    bits.update((w, (result >> (n - 1 - i)) & 1)
                                for i, w in enumerate(op.outs))
                elif isinstance(kind, Simplex):
                    assert isinstance(result, tuple)
                    values[op.outs[0]] = Point(value=tuple(Fraction(v) for v in result))
                else:
                    assert isinstance(result, float)
                    values[op.outs[0]] = Poly.const(Fraction(result))
            elif isinstance(callee, Component):
                point = values[op.args[0]]
                if isinstance(point, Opaque):
                    values[op.outs[0]] = Opaque(point.reason, [point])
                else:
                    assert isinstance(point, Point)
                    values[op.outs[0]] = _component(point, callee.index)
            elif isinstance(callee, Row):
                table = values[op.args[0]]
                if isinstance(table, Opaque):
                    values[op.outs[0]] = Opaque(table.reason, [table])
                else:
                    assert isinstance(table, Table)
                    values[op.outs[0]] = table.points[callee.index]
            elif isinstance(callee, Flip):
                poly = self._covered(values[op.args[0]], index, j, instance)
                if poly is not None:
                    instance.flips[j] = poly
            elif isinstance(callee, Categorical):
                point = values[op.args[0]]
                if callee.row_of:
                    # The rows the parents' known bits leave; one is the row it reads.
                    known_bits = tuple(seen(j, w) for w in op.args[1:])
                    chosen = set(_rows_chosen(callee, known_bits))
                    if len(chosen) == 1:
                        instance.rows[j] = chosen.pop()
                    else:
                        instance.reading[j] = known_bits
                if isinstance(point, Opaque):
                    self._opaque_reader(point, index, j, instance)
                elif isinstance(point, Table) and j in instance.rows:
                    instance.categoricals[j] = point.points[instance.rows[j]]
                else:
                    assert isinstance(point, (Point, Table))
                    instance.categoricals[j] = point
        # An observation of an output whose bit the call knows, such as an input it
        # returns, is a factor 1 or 0.
        for w, context in zip(body.outputs, contexts):
            bit = found.bits.get(w, bits.get(w))
            if context is not READ and context is not UNREAD and bit is not None:
                instance.accounted.add(w)
                if bit != context:
                    instance.zero = True
        instance.values = {w: v for w, v in values.items() if v is not None}
        result = instance, [values.get(w) for w in body.outputs]
        if closed:
            self._closed[key] = result
        return result

    def _term(self, term: Term, args: tuple[int, ...], values: dict, bits: dict[int, int],
              body: int, j: int, instance: _Instance) -> Value:
        """The value of `term`, the step at `j` of `body`, read with the arguments `args`:
        its value where every argument is a number, computed exactly, and opaque
        otherwise.  A program of total probability 0 at its arguments sets the instance's
        `zero`, its value then being any value of its kind."""
        raws: list = []
        for w in args:
            v = values.get(w)
            raw = _raw(v) if v is not None else bits.get(w)
            if raw is None:
                return self._term_per_sample(term, args, values, bits, body, j, instance)
            raws.append(raw)
        key = (term, tuple(raws))
        if key not in self._terms:
            from pylea.pp.terms import exact_value

            try:
                self._terms[key] = exact_value(self.program, term, raws, self.describe)
            except ExactInferenceInfeasible as refused:
                message = (f"{self.describe(body, j)} is a term at numbers whose program "
                           f"elimination refuses: {refused}")
                if self.sampling:
                    raise BatchedEvaluationInfeasible(message) from None
                raise ExactInferenceInfeasible(message) from None
        value = self._terms[key]
        if value is None:
            guard = self.guards.get(body, {}).get(j)
            if guard is None:
                instance.zero = True
            else:
                instance.zero_where[j] = guard
            value = (tuple(1.0 / len(term.patterns) for _ in term.patterns)
                     if term.kind == "probability_mass_function"
                     else min(term.values) if term.values else 0.0)
        if isinstance(value, tuple):
            return _constant_point(value)
        return Poly.const(Fraction(value))

    def _term_per_sample(self, term: Term, args: tuple[int, ...], values: dict,
                         bits: dict[int, int], body: int, j: int,
                         instance: _Instance) -> Opaque:
        """The opaque value of `term`, read with arguments that are not all numbers.  In
        the batched evaluation its continuous arguments are sampled and its discrete
        arguments are constants, as the rewrite of selections (`pylea.pp.selections`) leaves
        them; the term is computed exactly at each sample where its program eliminates
        every parameter it draws, and is *nested* otherwise: each sample estimates it by
        sampling those parameters (`pylea.pp.batched`).  A nested term inside the program
        of a nested term raises `pylea.pp.fragment.BatchedEvaluationInfeasible`."""
        read = [values[w] for w in args if values.get(w) is not None]
        opaque = Opaque(f"a {term.kind} term", read)
        if not self.sampling:
            from pylea.pp.mean import observes_nothing

            if not observes_nothing(self.program, term.body):
                raise ExactInferenceInfeasible(
                    f"elimination of parameters: {self.describe(body, j)} is a term whose "
                    "arguments are not numbers and whose program observes something, so "
                    "that its total probability, which weighs the run, depends on them; "
                    "elimination does not compute it")
            return opaque
        kinds = kinds_of(self.program.bodies[body])
        assert self.selections or all(w in bits for w in args if isinstance(kinds[w], int))
        self._sample(opaque.params)
        sub, top, nested = term_analysis(self.program, self.describe, term,
                                         [bits.get(w) for w in args], self.describe(body, j),
                                         self.selections, self.groups, self.guards)
        if nested:
            if any(inner.nested for inner in sub._instances(top)):
                raise BatchedEvaluationInfeasible(
                    f"{self.describe(body, j)} is a term whose program has a term estimated "
                    "by sampling and draws parameters that are sampled itself; the batched "
                    "evaluation estimates terms by sampling at one depth only")
            instance.nested.add(j)
        instance.terms[j] = (term, sub, top)
        return opaque

    def _given(self, given: Given, args: tuple[int, ...], values: dict, seen,
               j: int, instance: _Instance) -> None:
        """Nothing, having analysed each distinct record of `given`, the step at `j`, as a
        call with the record's bits and numbers and its outputs observed, repeated as
        often as the record occurs."""
        target = self.program.bodies[given.body]
        records: list[tuple[_Instance | None, int]] = []
        if isinstance(target, Body):
            instance.given[j] = [(None, c) for c in given.counts]
            return
        kinds = kinds_of(target)
        for (inputs, observed), c in zip(given.records, given.counts):
            free = iter(args)
            vals: list[Value | None] = []
            bits: list[int | None] = []
            chosen: list[Choice | None] = []
            for w, v in zip(target.inputs, inputs):
                if v is None:
                    a = next(free)
                    vals.append(values.get(a))
                    bits.append(seen(j, a))
                    chosen.append(instance.choice_of.get(a))
                    continue
                chosen.append(None)
                if isinstance(kinds[w], int):
                    vals.append(None)
                    bits.append(int(v))
                else:
                    vals.append(Poly.const(Fraction(v)))
                    bits.append(None)
            contexts = tuple(UNREAD if o is None else o for o in observed)
            inner, _ = self.analyse(given.body, vals, bits, contexts, instance.count * c,
                                    chosen)
            records.append((inner, c))
        instance.given[j] = records

    def _discrete_dependence(self, body: int, j: int) -> None:
        """`ExactInferenceInfeasible`, or in the batched evaluation
        `pylea.pp.fragment.BatchedEvaluationInfeasible`, for the step at `j` of `body`, a
        continuous value computed from a discrete variable: a `match` of continuous values
        or a `map` with a discrete argument."""
        message = (f"{self.describe(body, j)} is a continuous value computed from a discrete "
                   "variable, which neither elimination nor the batched evaluation computes")
        if self.sampling:
            raise BatchedEvaluationInfeasible(message)
        raise ExactInferenceInfeasible(f"elimination of parameters: {message}")

    def _drawn(self, draw: Draw, body: int, j: int, instance: _Instance) -> Value:
        where = self.describe(body, j)
        prior = draw.prior
        if isinstance(prior, Uniform):
            # low + (high - low) v with v ~ Beta(1, 1).
            params = (self._param("beta", (1.0, 1.0), where, instance.count),)
            instance.draws[j] = params
            return (Poly.const(Fraction(prior.low)) + Poly.atom((params[0], None)).scaled(
                Fraction(prior.high) - Fraction(prior.low)))
        if isinstance(prior, DirichletRows):
            points = [self._dirichlet(row, f"row {r} of {where}", instance.count)
                      for r, row in enumerate(prior.rows)]
            instance.draws[j] = tuple(p for point in points for p in point.sticks)
            return Table(tuple(points))
        if not isinstance(prior, (Beta, Gamma, Dirichlet)):
            params = (self._param("sampled", prior, where, instance.count),)
            instance.draws[j] = params
            return Opaque(f"a draw from {type(prior).__name__}, which has no Gauss rule",
                          [Poly.atom((params[0], None))])
        if isinstance(prior, Beta):
            params: tuple[Param, ...] = (
                self._param("beta", (prior.a, prior.b), where, instance.count),)
            instance.draws[j] = params
            return Poly.atom((params[0], None))
        if isinstance(prior, Gamma):
            params = (self._param("gamma", (prior.shape, prior.rate), where, instance.count),)
            instance.draws[j] = params
            return Linear(Fraction(0), {params[0]: Fraction(1)})
        assert isinstance(prior, Dirichlet)
        point = self._dirichlet(prior.concentrations, where, instance.count)
        instance.draws[j] = point.sticks
        return point

    def _dirichlet(self, concentrations: tuple[float, ...], where: str,
                   count: int = 1) -> Point:
        """The point a Dirichlet draw with `concentrations` gives: a stick parameter per
        positive concentration but the last, the components of the zero ones being 0; a
        vertex where one is positive."""
        support = tuple(i for i, c in enumerate(concentrations) if c > 0)
        if len(support) == 1:
            return Point(value=tuple(Fraction(int(i == support[0]))
                                     for i in range(len(concentrations))))
        sticks = tuple(self._param("beta", stick, f"stick {k + 1} of {where}", count)
                       for k, stick in enumerate(gauss.dirichlet_sticks(
                           tuple(concentrations[i] for i in support))))
        return Point(sticks=sticks, support=support)

    def _param(self, kind: str, prior, where: str, count: int = 1) -> Param:
        param = Param(len(self.params), kind, prior, where)
        param.count = count
        self.params.append(param)
        return param

    def _covered(self, value: Value | None, body: int, j: int,
                 instance: _Instance) -> Poly | None:
        """The probability of the coin flip at `j` as a polynomial, or `None` where the
        rules do not see through it and it is computed per sample."""
        poly = _as_poly(value) if value is not None else Opaque("no value")
        if isinstance(poly, Opaque):
            self._opaque_reader(poly, body, j, instance)
            return None
        return poly

    def _opaque_reader(self, value: Opaque, body: int, j: int, instance: _Instance) -> None:
        """Nothing, having recorded that the step at `j` of `body` turns parameters into
        discrete values through `value`, which no rule covers: in the batched evaluation
        the step is computed per sample and those parameters are sampled; elimination
        raises `ExactInferenceInfeasible` instead."""
        if self.sampling:
            instance.data[j] = value
            self._sample(value.params)
            return
        read = " and ".join(p.where for p in value.params) or "a parameter"
        raise ExactInferenceInfeasible(
            f"elimination of parameters: {self.describe(body, j)} reads {read} through "
            f"{value.reason}, which the Gauss rules do not cover")

    def _sample(self, params) -> None:
        """Nothing, having marked `params` as sampled."""
        for p in params:
            if not p.sampled:
                p.sampled = True
                self._changed = True

    # pass 2 -----------------------------------------------------------------------------

    def _instances(self, top: _Instance) -> list[_Instance]:
        """`top` and every call below it, each distinct one once, callers first."""
        found: dict[int, _Instance] = {}
        pending = [top]
        while pending:
            instance = pending.pop()
            if id(instance) in found:
                continue
            found[id(instance)] = instance
            pending.extend(instance.calls.values())
            pending.extend(inner for records in instance.given.values()
                           for inner, _ in records if inner is not None)
        return list(found.values())

    def _callees_first(self, top: _Instance) -> list[_Instance]:
        """`top` and every call below it, each distinct one once, every call before all
        of its callers, which a call whose analysis several calls share has."""
        order: list[_Instance] = []
        done: set[int] = set()
        stack: list[tuple[_Instance, bool]] = [(top, False)]
        while stack:
            instance, expanded = stack.pop()
            if expanded:
                order.append(instance)
                continue
            if id(instance) in done:
                continue
            done.add(id(instance))
            stack.append((instance, True))
            below = list(instance.calls.values()) + [
                inner for records in instance.given.values()
                for inner, _ in records if inner is not None]
            stack.extend((inner, False) for inner in below if id(inner) not in done)
        return order

    def decide(self, top: _Instance) -> None:
        """Rule 2 for every coin flip and categorical draw whose result a cone pins, every
        cone whose steps all became absorbed or were passed into a call removed with its
        constant kept as a factor, then the steps no live step reads removed."""
        instances = self._instances(top)
        for instance in instances:
            self._absorb(instance)
        for instance in self._callees_first(top):
            self._live(instance)

    def _contexts_of_calls(self, instance: _Instance, body: PPBody) -> None:
        """Nothing, having given each call of a PP body in `instance` the contexts of its
        outputs: observed to the bits a cone of its own results alone pins, which the call
        then accounts for (the cone is passed into it); not read where no step reads them
        effectively; read otherwise."""
        kinds = kinds_of(body)
        found = instance.facts
        out_context = {w: instance.contexts[i] for i, w in enumerate(body.outputs)}
        for c, cone in enumerate(found.cones):
            # A cone reading a choosing variable stays: the call does not see the choice.
            if len(cone.producers) == 1 and not cone.choices:
                (p,) = cone.producers
                if p >= 0 and isinstance(callee := body.ops[p].callee, int) and isinstance(
                        self.program.bodies[callee], PPBody):
                    instance.moved.add(c)
                    instance.removed.update(cone.ops)
                    instance.log_factors.append(cone.log_constant)
                    instance.accounted.update(cone.observed)
        for j, op in enumerate(body.ops):
            callee = op.callee
            if not (isinstance(callee, int) and isinstance(self.program.bodies[callee],
                                                           PPBody)):
                continue
            contexts: list[int | None] = []
            for w in op.outs:
                pin = found.pins.get(w)
                if not isinstance(kinds[w], int):
                    contexts.append(READ)
                elif pin is not None and pin[1] in instance.moved:
                    contexts.append(pin[0])
                elif not found.readers.get(w) and out_context.get(w, UNREAD) is UNREAD:
                    contexts.append(UNREAD)
                else:
                    contexts.append(READ)
            instance.call_contexts[j] = tuple(contexts)

    def _absorb(self, instance: _Instance) -> None:
        """Nothing, having applied rule 2 to every coin flip and categorical draw of
        parameters in `instance` whose results a cone pins, and removed each cone whose
        producers were all absorbed."""
        body = self.program.bodies[instance.body]
        assert isinstance(body, PPBody)
        found = instance.facts
        for c, cone in enumerate(found.cones):
            if c in instance.moved:
                continue
            if cone.choices:
                self._absorb_by_choice(instance, body, cone)
                continue
            for p in cone.producers:
                if p < 0 or p in instance.absorbed:
                    continue
                outs = body.ops[p].outs
                if not all(w in cone.pinned for w in outs):
                    continue
                pattern = 0
                for w in outs:
                    pattern = (pattern << 1) | cone.pinned[w]
                read = instance.categoricals.get(p)
                if p in instance.flips and self._absorb_flip(instance.flips[p], pattern,
                                                              instance.count):
                    instance.absorbed.add(p)
                elif isinstance(read, Point) and read.sticks and self._absorb_categorical(
                        body.ops[p].callee, read, pattern, instance.count):  # type: ignore[arg-type]
                    instance.absorbed.add(p)
            instance.removed.update(instance.absorbed & cone.producers)
            # The cone's weight is its constant once every step whose results it pins is
            # absorbed: it does not depend on the results of the others.
            if all(p in instance.absorbed or not any(
                    w in cone.pinned for w in self._wires_of(body, p))
                   for p in cone.producers):
                instance.removed.update(cone.ops)
                instance.log_factors.append(cone.log_constant)
                instance.accounted.update(cone.observed)

    def _absorb_by_choice(self, instance: _Instance, body: PPBody, cone) -> None:
        """Nothing, having applied rule 2 for each pattern of the choosing wires `cone`
        reads, where for every pattern each of its steps is pinned or not read, every
        pinned step is a coin flip or categorical draw whose update is conjugate, whose
        results nothing outside the cone reads, and whose parameters are drawn in a call
        holding those choices; the cone is then removed, its factor a table over the
        choices."""
        choices = [instance.choice_of[w] for w in cone.choices]
        n = len(choices)
        if self.sampling and not all(c.once for c in choices):
            # The batched evaluation draws a choosing variable once per sample, which a
            # call standing for several calls cannot hold: its observations stay as
            # weights.
            return
        plans = []
        for p in cone.producers:
            wires = self._wires_of(body, p)
            per: list[int | None] = []
            for pins, _ in cone.by_choice:
                held = [w in pins for w in wires]
                if all(held):
                    pattern = 0
                    for w in wires:
                        pattern = (pattern << 1) | pins[w]
                    per.append(pattern)
                elif not any(held):
                    per.append(None)
                else:
                    return
            if all(v is None for v in per):
                continue
            if p < 0 or any(k not in cone.ops for w in wires
                            for k in instance.facts.readers.get(w, [])) or any(
                    w in body.outputs and instance.contexts[body.outputs.index(w)] is READ
                    for w in wires):
                return
            params = self._conjugate(instance, body, p, per)
            if params is None or any(
                    q.instance is None or not set(choices) <= set(q.instance.choice_of.values())
                    for q in params):
                return
            plans.append((p, per))
        for p, per in plans:
            for a, pattern in enumerate(per):
                if pattern is None:
                    continue
                assignment = {choice: (a >> (n - 1 - i)) & 1 for i, choice in enumerate(choices)}
                self._update_by_choice(instance, body, p, pattern, assignment)
            instance.absorbed.add(p)
            instance.removed.add(p)
        instance.removed.update(cone.ops)
        instance.choice_factors.append((cone.choices, [logc for _, logc in cone.by_choice]))
        instance.accounted.update(cone.observed)

    def _conjugate(self, instance: _Instance, body: PPBody, p: int,
                   per: list[int | None]) -> list[Param] | None:
        """The parameters the step `p` reads, where rule 2 updates them conjugately for
        every pattern of `per` that is not `None`, and they are Beta parameters or sticks;
        `None` otherwise."""
        if p in instance.flips:
            poly = instance.flips[p]
            params = poly.params()
            if len(params) != 1 or params[0].kind != "beta":
                return None
            atom = Poly.atom((params[0], None))
            if not (_equal(poly, atom) or _equal(poly, Poly.const(1) + atom.scaled(
                    Fraction(-1)))):
                return None
            return params
        point = instance.categoricals.get(p)
        if not (isinstance(point, Point) and point.sticks):
            return None
        callee = body.ops[p].callee
        assert isinstance(callee, Categorical)
        for pattern in per:
            if pattern is not None and (pattern not in callee.patterns or callee.patterns.index(
                    pattern) not in point.support):
                return None
        return list(point.sticks)

    def _update_by_choice(self, instance: _Instance, body: PPBody, p: int, pattern: int,
                          assignment: dict[Choice, int]) -> None:
        """Nothing, having recorded the update of rule 2 for the step `p` observed to
        `pattern` when the choices take `assignment`."""
        def add(param: Param, true: int, false: int) -> None:
            scale = instance.count // param.count
            for choice in assignment:
                if choice not in param.choices:
                    param.choices.append(choice)
            param.conditional.append((dict(assignment), true * scale, false * scale))

        if p in instance.flips:
            poly = instance.flips[p]
            (param,) = poly.params()
            true = _equal(poly, Poly.atom((param, None))) == (pattern == 1)
            add(param, int(true), int(not true))
            return
        point = instance.categoricals[p]
        assert isinstance(point, Point)
        callee = body.ops[p].callee
        assert isinstance(callee, Categorical)
        position = point.support.index(callee.patterns.index(pattern))
        for k, stick in enumerate(point.sticks):
            if k < position:
                add(stick, 0, 1)
            elif k == position:
                add(stick, 1, 0)

    @staticmethod
    def _wires_of(body: PPBody, p: int) -> tuple[int, ...]:
        """The wires of producer `p` of a cone: the results of step `p`, or the input wire
        ``-1 - p``."""
        return body.ops[p].outs if p >= 0 else (-1 - p,)

    def _live(self, instance: _Instance) -> None:
        """Nothing, having removed the steps of `instance` that nothing live reads and that
        carry no weight, and found whether the call carries weight."""
        body = self.program.bodies[instance.body]
        assert isinstance(body, PPBody)
        kinds = kinds_of(body)
        found = instance.facts
        live: set[int] = set()
        weighty = (instance.zero or math.fsum(instance.log_factors) != 0
                   or bool(instance.choice_factors))
        for wires, _ in instance.choice_factors:
            live.update(wires)
        for i, w in enumerate(body.outputs):
            if instance.contexts[i] is READ or not isinstance(kinds[w], int):
                live.add(w)
            elif _observed_here(instance, body, w):
                live.add(w)                     # an observation the lowering makes here
                weighty = True
        for j in range(len(body.ops) - 1, -1, -1):
            if j in instance.removed:
                continue
            op = body.ops[j]
            callee = op.callee
            needed = any(w in live for w in op.outs)
            weight = False
            if isinstance(callee, Prim):
                weight = not op.outs or not callee.is_discardable
            elif isinstance(callee, int):
                inner = instance.calls.get(j)
                weight = (not self._dpp_discardable[callee] if inner is None
                          else inner.weighty)
            elif isinstance(callee, Draw):
                weight = any(p.observed_true or p.observed_false or p.survived
                             or p.conditional for p in instance.draws[j])
            elif isinstance(callee, Term):
                weight = True
            elif isinstance(callee, Given):
                weight = any(inner is None or inner.weighty
                             for inner, _ in instance.given[j])
            if not (needed or weight):
                instance.removed.add(j)
                continue
            weighty = weighty or weight
            if j in instance.zero_where:
                live.update(instance.zero_where[j][0])
            live.update(found.effective[j])
            live.update(w for w in op.args if not isinstance(kinds[w], int))
        instance.weighty = weighty

    def _absorb_flip(self, poly: Poly, value: int, count: int = 1) -> bool:
        """Whether rule 2 absorbs a coin flip of probability `poly` observed to `value`,
        having made its update: a flip of ``u`` or ``1 - u`` of a Beta parameter or stick,
        or of the survival ``exp(-t lam)`` of a Gamma rate observed to survive.  The call
        making it is repeated `count` times, its caller's count included."""
        params = poly.params()
        if len(params) != 1:
            return False
        p = params[0]
        one = Poly.const(1)
        if p.kind == "beta":
            atom = Poly.atom((p, None))
            if _equal(poly, atom):
                true = value == 1
            elif _equal(poly, one + atom.scaled(Fraction(-1))):
                true = value == 0
            else:
                return False
            if true:
                p.observed_true += count // p.count
            else:
                p.observed_false += count // p.count
            return True
        atoms = _single_atom(poly)
        atom_t = atoms[0][0][1] if atoms else None
        if atom_t is None:
            return False
        atom = Poly.atom((p, atom_t))
        if (_equal(poly, atom) and value == 1) or (
                _equal(poly, one + atom.scaled(Fraction(-1))) and value == 0):
            p.survived += atom_t * (count // p.count)
            return True
        return False

    @staticmethod
    def _absorb_categorical(callee: Categorical, point: Point, pattern: int,
                            count: int = 1) -> bool:
        """Whether rule 2 absorbs a categorical draw from `point` observed to the bit
        pattern `pattern`, having updated its sticks; the call making it is repeated
        `count` times."""
        if pattern not in callee.patterns:
            return False
        element = callee.patterns.index(pattern)
        if element not in point.support:
            # An element of probability 0: the draw stays, and gives the run weight 0.
            return False
        position = point.support.index(element)
        for k, stick in enumerate(point.sticks):
            if k < position:
                stick.observed_false += count // stick.count
            elif k == position:
                stick.observed_true += count // stick.count
        return True

    def bases(self, top: _Instance) -> None:
        """The base time of every Gamma rate: the largest of which each time a remaining
        coin flip reads it at is an integer multiple."""
        for instance in self._instances(top):
            for j, poly in instance.flips.items():
                if j in instance.removed:
                    continue
                for monomial in poly.terms:
                    for (param, t), _ in monomial:
                        if t is not None:
                            param.times.add(t)
        for p in self.params:
            if p.kind == "gamma" and p.times:
                numerators = [t.numerator for t in p.times]
                denominators = [t.denominator for t in p.times]
                lcm_den = math.lcm(*denominators)
                scaled = [n * (lcm_den // d) for n, d in zip(numerators, denominators)]
                p.base = Fraction(math.gcd(*scaled), lcm_den)
                degree = sum(t / p.base for t in p.times)
                if degree > _MAX_GAMMA_DEGREE:
                    times = ", ".join(str(float(t)) for t in sorted(p.times))
                    self._refuse([p], (
                        f"elimination of parameters: the rate {p.where} is read at the "
                        f"times {times}, which are integer multiples of no time larger than "
                        f"{float(p.base)!r}; its Gauss rule would have degree at least "
                        f"{degree}, and at most {_MAX_GAMMA_DEGREE} is computed"))

    def forms(self, top: _Instance) -> None:
        """Every remaining coin flip's polynomial as a Bernstein form, checked to be
        covered, its degrees added to its parameters, and likewise for categorical
        draws; a reader in a call repeated, as a kept record of `given` is, adds its
        degree once per repetition of the call below the one drawing the parameter."""
        for instance in self._instances(top):
            for j, poly in instance.flips.items():
                if j in instance.removed:
                    continue
                form = _form(poly)
                if not form.covered():
                    read = " and ".join(p.where for p in form.params)
                    self._refuse(form.params, (
                        f"elimination of parameters: "
                        f"{self.describe(instance.body, j)} reads {read} through a "
                        "polynomial whose Bernstein coefficients do not all lie in [0, 1], "
                        "which the Gauss rules do not cover"))
                    continue
                instance.forms[j] = form
                for p, d in zip(form.params, form.degrees):
                    p.degree += d * (instance.count // p.count)
            for j, point in instance.categoricals.items():
                if j not in instance.removed:
                    for p in _sticks_read(point, self._rows_of(instance, j)):
                        p.degree += instance.count // p.count
        for p in self.params:
            if p.kind == "gamma" and p.degree > _MAX_GAMMA_DEGREE:
                self._refuse([p], (
                    f"elimination of parameters: the rate {p.where} is read by coin flips "
                    f"of total degree {p.degree}; at most {_MAX_GAMMA_DEGREE} is computed"))
        for instance in self._instances(top):
            for j, form in instance.forms.items():
                self._bound_table(instance, j, form.params)
            for j, point in instance.categoricals.items():
                if j not in instance.removed:
                    self._bound_table(instance, j,
                                      _sticks_read(point, self._rows_of(instance, j)))

    def _bound_table(self, instance: _Instance, j: int, params) -> None:
        """Nothing where the table of the step at `j`, one column per pattern of the indices
        of the parameters it reads, has at most ``2**_MAX_TABLE_BITS`` columns at the
        degrees found; `_refuse` otherwise."""
        read = [p for p in dict.fromkeys(params) if not p.sampled]
        bits = sum(_index_bits_at(p) for p in read)
        if bits > _MAX_TABLE_BITS:
            names = " and ".join(dict.fromkeys(p.where for p in read))
            self._refuse(read, (
                f"elimination of parameters: {self.describe(instance.body, j)} reads "
                f"{names}, whose Gauss rules together have 2**{bits} patterns of their "
                f"indices; its table would have a column for each, and at most "
                f"2**{_MAX_TABLE_BITS} are built"))

    def _rows_of(self, instance: _Instance, j: int) -> list[int] | None:
        """The rows the draw from a table at `j` reads, or `None` for a draw from a
        point."""
        known = instance.reading.get(j)
        if known is None:
            return None
        op = self.program.bodies[instance.body].ops[j]  # type: ignore[union-attr]
        return sorted(set(_rows_chosen(op.callee, known)))  # type: ignore[arg-type]

    def _refuse(self, params, message: str) -> None:
        """Nothing, having marked `params` as sampled, in the batched evaluation;
        `ExactInferenceInfeasible` with `message` in elimination."""
        if not self.sampling:
            raise ExactInferenceInfeasible(message)
        self._sample(params)

    def classify(self, top: _Instance, outputs: list[Value | None]) -> None:
        """For the batched evaluation: every parameter marked as sampled or not, after rule
        2 has been decided.  A parameter is sampled where a reader the rules do not cover
        reads it, where its prior has no Gauss rule, where it reaches `outputs`, the values
        of the continuous outputs, or the argument of a term, where a coin flip or a
        categorical draw reading it reads a sampled parameter too, or where another stick
        of its Dirichlet draw is sampled; such a reader becomes a data op.  The other parameters, and the forms and degrees of the coin flips
        reading them, are those of elimination."""
        assert self.sampling
        self._sample([p for v in outputs if v is not None for p in _read_params(v)])
        self._changed = True
        while self._changed:
            self._changed = False
            for instance in self._instances(top):
                for params in instance.draws.values():
                    if any(p.sampled for p in params):
                        self._sample(params)    # a Dirichlet draw is sampled as a whole
                for j, poly in list(instance.flips.items()):
                    if j not in instance.removed and any(p.sampled for p in poly.params()):
                        self._sample(poly.params())
                        instance.data[j] = instance.flips.pop(j)
                for j, point in list(instance.categoricals.items()):
                    read = _sticks_read(point, self._rows_of(instance, j))
                    if j not in instance.removed and any(p.sampled for p in read):
                        self._sample(read)
                        instance.data[j] = instance.categoricals.pop(j)
            if self._changed:
                continue
            for p in self.params:
                p.degree, p.times = 0, set()
            for instance in self._instances(top):
                instance.forms = {}
            self.bases(top)
            if self._changed:
                # A rate bases sampled is read by coin flips that become data ops first.
                continue
            self.forms(top)

    # pass 3 -----------------------------------------------------------------------------

    @staticmethod
    def _rules_by_choice(p: Param, degree: int) -> None:
        """Nothing, having given the Beta parameter `p`, whose updates depend on choices,
        a rule and the logarithm of a factor for each pattern of them."""
        a, b = p.prior
        n = len(p.choices)
        p.by_choice, p.log_factors_by = [], []
        for pattern in range(1 << n):
            bits = {c: (pattern >> (n - 1 - i)) & 1 for i, c in enumerate(p.choices)}
            true, false = p.observed_true, p.observed_false
            for assignment, t, f in p.conditional:
                if all(bits[c] == v for c, v in assignment.items()):
                    true, false = true + t, false + f
            p.log_factors_by.append(_beta_log_moment(a, b, true, false)
                                    if true or false else 0.0)
            p.by_choice.append(_rule_or_refusal(a + true, b + false, degree))
        p.log_factor = 0.0

    def rules(self) -> None:
        """Every parameter's Gauss rule for its remaining degree, but for a sampled one, and
        the logarithms of the constants of the updates of every parameter."""
        for p in self.params:
            if p.kind not in ("beta", "gamma"):
                continue                    # drawn from a prior rule 2 does not update
            degree = max(p.degree, 1)
            if p.kind == "beta" and p.conditional and not p.sampled:
                self._rules_by_choice(p, degree)
                continue
            if p.kind == "beta":
                a, b = p.prior
                if p.observed_true or p.observed_false:
                    p.log_factor = _beta_log_moment(a, b, p.observed_true, p.observed_false)
                    a, b = a + p.observed_true, b + p.observed_false
                if p.sampled:
                    continue
                try:
                    p.rule = gauss.beta_rule(a, b, degree)
                except gauss.RuleNotCertified as exc:
                    raise ExactInferenceInfeasible(f"elimination of parameters: {exc}") from None
            else:
                shape, rate = p.prior
                if p.survived:
                    p.log_factor = -shape * math.log1p(float(p.survived) / rate)
                    rate = rate + float(p.survived)
                if p.sampled:
                    continue
                try:
                    p.rule = gauss.gamma_rule(shape, rate, float(p.base), degree)
                except gauss.RuleNotCertified as exc:
                    raise ExactInferenceInfeasible(f"elimination of parameters: {exc}") from None


def term_analysis(program: PPProgram, describe: Callable[[int, int], str], term: Term,
                  bits: list[int | None], where: str, selections: bool = False,
                  groups: dict | None = None, guards: dict | None = None
                  ) -> tuple[_Eliminator, _Instance, bool]:
    """The analysis of the program of `term` for the batched evaluation: its continuous
    inputs parameters of kind ``"argument"``, given per sample, its discrete inputs of the
    bits `bits` where known, rule 2 decided and its parameters sorted; and whether it draws
    a parameter that is sampled, which makes the term nested, estimated by sampling at each
    sample.  `where` says what a message calls the term; `selections` and `groups` are
    those of `_Eliminator`, and so are `guards`."""
    target = program.bodies[term.body]
    # A DPP has discrete inputs only, which are constants where its term is per sample.
    assert isinstance(target, PPBody)
    sub = _Eliminator(program, describe, sampling=True, selections=selections)
    sub.groups = groups or {}
    sub.guards = guards or {}
    inputs: list[Value | None] = []
    for w in target.inputs:
        if isinstance(kinds_of(target)[w], int):
            inputs.append(None)
        else:
            argument = sub._param("argument", None, f"an argument of {where}")
            inputs.append(Opaque("an argument of the term", [Poly.atom((argument, None))]))
    top, _ = sub.analyse(term.body, inputs, bits)
    sub.decide(top)
    sub.classify(top, [])
    return sub, top, any(p.sampled and p.kind != "argument" for p in sub.params)


def _rule_or_refusal(a: float, b: float, degree: int) -> gauss.Rule:
    """The Gauss rule of ``Beta(a, b)`` exact up to `degree`, or
    `ExactInferenceInfeasible` where none is certified."""
    try:
        return gauss.beta_rule(a, b, degree)
    except gauss.RuleNotCertified as exc:
        raise ExactInferenceInfeasible(f"elimination of parameters: {exc}") from None


def _equal(a: Poly, b: Poly) -> bool:
    return a.terms == b.terms


def _single_atom(poly: Poly) -> list[tuple[Atom, int]]:
    """The atoms of `poly`'s non-constant monomials, where there is exactly one such
    monomial of one atom to the first power; empty otherwise."""
    nonconstant = [m for m in poly.terms if m]
    if len(nonconstant) == 1 and len(nonconstant[0]) == 1 and nonconstant[0][0][1] == 1:
        return list(nonconstant[0])
    return []


def _beta_log_moment(a: float, b: float, k: int, l: int) -> float:
    """``log E[u**k (1 - u)**l]`` for ``u ~ Beta(a, b)``, as sums of logarithms of
    ratios of positive numbers."""
    i = np.arange(k, dtype=float)
    j = np.arange(l, dtype=float)
    return float(np.log((a + i) / (a + b + i)).sum() + np.log((b + j) / (a + b + k + j)).sum())


# -- lowering ----------------------------------------------------------------------------

class _Site:
    """For the batched evaluation: one call of a PP body whose lowering reads the sample
    index, with the slot of each of its data tables by op position, and the site of each
    call below it that reads the sample index too."""

    __slots__ = ("instance", "slots", "children", "records")

    def __init__(self, instance: _Instance):
        self.instance = instance
        self.slots: dict[int, int] = {}
        self.children: dict[int, _Site] = {}
        # For each `Given`, the site of each call of a kept record, in the order lowered.
        self.records: dict[int, list[_Site]] = {}


class _Lowering:
    """Pass 3's construction of the DPP program, one body per call of a PP body.

    With `index_bits` above 0 it lowers for the batched evaluation: a body whose lowering
    reads the sample index, of `index_bits` one-bit wires, takes it as its first inputs and
    is lowered once per call, each data op becoming a `DATA` table over the index with a
    slot of its own, and each term computed per sample a table of the weight its run has,
    0 where the term's program has total probability 0.  `slots` holds the site and op
    position of each slot, and `site` that of the main body.
    """

    def __init__(self, eliminator: _Eliminator, index_bits: int = 0, factors: bool = True):
        self.e = eliminator
        # Whether the constant factors of rule 2 are kept, which a normalised answer can
        # leave out, as the batched evaluation does.
        self.factors = factors
        program = eliminator.program
        self.dpp_index = {i: k for k, i in enumerate(
            i for i, b in enumerate(program.bodies) if isinstance(b, Body))}
        self.table: list[Body] = [b.with_callees(self.dpp_index.__getitem__)
                                  for b in program.bodies if isinstance(b, Body)]
        self.index_bits = index_bits
        self.slots: list[tuple[_Site, int]] = []
        self._reads_index: dict[int, bool] = {}
        # The body each call with a discrete interface was lowered to, kept per lowering,
        # since one analysis can be lowered into several tables, as a term's program is.
        self._lowered: dict[_Instance, tuple[int, list[Param]]] = {}

    def reads_index(self, instance: _Instance) -> bool:
        """Whether the lowering of `instance` reads the sample index: it has a data op or a
        term computed per sample, or a call below it has."""
        if not self.index_bits:
            return False
        found = self._reads_index.get(id(instance))
        if found is None:
            found = bool(instance.data or instance.terms or instance.sampled_choices) or any(
                self.reads_index(inner) for inner in instance.calls.values()) or any(
                inner is not None and self.reads_index(inner)
                for records in instance.given.values() for inner, _ in records)
            self._reads_index[id(instance)] = found
        return found

    def lower(self, instance: _Instance, incoming: list[Param],
              site: _Site | None = None) -> tuple[int, list[Param]]:
        """The index of the DPP body for `instance`, whose continuous inputs depend on the
        parameters `incoming`, and the parameters its index outputs carry.  A call with a
        discrete interface is lowered once for every call of its body, unless it reads the
        sample index; `site` is then the site of this call, which the lowering fills."""
        found = self._lowered.get(instance)
        if found is not None:
            return found
        program = self.e.program
        body = program.bodies[instance.body]
        assert isinstance(body, PPBody)
        kinds = kinds_of(body)
        builder = BodyBuilder(self.table)
        wires: dict[int, int] = {}
        index: dict[Param, tuple[int, ...]] = {}
        inputs: list[int] = []
        sample: tuple[int, ...] = ()
        if self.reads_index(instance):
            assert site is not None
            sample = tuple(builder.fresh(1) for _ in range(self.index_bits))
            inputs.extend(sample)
        for w in body.inputs:
            kind = kinds[w]
            if isinstance(kind, int):
                wires[w] = builder.fresh(kind)
                inputs.append(wires[w])
        for p in incoming:
            index[p] = tuple(builder.fresh(1) for _ in range(p.index_bits))
            inputs.extend(index[p])
        found = instance.facts
        consts: dict[int, int] = {}

        def constant(bit: int) -> int:
            if bit not in consts:
                (consts[bit],) = builder.emit(Prim.const(bit, 1), ())
            return consts[bit]

        def read(j: int | None, w: int) -> int:
            """The wire step `j` (`None` for an output) reads for `w`: the value a cone
            pins `w` to, outside that cone or where rule 2 removed the step computing it;
            the wire itself; or a constant, for a wire no live step computes, which the
            step does not depend on."""
            pin = found.pins.get(w)
            if pin is not None and (w not in wires or j is None
                                    or j not in found.cones[pin[1]].ops):
                return constant(pin[0])
            if w in wires:
                return wires[w]
            bit = found.seen(j, w) if j is not None else found.bits.get(w)
            return constant(bit if bit is not None else 0)

        # The parameters whose rules depend on choices, until their choices' wires exist.
        pending: list[Param] = []
        wire_of = {c: w for w, c in instance.choice_of.items()}

        def draw_pending() -> None:
            for p in list(pending):
                if all(wire_of.get(c) in wires for c in p.choices):
                    chosen = tuple(wires[wire_of[c]] for c in p.choices)
                    if self.factors:
                        _emit_choice_factor(builder, p.log_factors_by, chosen)
                    index[p] = chosen + self._drawn_by_choice(builder, p, chosen)
                    pending.remove(p)

        # A choosing variable's draw reads nothing, so it is lowered first: the rules of
        # the parameters whose updates depend on it need it wherever they are read.
        first = [j for j, op in enumerate(body.ops)
                 if isinstance(op.callee, Prim) and op.callee.in_bits == 0 and op.outs
                 and all(instance.choice_of.get(w) is not None
                         and instance.choice_of[w].instance is instance for w in op.outs)]
        firsts = set(first)
        order = first + [j for j in range(len(body.ops)) if j not in firsts]
        instance.merged = self._merged(instance)
        merged_away = {k for g in instance.merged.values()
                       for k in g.copies[1:] + g.choosers}
        for j in order:
            op = body.ops[j]
            draw_pending()
            if j in instance.removed or j in merged_away:
                continue
            callee = op.callee
            if j in instance.zero_where:
                # Weight 0 where the selector holds the pattern of this copy of a term.
                guard_wires, pattern = instance.zero_where[j]
                row = np.ones((1, 1 << len(guard_wires)))
                row[0, pattern] = 0.0
                builder.emit(Prim.from_matrix(row), tuple(read(j, w) for w in guard_wires))
            if j in instance.merged:
                # The copies of a step read through a selection, each a data table: one
                # table over the sample index and the selector bits.
                group = instance.merged[j]
                assert site is not None
                site.slots[j] = len(self.slots)
                self.slots.append((site, j))
                selector = tuple(read(j, w) for w in group.bits)
                outs = builder.emit(Prim.data_table(
                    site.slots[j], self.index_bits + len(selector), len(op.outs),
                    discardable=True), sample + selector)
                wires.update(zip(group.outputs, outs))
                continue
            if j in instance.sampled_choices:
                # A choosing variable drawn per sample from its posterior.
                assert site is not None
                site.slots[j] = len(self.slots)
                self.slots.append((site, j))
                outs = builder.emit(Prim.data_table(site.slots[j], self.index_bits,
                                                    len(op.outs), discardable=True), sample)
                wires.update(zip(op.outs, outs))
            elif isinstance(callee, Prim):
                outs = builder.emit(callee, tuple(read(j, w) for w in op.args))
                wires.update(zip(op.outs, outs))
            elif isinstance(callee, int) and isinstance(program.bodies[callee], Body):
                outs = builder.emit(self.dpp_index[callee],
                                    tuple(read(j, w) for w in op.args))
                wires.update(zip(op.outs, outs))
            elif isinstance(callee, int):
                inner = instance.calls[j]
                inner_body = program.bodies[callee]
                assert isinstance(inner_body, PPBody)
                passed = _wide(_params_of(instance.values.get(w) for w in op.args))
                below = None
                if self.reads_index(inner):
                    assert site is not None
                    below = site.children[j] = _Site(inner)
                child, outgoing = self.lower(inner, passed, below)
                args = list(sample) if below is not None else []
                args.extend(read(j, w) for w in op.args if isinstance(kinds[w], int))
                _require_indices(passed, index)
                for p in passed:
                    args.extend(index[p])
                outs = builder.emit(child, tuple(args))
                at = 0
                for w, context in zip(op.outs, inner.contexts):
                    if isinstance(kinds[w], int) and context is READ:
                        wires[w] = outs[at]
                        at += 1
                for p in outgoing:
                    index[p] = tuple(outs[at:at + p.index_bits])
                    at += p.index_bits
            elif isinstance(callee, Given):
                self._lower_given(builder, instance, j, op, callee, index, sample, site,
                                  read)
            elif isinstance(callee, Draw):
                if self.factors:
                    # The constants of the updates of all its parameters, as one factor.
                    _emit_factor(builder, math.fsum(p.log_factor for p in instance.draws[j]))
                for p in instance.draws[j]:
                    if p.by_choice is not None:
                        pending.append(p)       # drawn once its choices are
                    elif p.rule is not None and p.index_bits:
                        index[p] = self._drawn(builder, p)
            elif j in instance.constants:
                pattern, bits = instance.constants[j]
                outs = builder.emit(Prim.const(pattern, bits), ())
                wires.update(zip(op.outs, outs))
            elif j in instance.data or j in instance.terms:
                assert site is not None
                site.slots[j] = len(self.slots)
                self.slots.append((site, j))
                # A draw from a table whose parents are not known reads them beside the
                # sample index, and the weight of a copy of a term read through a selection
                # the selector's bits, where only the copy's pattern weighs.
                parents = (tuple(read(j, w) for w in op.args[1:])
                           if isinstance(callee, Categorical) and callee.row_of
                           and j not in instance.rows else ())
                guard = self.e.guards.get(instance.body, {}).get(j)
                if j in instance.terms and guard is not None:
                    parents = tuple(read(j, w) for w in guard[0])
                outs = builder.emit(Prim.data_table(
                    site.slots[j], self.index_bits + len(parents),
                    len(op.outs) if j in instance.data else 0,
                    discardable=j in instance.data), sample + parents)
                wires.update(zip(op.outs, outs))
            elif isinstance(callee, Flip):
                (wires[op.outs[0]],) = self._flip(builder, instance.forms[j], index)
            elif isinstance(callee, Categorical):
                point = instance.categoricals[j]
                if isinstance(point, Table):
                    known = instance.reading[j]
                    outs = self._from_table(builder, callee, point, known, tuple(
                        read(j, w) for w, b in zip(op.args[1:], known) if b is None), index)
                else:
                    outs = self._categorical(builder, callee, point, index)
                wires.update(zip(op.outs, outs))
        draw_pending()
        if pending:
            raise ExactInferenceInfeasible(
                f"elimination of parameters: the updates of {pending[0].where} depend on a "
                "choosing variable drawn after a step that reads it")
        if self.factors:
            for chosen, logs in instance.choice_factors:
                _emit_choice_factor(builder, logs, tuple(wires[w] for w in chosen))
        if instance.zero:
            (one,) = builder.emit(Prim.const(1, 1), ())
            builder.emit(Prim.from_matrix(np.array([[0.0, 0.0]])), (one,))
        for w in body.outputs:
            if isinstance(kinds[w], int) and _observed_here(instance, body, w):
                row = np.zeros((1, 2))
                row[0, instance.contexts[body.outputs.index(w)]] = 1.0  # type: ignore[index]
                # The wire itself: the observation is part of the weight of its cone.
                builder.emit(Prim.from_matrix(row), (wires[w] if w in wires
                                                     else read(None, w),))
        outputs = [read(None, w) for w, context in zip(body.outputs, instance.contexts)
                   if isinstance(kinds[w], int) and context is READ]
        returned = _wide(_params_of(instance.values.get(w) for w in body.outputs))
        outgoing = [p for p in returned if p not in incoming]
        for p in outgoing:
            outputs.extend(index[p])
        if self.factors:
            _emit_factor(builder, math.fsum(instance.log_factors))
        self.table.append(builder.finish(inputs, outputs))
        result = len(self.table) - 1, outgoing
        if all(isinstance(kinds[w], int) for w in body.inputs + body.outputs) and not sample:
            self._lowered[instance] = result
        return result

    def _lower_given(self, builder: BodyBuilder, instance: _Instance, j: int, op,
                     given: Given, index: dict[Param, tuple[int, ...]],
                     sample: tuple[int, ...], site: _Site | None, read) -> None:
        """Nothing, having lowered the records of `given`, the step `op` at `j`: a record
        whose call keeps no step is its factor to the power of its count; any other is its
        call, as many times as it occurs, with its bits as constants and the observations
        of its outputs its call does not account for."""
        program = self.e.program
        target = program.bodies[given.body]
        target_kinds = kinds_of(target)
        for (inputs, observed), (inner, count) in zip(given.records, instance.given[j]):
            if inner is not None and len(inner.removed) == len(target.ops):
                if self.factors:
                    _emit_factor(builder, count * math.fsum(inner.log_factors))
                    # Its cones' factors over choices, on the caller's wires of its inputs.
                    free = iter(op.args)
                    caller = {w: read(j, next(free)) for w, v in zip(target.inputs, inputs)
                              if v is None}
                    for chosen, logs in inner.choice_factors:
                        _emit_choice_factor(builder, [count * x for x in logs],
                                            tuple(caller[w] for w in chosen))
                if inner.zero:
                    (one,) = builder.emit(Prim.const(1, 1), ())
                    builder.emit(Prim.from_matrix(np.array([[0.0, 0.0]])), (one,))
                continue
            free = iter(op.args)
            arguments: list[int] = []
            continuous: list = []
            for w, v in zip(target.inputs, inputs):
                if v is None:
                    a = next(free)
                    if isinstance(target_kinds[w], int):
                        arguments.append(read(j, a))
                    else:
                        continuous.append(instance.values.get(a))
                elif isinstance(target_kinds[w], int):
                    (bit,) = builder.emit(Prim.const(int(v), 1), ())
                    arguments.append(bit)
            if inner is None:
                for _ in range(count):
                    outs = builder.emit(self.dpp_index[given.body], tuple(arguments))
                    for out, bit in zip(outs, observed):
                        if bit is not None:
                            row = np.zeros((1, 2))
                            row[0, bit] = 1.0
                            builder.emit(Prim.from_matrix(row), (out,))
                continue
            passed = _wide(_params_of(continuous))
            _require_indices(passed, index)
            indices = [w for p in passed for w in index[p]]
            if not self.reads_index(inner):
                child, _ = self.lower(inner, passed)
                for _ in range(count):
                    builder.emit(child, tuple(arguments + indices))
                continue
            # Each call reads values sampled for it, so each has a site of its own.
            assert site is not None
            for _ in range(count):
                below = _Site(inner)
                site.records.setdefault(j, []).append(below)
                child, _ = self.lower(inner, passed, below)
                builder.emit(child, tuple(list(sample) + arguments + indices))

    def _merged(self, instance: _Instance) -> dict:
        """The groups of `instance`'s body (`pylea.pp.selections.Group`) whose copies are
        all data tables over the sample index alone, which the batched evaluation lowers as
        one table, by the position of their first copy."""
        found = {}
        for group in self.e.groups.get(instance.body, []):
            if all(c in instance.data and c not in instance.removed
                   and c not in instance.reading for c in group.copies):
                found[group.copies[0]] = group
        return found

    @staticmethod
    def _drawn(builder: BodyBuilder, p: Param) -> tuple[int, ...]:
        assert p.rule is not None
        column = np.zeros((1 << p.index_bits, 1))
        column[:p.points, 0] = p.rule.weights / p.rule.weights.sum()
        return builder.emit(Prim.from_matrix(column), ())

    @staticmethod
    def _points(p: Param, j: int) -> tuple[float, float]:
        """The point and complement of `p` at the pattern `j` of its index: with choices,
        their pattern first, then the point of that pattern's rule (its last point for a
        pattern beyond them, which has weight 0)."""
        if p.by_choice is not None:
            low = p.index_bits - len(p.choices)
            rule = p.by_choice[j >> low]
            k = min(j & ((1 << low) - 1), len(rule.points) - 1)
            return float(rule.points[k]), float(rule.complements[k])
        assert p.rule is not None
        return float(p.rule.points[j]), float(p.rule.complements[j])

    @staticmethod
    def _drawn_by_choice(builder: BodyBuilder, p: Param, chosen: tuple[int, ...]
                         ) -> tuple[int, ...]:
        """The wires of the index of the rule of `p` for the pattern of its choices'
        wires `chosen`, drawn with that rule's weights; none where every rule has one
        point."""
        assert p.by_choice is not None
        low = p.index_bits - len(p.choices)
        if not low:
            return ()
        matrix = np.zeros((1 << low, 1 << len(chosen)))
        for pattern, rule in enumerate(p.by_choice):
            matrix[:len(rule.points), pattern] = rule.weights / rule.weights.sum()
        return builder.emit(Prim.from_matrix(matrix), chosen)

    def _flip(self, builder: BodyBuilder, form: Form,
              index: dict[Param, tuple[int, ...]]) -> tuple[int, ...]:
        wide = [p for p in form.params if p.index_bits]
        _require_indices(wide, index)
        if not wide:
            true, false = form.at([self._points(p, 0) for p in form.params])
            return builder.emit(Prim.from_matrix(np.array([[false], [true]])), ())
        bits = sum(p.index_bits for p in wide)
        matrix = np.zeros((2, 1 << bits))
        matrix[0, :] = 1.0                      # patterns beyond a rule's points
        for js in itertools.product(*(range(p.points) for p in wide)):
            chosen = dict(zip(wide, js))
            points = [self._points(p, chosen.get(p, 0)) for p in form.params]
            true, false = form.at(points)
            column = 0
            for p, j in zip(wide, js):
                column = (column << p.index_bits) | j
            matrix[:, column] = (false, true)
        args = tuple(w for p in wide for w in index[p])
        return builder.emit(Prim.from_matrix(matrix), args)

    def _categorical(self, builder: BodyBuilder, callee: Categorical, point: Point,
                     index: dict[Param, tuple[int, ...]]) -> tuple[int, ...]:
        """The wires of a categorical draw from `point`: one column where its sticks have
        one point each, otherwise a chain of coin flips, the `k`-th reading stick `k`,
        choosing the first true one."""
        if not point.sticks or all(not p.index_bits for p in point.sticks):
            column = np.zeros((1 << callee.out_bits, 1))
            column[list(callee.patterns), 0] = self._mean(point, len(callee.patterns))
            return builder.emit(Prim.from_matrix(column), ())
        support = point.support
        chosen = builder.emit(Prim.const(callee.patterns[support[-1]], callee.out_bits), ())
        for k in range(len(support) - 2, -1, -1):
            p = point.sticks[k]
            form = Form([p], [1], {(0,): Fraction(0), (1,): Fraction(1)})
            (coin,) = self._flip(builder, form, index)
            element = builder.emit(Prim.const(callee.patterns[support[k]], callee.out_bits),
                                   ())
            chosen = builder.emit(Prim.ite(callee.out_bits), (coin, *element, *chosen))
        return chosen

    def _mean(self, point: Point, size: int) -> np.ndarray:
        """The probability of each of the `size` elements under `point` with every stick at
        the first point of its rule: the mean where the rule has one point."""
        if not point.sticks:
            return np.array([float(v) for v in point.value])
        out = np.zeros(size)
        rest = 1.0
        for k, element in enumerate(point.support):
            if k < len(point.sticks):
                u, c = self._points(point.sticks[k], 0)
                out[element] = rest * u
                rest *= c
            else:
                out[element] = rest
        return out

    def _from_table(self, builder: BodyBuilder, callee: Categorical, table: Table,
                    known: tuple[int | None, ...], parents: tuple[int, ...],
                    index: dict[Param, tuple[int, ...]]) -> tuple[int, ...]:
        """The wires of a draw from the row of `table` that the parents' bits choose: the
        bits `known`, and the wires `parents` of the others.  The rows whose sticks have one
        point each form one table over those wires; each other row is drawn as
        `_categorical` draws it, and the wires choose among the draws by a tree of
        selections, as `pylea.syntax.enum.Enum.match` chooses."""
        size = len(callee.patterns)
        plain = Categorical(callee.patterns, callee.out_bits)
        rows = _rows_chosen(callee, known)
        wide = {r for r in rows if any(p.index_bits for p in table.points[r].sticks)}
        means = np.zeros((1 << callee.out_bits, len(rows)))
        for q, r in enumerate(rows):
            if r not in wide:
                means[list(callee.patterns), q] = self._mean(table.points[r], size)
            else:
                means[callee.patterns[0], q] = 1.0      # never chosen below
        if not wide:
            return builder.emit(Prim.from_matrix(means), parents)
        from_means = builder.emit(Prim.from_matrix(means), parents)
        drawn = {r: self._categorical(builder, plain, table.points[r], index)
                 for r in sorted(wide)}
        leaves = [drawn[r] if r in wide else from_means for r in rows]

        def chosen(bits: tuple[int, ...], leaves: list) -> tuple[int, ...]:
            if not bits:
                return leaves[0]
            half = len(leaves) // 2
            low, high = chosen(bits[1:], leaves[:half]), chosen(bits[1:], leaves[half:])
            if low == high:
                return low
            return builder.emit(Prim.ite(callee.out_bits), (bits[0], *high, *low))

        return chosen(parents, leaves)


def _index_bits_at(p: Param) -> int:
    """The number of one-bit wires of the index of `p`'s Gauss rule at its degree, before
    the rule is computed, as `Param.index_bits` gives it after."""
    bits = (gauss.points_for(max(p.degree, 1)) - 1).bit_length()
    return len(p.choices) + bits if p.conditional else bits


def _require_indices(params, index: dict) -> None:
    """Nothing, or `ExactInferenceInfeasible` where a parameter of `params` has no index
    yet: one whose updates depend on a choosing variable a call returns after a step that
    reads the parameter."""
    for p in params:
        if p not in index:
            raise ExactInferenceInfeasible(
                f"elimination of parameters: the updates of {p.where} depend on a choosing "
                "variable a call returns after a step that reads the parameter; draw the "
                "variable before that step")


def _observed_here(instance: _Instance, body: PPBody, w: int) -> bool:
    """Whether the lowering of `instance` makes the observation of its output `w` that
    its caller asked for: unless no observation was asked for, or the weight of a cone
    removed by rule 2 or passed into a call includes it."""
    context = instance.contexts[body.outputs.index(w)]
    return context is not READ and context is not UNREAD and w not in instance.accounted


def _read_params(v: Value) -> list[Param]:
    """The parameters `v` is computed from, opaque or not."""
    return v.params if isinstance(v, Opaque) else _params_of([v])


def _params_of(values) -> list[Param]:
    """The parameters `values` depend on, in order of first appearance."""
    found: dict[Param, None] = {}
    for v in values:
        if isinstance(v, Poly):
            found.update((p, None) for p in v.params())
        elif isinstance(v, Linear):
            found.update((p, None) for p in sorted(v.coefficients, key=lambda q: q.index))
        elif isinstance(v, (Point, Table)):
            found.update((p, None) for p in _sticks_read(v))
    return list(found)


def _wide(params: list[Param]) -> list[Param]:
    """Those of `params` whose rule has more than one point, so an index of wires; a
    sampled parameter has no rule and no index."""
    return [p for p in params if (p.rule is not None or p.by_choice is not None)
            and p.index_bits]


def eliminated_program(program: PPProgram,
                       describe: Callable[[int, int], str] = (
                           lambda b, j: f"the step at position {j} of body {b}")
                       ) -> Program:
    """The DPP program with the semantics of `program`, a PP whose main body has a
    discrete interface, by rules 1 to 3.  `describe` says what a message calls the draw or
    coin flip at a body and an op position.

    Raises `ExactInferenceInfeasible` for a coin flip the rules do not cover, naming it,
    and `ValueError` for a main body with a continuous input or output.
    """
    from pylea.pp.selections import rewritten

    root = program.main
    assert isinstance(root, PPBody)
    kinds = kinds_of(root)
    if any(isinstance(kinds[w], (Scalar, Simplex)) for w in root.inputs + root.outputs):
        raise ValueError("elimination needs a PP whose inputs and outputs are discrete")
    rewrite = rewritten(program, describe, ExactInferenceInfeasible)
    program, describe = rewrite.program, rewrite.describe
    eliminator = _Eliminator(program, describe)
    eliminator.guards = rewrite.guards
    instance, _ = eliminator.analyse(program.root, [None] * len(root.inputs))
    eliminator.decide(instance)
    eliminator.bases(instance)
    eliminator.forms(instance)
    eliminator.rules()
    lowering = _Lowering(eliminator)
    top, _ = lowering.lower(instance, [])
    return intern(Program(tuple(lowering.table), top))


# The largest magnitude of the logarithm of the weight one observation of a constant carries;
# a factor beyond it, as many observations of rare events give, is split into several.
_LARGEST_LOG = 690.0

# The largest degree of a Gamma rate's Gauss rule elimination computes: the rule of degree
# 120, 61 points, took 16 s for Gamma(1.26, 7.17e6 per hour) read within 24 hours, and that
# of degree 200 took 213 s; times whose ratio is not a small integer give degrees beyond.
_MAX_GAMMA_DEGREE = 120

# The most bits of the index of the table of one coin flip or categorical draw, over the
# Gauss rules of the parameters it reads.  Each column is computed in Python from the
# step's Bernstein form: about 11 microseconds per column (a coin flip of three Beta
# parameters, 117649 columns in 1.3 s, laptop, 2026-12-04), so 2**20 columns take about
# 12 s.  Re-measure if `Form.at` or `_Lowering._flip` changes.
_MAX_TABLE_BITS = 20


def _emit_choice_factor(builder: BodyBuilder, logs: list[float],
                        chosen: tuple[int, ...]) -> None:
    """Nothing, having recorded observations whose weights multiply to ``exp(logs[c])`` at
    each pattern `c` of the wires `chosen`: a constant, and tables over the wires split so
    that every entry is a float, as `_emit_factor` splits a constant."""
    finite = [x for x in logs if x != -math.inf]
    if not finite:
        (one,) = builder.emit(Prim.const(1, 1), ())
        builder.emit(Prim.from_matrix(np.array([[0.0, 0.0]])), (one,))
        return
    top = max(finite)
    _emit_factor(builder, top)
    spread = max(top - x for x in finite)
    if spread == 0 and len(finite) == len(logs):
        return
    parts = max(1, math.ceil(spread / _LARGEST_LOG))
    row = np.array([[math.exp((x - top) / parts) if x != -math.inf else 0.0 for x in logs]])
    for _ in range(parts):
        builder.emit(Prim.from_matrix(row), chosen)


def _emit_factor(builder: BodyBuilder, log_factor: float) -> None:
    """Nothing, having recorded observations of a constant whose weights multiply to
    ``exp(log_factor)``, split so that each weight is a float."""
    if log_factor == 0:
        return
    parts = max(1, math.ceil(abs(log_factor) / _LARGEST_LOG))
    each = math.exp(log_factor / parts)
    for _ in range(parts):
        (one,) = builder.emit(Prim.const(1, 1), ())
        builder.emit(Prim.from_matrix(np.array([[0.0, each]])), (one,))
