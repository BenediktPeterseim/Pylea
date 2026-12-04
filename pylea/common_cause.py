"""Common cause failures: groups of components that can fail together from one cause.

A common cause group of `m` members, such as four check valves of one design, is written
as independent coin flips, one per subgroup of the members: a subgroup's coin flip is the
event that exactly its members fail together from a common cause, and a subgroup of one
member is that member failing alone.  The probability `Q_k` of one subgroup depends only
on its size `k`.  A member fails where some subgroup containing it does.  `alpha_factor`,
`mgl`, `beta_factor` and `phi_factor` give `Q_k` by the four models of the Open-PSA
format [1, 2]; each is called inside a DPP or PP and returns the members' failures, a
tuple of `m` `Bool` variables:

    model                                Q_k, the probability of one subgroup of k members
    alpha factor, staggered testing      alpha_k Q / C(m - 1, k - 1)
    alpha factor, non-staggered testing  k alpha_k Q / (C(m - 1, k - 1) alpha_t),
                                             alpha_t = alpha_1 + 2 alpha_2 + ... + K alpha_K
    multiple Greek letters (MGL)         rho_2 ... rho_k (1 - rho_(k+1)) Q / C(m - 1, k - 1),
                                             rho_(K+1) = 0
    beta factor                          (1 - beta) Q for k = 1, beta Q for k = m
    phi factor                           phi_k Q

`Q`, the argument `total`, is a member's total failure probability: for the alpha factor
and MGL models, the probabilities of the subgroups containing one member sum to it.  The
factors are given for the sizes 1 to `K`, or 2 to `K` for MGL, with ``K <= m``; larger
subgroups have probability 0 and are left out.

**The two alpha factor models.**  An alpha factor `alpha_k` is the fraction of failure
events that involve exactly `k` members; how it relates to `Q` depends on how the members
were tested when the data were collected, all at once or one at a time, staggered.  The
NRC's estimates of alpha factors assume staggered testing [3], and the Open-PSA format
defines its alpha factor model by the non-staggered formula [2], so `alpha_factor` takes
`testing` without a default.

**Parameters.**  `total` and the factors are numbers, or, inside a PP, continuous
variables: each a `Probability`, or the factors one ``Probabilities[E]`` point whose
elements are the sizes in order, as drawn by
`pylea.syntax.continuous.Probabilities.dirichlet`, the distribution the NRC gives alpha
factors in [3].  Every `Q_k` is then a product of parameters, which elimination covers,
except in the non-staggered model, whose division by ``alpha_t`` is read through `map`, so
that its factors are sampled by the batched evaluation.

**Names.**  Each call is a call of a DPP, or of a PP where a variable is passed, named
after the model, so that its variables have names through the call: ``events[(0, 2)]``,
the coin flip of the subgroup of members 0 and 2, or ``events[('a', 'c')]`` where the
members are given names, and ``probability[k]``, the probability of a subgroup of `k`
members where it is a variable.  `pylea.syntax.importance` measures them.

The accumulator check valves of a pressurised water reactor form a group of four, and
the reactor fails to inject coolant where at least three of them fail to open.  The
industry data give ``Beta(0.5, 44800)`` for the probability that a check valve fails to
open [4], and the NRC's alpha factors of check valves failing to open in a group of four
are Dirichlet distributed with concentrations 92.68, 1.260, 0.4024 and 0.2315 [3].  At
their means:

    >>> from pylea import DPP, Bool, at_least, prob
    >>> concentrations = [92.68, 1.260, 0.4024, 0.2315]
    >>> @DPP
    ... def injection_fails() -> Bool:
    ...     means = [a / sum(concentrations) for a in concentrations]
    ...     valves = alpha_factor(4, 0.5 / (0.5 + 44800), means, testing="staggered")
    ...     return at_least(3, valves)
    >>> print(f"{prob(injection_fails):.4e}")
    9.0642e-08

With the distributions themselves, the valves' failures are dependent through the
parameters they share:

    >>> from pylea import PP, Enum, Probability, Probabilities
    >>> class Size(Enum):
    ...     elements = [1, 2, 3, 4]
    >>> @PP
    ... def injection_fails_uncertain() -> Bool:
    ...     q = Probability.beta(0.5, 44800)
    ...     alpha = Probabilities.dirichlet(Size, [92.68, 1.260, 0.4024, 0.2315])
    ...     valves = alpha_factor(4, q, alpha, testing="staggered")
    ...     return at_least(3, valves)
    >>> print(f"{prob(injection_fails_uncertain):.4e}")
    9.0655e-08

[1] The Open-PSA model exchange format, chapter "Meta-logical layer", section "Common
cause groups".  https://open-psa.github.io/mef/

[2] The Open-PSA model exchange format, version 2.0d, 2008, and SCRAM's implementation of
its alpha factor model, which divides by ``alpha_t`` as above.
https://github.com/rakhimov/scram

[3] Z. Ma, K. J. Kvarfordt.  CCF parameter estimations, 2020 update.  Idaho National
Laboratory, INL/EXT-21-62940, 2021.
https://nrcoe.inl.gov/publicdocs/CCF/ccfparamest2020.pdf

[4] Industry-average performance for components and initiating events at U.S. commercial
nuclear power plants: 2020 update.  Idaho National Laboratory, INL/EXT-21-65055, 2021.
https://nrcoe.inl.gov/publicdocs/AvgPerf/AvgPara2020.pdf
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import reduce
from itertools import combinations
from math import comb, isfinite
from numbers import Real as _Number
from operator import or_
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from pylea.syntax.dpp import DPP, Bool
from pylea.syntax.flip import flip
from pylea.syntax.variable import Continuous, Variable, is_bool, require_definition

if TYPE_CHECKING:
    from pylea.syntax.continuous import Probabilities

__all__ = ["alpha_factor", "mgl", "beta_factor", "phi_factor"]

# A rule gives the probability of one subgroup per size, from the total, the factors in
# order of their sizes, and the ``Probabilities`` point holding them or `None`; numbers give
# numbers, variables give variables.
_Rule = Callable[[Any, list, Any], dict[int, Any]]


def alpha_factor(members: int | Sequence[str], total, factors, *,
                 testing: Literal["staggered", "non-staggered"]) -> tuple[Bool, ...]:
    """The failures of the members of a common cause group under the alpha factor model.

    `members` is their number `m`, at least 2, or their names; `total` is a member's total
    failure probability; `factors` are the alpha factors ``alpha_1, ..., alpha_K`` for the
    subgroup sizes 1 to ``K <= m``, a sequence of numbers or `Probability` variables, or
    one ``Probabilities[E]`` point with `K` elements.  `testing` is ``"staggered"``, the
    model of the NRC's estimates, or ``"non-staggered"``, the Open-PSA format's alpha factor
    model; see the module's documentation for both formulas.

    >>> from pylea import DPP, Bool, prob
    >>> @DPP
    ... def both_pumps_fail() -> Bool:
    ...     a, b = alpha_factor(["a", "b"], 1e-3, [0.97, 0.03], testing="staggered")
    ...     return a & b
    >>> print(f"{prob(both_pumps_fail):.6e}")
    3.094087e-05

    Raises `ValueError` for a `testing` other than the two, for fewer than 2 members, for
    no factors or more than `m`, and for a number outside ``[0, 1]``; `RuntimeError`
    outside a definition.
    """
    require_definition("alpha_factor")
    if testing not in ("staggered", "non-staggered"):
        raise ValueError(f"alpha_factor: testing must be 'staggered' or 'non-staggered'; "
                         f"got {testing!r}")
    labels = _labels(members, "alpha_factor")
    m = len(labels)
    levels = _levels(factors, "alpha_factor")
    _check_count(len(levels), 1, m, "alpha_factor", "alpha factors")
    if testing == "staggered":
        def rule(q, alphas, point):
            return {k: alphas[k - 1] * q * (1 / comb(m - 1, k - 1))
                    for k in range(1, len(alphas) + 1)}
    else:
        def rule(q, alphas, point):
            return {k: share * q for k, share in _shares(m, alphas, point).items()}
    name = "alpha_factor" if testing == "staggered" else "alpha_factor_non_staggered"
    return _group(name, labels, total, factors, levels,
                  [f"alpha_{k}" for k in range(1, len(levels) + 1)], rule)


def mgl(members: int | Sequence[str], total, factors) -> tuple[Bool, ...]:
    """The failures of the members of a common cause group under the multiple Greek
    letters model.

    `members` is their number `m`, at least 2, or their names; `total` is a member's total
    failure probability; `factors` are ``rho_2, ..., rho_K`` for ``2 <= K <= m``, where
    ``rho_k`` is the probability that a failure involving at least ``k - 1`` members
    involves at least `k`: a sequence of numbers or `Probability` variables.

    >>> from pylea import DPP, Bool, prob
    >>> @DPP
    ... def both_pumps_fail() -> Bool:
    ...     a, b = mgl(2, 1e-3, [0.03])
    ...     return a & b
    >>> print(f"{prob(both_pumps_fail):.6e}")
    3.094087e-05

    Raises `ValueError` for fewer than 2 members, for no factors or more than ``m - 1``, and
    for a number outside ``[0, 1]``; `RuntimeError` outside a definition.
    """
    require_definition("mgl")
    labels = _labels(members, "mgl")
    m = len(labels)
    levels = _levels(factors, "mgl", simplex=False)
    _check_count(len(levels), 1, m - 1, "mgl", "factors rho_2, ...")

    def rule(q, rhos, point):
        size = len(rhos) + 1
        probability = {}
        for k in range(1, size + 1):
            p = q
            for rho in rhos[:k - 1]:
                p = rho * p
            if k < size:
                p = (1 - rhos[k - 1]) * p
            probability[k] = p * (1 / comb(m - 1, k - 1))
        return probability
    return _group("mgl", labels, total, factors, levels,
                  [f"rho_{k}" for k in range(2, len(levels) + 2)], rule)


def beta_factor(members: int | Sequence[str], total, beta) -> tuple[Bool, ...]:
    """The failures of the members of a common cause group under the beta factor model:
    each member fails alone with probability ``(1 - beta) total``, and all fail together
    with probability ``beta total``.

    `members` is their number, at least 2, or their names; `beta` is a number or a
    `Probability` variable.

    >>> from pylea import DPP, Bool, prob
    >>> @DPP
    ... def both_pumps_fail() -> Bool:
    ...     a, b = beta_factor(2, 1e-3, 0.03)
    ...     return a & b
    >>> print(f"{prob(both_pumps_fail):.6e}")
    3.094087e-05

    Raises `ValueError` for fewer than 2 members and for a number outside ``[0, 1]``;
    `RuntimeError` outside a definition.
    """
    require_definition("beta_factor")
    labels = _labels(members, "beta_factor")
    m = len(labels)
    if isinstance(beta, (list, tuple)) or _point(beta) is not None:
        raise TypeError("beta_factor: beta is one number or one Probability variable")

    def rule(q, betas, point):
        return {1: (1 - betas[0]) * q, m: betas[0] * q}
    return _group("beta_factor", labels, total, [beta], [beta], ["beta"], rule)


def phi_factor(members: int | Sequence[str], total, factors) -> tuple[Bool, ...]:
    """The failures of the members of a common cause group under the phi factor model, in
    which each subgroup of `k` members fails with probability ``phi_k total``.

    `members` is their number `m`, at least 2, or their names; `factors` are ``phi_1, ...,
    phi_K`` for the subgroup sizes 1 to ``K <= m``, a sequence of numbers or `Probability`
    variables, or one ``Probabilities[E]`` point with `K` elements.

    >>> from pylea import DPP, Bool, prob
    >>> @DPP
    ... def both_pumps_fail() -> Bool:
    ...     a, b = phi_factor(2, 1e-3, [0.97, 0.03])
    ...     return a & b
    >>> print(f"{prob(both_pumps_fail):.6e}")
    3.094087e-05

    Raises `ValueError` for fewer than 2 members, for no factors or more than `m`, and
    for a number outside ``[0, 1]``; `RuntimeError` outside a definition.
    """
    require_definition("phi_factor")
    labels = _labels(members, "phi_factor")
    m = len(labels)
    levels = _levels(factors, "phi_factor")
    _check_count(len(levels), 1, m, "phi_factor", "phi factors")

    def rule(q, phis, point):
        return {k: phis[k - 1] * q for k in range(1, len(phis) + 1)}
    return _group("phi_factor", labels, total, factors, levels,
                  [f"phi_{k}" for k in range(1, len(levels) + 1)], rule)


def _labels(members, where: str) -> tuple:
    """The members' labels: ``0, ..., m - 1`` for a number `m`, or the names given."""
    if isinstance(members, int) and not is_bool(members):
        if members < 2:
            raise ValueError(f"{where}: a common cause group has at least 2 members; "
                             f"got {members}")
        return tuple(range(members))
    if isinstance(members, str) or not isinstance(members, Sequence):
        raise TypeError(f"{where}: members is a number or a sequence of names; got "
                        f"{type(members).__name__}")
    labels = tuple(members)
    if not all(isinstance(x, str) for x in labels):
        raise TypeError(f"{where}: the members' names must be strings")
    if len(set(labels)) != len(labels):
        raise ValueError(f"{where}: the members' names must be distinct; got {labels!r}")
    if len(labels) < 2:
        raise ValueError(f"{where}: a common cause group has at least 2 members; got "
                         f"{len(labels)}")
    return labels


def _point(x) -> Probabilities | None:
    """`x` where it is a ``Probabilities`` point, and `None` otherwise; the module of the
    continuous types is imported only for a continuous `x`."""
    if not isinstance(x, Continuous):
        return None
    from pylea.syntax.continuous import Probabilities
    return x if isinstance(x, Probabilities) else None


def _levels(factors, where: str, simplex: bool = True) -> list:
    """The factors in order of their sizes: the numbers or variables of a sequence, or the
    components of a ``Probabilities[E]`` point, in the order of `E`'s elements."""
    point = _point(factors)
    if point is not None:
        if not simplex:
            raise TypeError(f"{where}: the factors are a sequence; a Probabilities point "
                            "holds factors that sum to 1, which these do not")
        over = type(point).over
        if type(point).parents or over is None:
            raise TypeError(f"{where}: the factors are one point of a simplex, not a table")
        return [point[e] for e in over.elements]
    if isinstance(factors, (str, Variable)) or not isinstance(factors, Sequence):
        raise TypeError(f"{where}: the factors are a sequence of numbers or Probability "
                        f"variables, or a Probabilities point; got {type(factors).__name__}")
    return list(factors)


def _check_count(n: int, low: int, high: int, where: str, what: str) -> None:
    """Nothing if ``low <= n <= high``; `ValueError` otherwise."""
    if not low <= n <= high:
        raise ValueError(f"{where}: {low} to {high} {what} for this group; got {n}")


def _number(x, where: str) -> float:
    """`x` as a float, checked to lie within ``[0, 1]``."""
    if is_bool(x) or not isinstance(x, _Number):
        raise TypeError(f"{where}: expected a number or a Probability variable; got "
                        f"{type(x).__name__}")
    value = float(x)
    if not (isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError(f"{where}: {value!r} is not a probability")
    return value


def _shares(m: int, alphas: list, point: Probabilities | None) -> dict[int, Any]:
    """Per size `k`, ``k alpha_k / (C(m - 1, k - 1) alpha_t)`` of the non-staggered alpha
    factor model: a number where every alpha factor is one, and otherwise a `map` of the
    factors, whose quotient interval arithmetic would not bound; `point` is the
    ``Probabilities`` point holding the factors, or `None`."""
    sizes = range(1, len(alphas) + 1)

    def shares(values: list[float]) -> dict[int, float]:
        weighted = sum(k * a for k, a in zip(sizes, values))
        if weighted <= 0.0:
            raise ValueError("alpha_factor: the alpha factors are all 0")
        return {k: k * values[k - 1] / (comb(m - 1, k - 1) * weighted) for k in sizes}

    if not any(isinstance(a, Continuous) for a in alphas):
        return shares(alphas)
    from pylea.syntax.continuous import Probability, mapped
    if point is not None:
        over = type(point).over
        assert over is not None
        elements = over.elements
        return {k: point.map(lambda values, k=k: shares([values[e] for e in elements])[k],
                             data_type=Probability)
                for k in sizes}
    return {k: mapped(lambda *values, k=k: shares(list(values))[k], *alphas,
                      data_type=Probability)
            for k in sizes}


# The programs made so far, so that groups of one kind share their callee: a DPP per
# model, members and probabilities, a PP per model, members and types of the arguments.
_PROGRAMS: dict[tuple, DPP | Any] = {}
# The record types of the factors, one per model and fields, so that every call of a PP
# passes the record type the PP was made with.
_RECORDS: dict[tuple, type] = {}


def _group(model: str, labels: tuple, total, factors, levels: list, fields: list[str],
           rule: _Rule) -> tuple[Bool, ...]:
    """The members' failures, by a call of the program of `model` for these members, made
    or taken from `_PROGRAMS`: a DPP where `total` and `levels` are numbers, with the
    probabilities of the subgroups as constants, and otherwise a PP of `total` and the
    factors, `factors` itself where it is a ``Probabilities`` point and else a record of
    the `fields`."""
    m = len(labels)
    variables = isinstance(total, Continuous) or any(isinstance(x, Continuous) for x in levels)
    if not variables:
        q = _number(total, f"{model}: total")
        values = [_number(x, f"{model}: {f}") for x, f in zip(levels, fields)]
        probability = {k: float(p) for k, p in rule(q, values, None).items()}
        key = (model, labels, tuple(sorted(probability.items())))
        program = _PROGRAMS.get(key)
        if program is None:
            program = _PROGRAMS[key] = _dpp(model, labels, probability)
        return program()

    from pylea.syntax.continuous import Probability
    from pylea.syntax.pp import PP
    if not isinstance(total, Continuous):
        total = Probability.const(_number(total, f"{model}: total"))
    simplex = _point(factors) is not None
    if simplex:
        argument, factor_type = factors, type(factors)
    else:
        record = _RECORDS.get((model, tuple(fields)))
        if record is None:
            record = _RECORDS[model, tuple(fields)] = NamedTuple(
                f"{_title(model)}Factors",
                [(f, Probability) for f in fields])  # pyright: ignore[reportArgumentType]
        argument = record._make(
            x if isinstance(x, Continuous) else Probability.const(_number(x, f"{model}: {f}"))
            for x, f in zip(levels, fields))
        factor_type = record
    key = (model, labels, tuple(fields), simplex,
           factor_type if simplex else None)
    program = _PROGRAMS.get(key)
    if program is None:
        program = _PROGRAMS[key] = _pp(PP, model, labels, factor_type, simplex, rule)
    return program(total, argument)


def _title(model: str) -> str:
    """`model` in the form of a class name: ``alpha_factor`` to ``AlphaFactor``."""
    return "".join(part.capitalize() for part in model.split("_"))


def _failures(labels: tuple, events: dict) -> tuple:
    """Per member, the OR of the coin flips of the subgroups containing it."""
    return tuple(reduce(or_, [e for subgroup, e in events.items() if label in subgroup])
                 for label in labels)


def _dpp(model: str, labels: tuple, probability: dict[int, float]) -> DPP:
    """The DPP without inputs returning the failures of the members `labels`, each
    subgroup of size `k` a coin flip with probability ``probability[k]``; sizes whose
    probability is 0 have no subgroups, which leaves the semantics unchanged."""
    def group():
        events = {subgroup: flip(probability[len(subgroup)])
                  for k in sorted(probability) if probability[k] > 0.0
                  for subgroup in combinations(labels, k)}
        return _failures(labels, events)

    group.__annotations__ = {"return": tuple[(Bool,) * len(labels)]}
    return DPP(group, model)


def _pp(pp: type, model: str, labels: tuple, factor_type: type, simplex: bool,
        rule: _Rule):
    """The PP of a member's total failure probability and the factors, of type
    `factor_type`, returning the failures of the members `labels`."""
    def group(total, factors):
        levels = ([factors[e] for e in type(factors).over.elements] if simplex
                  else list(factors))
        probability = rule(total, levels, factors if simplex else None)
        events = {subgroup: flip(probability[len(subgroup)])
                  for k in sorted(probability)
                  for subgroup in combinations(labels, k)}
        return _failures(labels, events)

    from pylea.syntax.continuous import Probability
    group.__annotations__ = {"total": Probability, "factors": factor_type,
                             "return": tuple[(Bool,) * len(labels)]}
    return pp(group, model)
