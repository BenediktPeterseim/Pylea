"""Gauss rules: the discrete distributions with the fewest points and given moments.

A parameter whose basis function `u` is read by coin flips of total degree `m` in `u`
enters the semantics of a PP only through the first `m` moments of the law of `u`
(`pylea.pp.eliminate`).  The Gauss rule with ``n = ceil((m + 1) / 2)`` points has
these moments [1, 2]: points ``u_j`` in ``[0, 1]`` with positive weights ``w_j`` such that
``sum_j w_j u_j**k`` is the `k`-th moment of `u` for every ``k < 2 n``.  The points are
the zeros of the orthogonal polynomial of degree `n` of the law of `u`, and the weights
those of its Christoffel function.

    >>> rule = beta_rule(1.0, 1.0, degree=3)        # u uniform on [0, 1], two points
    >>> [round(float(u), 6) for u in rule.points], [round(float(w), 6) for w in rule.weights]
    ([0.211325, 0.788675], [0.5, 0.5])

A `Rule` holds the points, their complements ``1 - u_j`` and the weights in log space,
each to relative accuracy: a probability of 1e-9 and one of ``1 - 1e-9`` both keep their
digits, which a complement computed by subtraction would lose.

**Every rule is checked before it is returned.**  Its Bernstein moments of degree `m`,
``sum_j w_j u_j**k (1 - u_j)**(m - k)`` for ``k = 0, ..., m``, are compared with those of
the prior to a relative error of `TOLERANCE`.  For every coin flip elimination covers, the
semantics is a combination with non-negative coefficients of these moments, so this
bounds the relative error the rule adds to any answer by the same amount.

* `beta_rule` is for a parameter drawn from ``Beta(a, b)`` and read through itself, and
  for each stick of a Dirichlet parameter.  It is computed in float64 from the recurrence
  coefficients of the Jacobi polynomials, written as quotients of sums of positive terms;
  the points are refined by Newton's method, the weights computed in log space, and the
  complements are the points of ``Beta(b, a)``.  The prior's Bernstein moments are
  products of ratios of positive numbers, accurate in float64.  A rule failing its check
  is computed again in 80-digit arithmetic.
* `gamma_rule` is for a rate drawn from ``Gamma(shape, rate)`` and read through the
  probability ``u = 1 - exp(-time * lam)`` of a failure within `time`.  The moments of `u`
  are alternating sums that cancel, so the rule is computed with mpmath at a precision
  raised until it passes its check, and the check encloses the prior's Bernstein moments
  by interval arithmetic.

Rules are kept per prior and degree.

[1] G. H. Golub, J. H. Welsch.  Calculation of Gauss quadrature rules.  *Mathematics of
Computation* 23(106), 1969.

[2] W. Gautschi.  *Orthogonal Polynomials: Computation and Approximation*.  Oxford
University Press, 2004.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
from scipy.linalg import eigh_tridiagonal

# The largest relative error of a rule's Bernstein moments that its check accepts.  The
# float64 rules of eight Beta priors, from Beta(0.5, 0.5) to Beta(0.5, 1.66e5), have these
# moments within 1.1e-13 of 80-digit arithmetic up to degree 120, so this leaves a margin
# of about 10; a change of the float64 method needs this measured again.
TOLERANCE = 1e-12

# The precisions, in decimal digits, at which a Gamma rule is tried in turn.  The rule of
# Gamma(1.26, 7.17e6 per hour) read within 24 hours at 31 points needs 400.
_DIGITS = (50, 100, 200, 400, 800, 1600)


class Rule(NamedTuple):
    """The points ``u_j`` of a Gauss rule, their complements ``1 - u_j`` and the logarithms
    of their weights, as float64 arrays of equal length."""

    points: np.ndarray
    complements: np.ndarray
    log_weights: np.ndarray

    @property
    def weights(self) -> np.ndarray:
        """The weights ``w_j``, which are positive and sum to 1."""
        return np.exp(self.log_weights)


def dirichlet_sticks(concentrations: tuple[float, ...]) -> list[tuple[float, float]]:
    """The Beta priors ``(a_k, b_k)`` of the sticks of a Dirichlet distribution: a point
    ``w`` of the simplex is ``w_1 = V_1`` and ``w_k = V_k (1 - V_1) ... (1 - V_{k-1})``
    with independent ``V_k ~ Beta(c_k, c_{k+1} + ... + c_K)``, so that a categorical draw
    is a sequence of coin flips, the `k`-th reading ``V_k`` alone.

        >>> dirichlet_sticks((5.0, 4.0, 1.0))
        [(5.0, 5.0), (4.0, 1.0)]
    """
    return [(c, math.fsum(concentrations[k + 1:]))
            for k, c in enumerate(concentrations[:-1])]


class RuleNotCertified(ArithmeticError):
    """Raised where no rule with the stated accuracy was found."""


def points_for(degree: int) -> int:
    """The number of points of the rule exact up to `degree`, ``ceil((degree + 1) / 2)``.

        >>> [points_for(m) for m in (0, 1, 2, 3, 4)]
        [1, 1, 2, 2, 3]
    """
    return max(1, (degree + 2) // 2)


# -- Beta priors, in float64 ------------------------------------------------------------

def _coefficients(a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Recurrence coefficients ``alpha_k, beta_k``, ``k < n``, of the monic orthogonal
    polynomials of ``Beta(a, b)`` on ``[0, 1]``, ``u p_k = p_{k+1} + alpha_k p_k +
    beta_k p_{k-1}``, each a quotient of sums of positive terms."""
    al, be = b - 1.0, a - 1.0          # Jacobi weight (1 - x)**al (1 + x)**be, x = 2u - 1
    t = al + be
    k = np.arange(n, dtype=float)
    s = 2 * k + t
    # alpha_k = (1 + A_k) / 2 with A_k the Jacobi coefficient; the numerator of 1 + A_k is
    # s (s + 2) + be**2 - al**2 = 4k**2 + 4k t + 4k + 2 t (be + 1): positive terms only.
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = (2 * k**2 + 2 * k * t + 2 * k + t * (be + 1)) / (s * (s + 2))
    alpha[0] = a / (a + b)
    beta = np.ones(n)
    kk = np.arange(1, n, dtype=float)
    ss = 2 * kk + t
    with np.errstate(divide="ignore", invalid="ignore"):
        beta[1:] = kk * (kk + al) * (kk + be) * (kk + t) / (ss**2 * (ss + 1) * (ss - 1))
    if n > 1:
        # k = 1 with the factor 1 + t cancelled, which is 0 / 0 for t = -1.
        beta[1] = (1 + al) * (1 + be) / ((2 + t) ** 2 * (3 + t))
    return alpha, beta


def _newton(u: np.ndarray, alpha: np.ndarray, beta: np.ndarray, n: int) -> np.ndarray:
    """`u` refined by three Newton steps on the monic polynomial of degree `n`, evaluated
    by the recurrence with a scale per step."""
    for _ in range(3):
        p0, p1 = np.zeros_like(u), np.ones_like(u)
        d0, d1 = np.zeros_like(u), np.zeros_like(u)
        for k in range(n):
            p2 = (u - alpha[k]) * p1 - beta[k] * p0 if k > 0 else (u - alpha[k]) * p1
            d2 = p1 + (u - alpha[k]) * d1 - (beta[k] * d0 if k > 0 else 0.0)
            m = np.maximum(np.abs(p2), np.abs(p1))
            m[m == 0] = 1.0
            p0, p1, d0, d1 = p1 / m, p2 / m, d1 / m, d2 / m
        u = u - p1 / d1
    return u


def _points(a: float, b: float, n: int) -> np.ndarray:
    """The points of the `n`-point rule of ``Beta(a, b)``, in increasing order."""
    alpha, beta = _coefficients(a, b, n)
    start = eigh_tridiagonal(alpha, np.sqrt(beta[1:]))[0] if n > 1 else alpha.copy()
    return _newton(start, alpha, beta, n)


def _log_weights(u: np.ndarray, alpha: np.ndarray, beta: np.ndarray, n: int) -> np.ndarray:
    """The logarithms of the Christoffel weights ``1 / sum_k p_k(u_j)**2`` over the
    orthonormal polynomials ``p_0, ..., p_{n-1}``, evaluated with a running scale."""
    sq = np.sqrt(beta)
    logs = np.zeros((n, len(u)))
    prev, cur, scale = np.zeros(len(u)), np.ones(len(u)), np.zeros(len(u))
    for k in range(n - 1):
        nxt = ((u - alpha[k]) * cur - (sq[k] * prev if k > 0 else 0.0)) / sq[k + 1]
        prev, cur = cur, nxt
        big = np.maximum(np.abs(cur), np.abs(prev))
        big[big == 0] = 1.0
        prev, cur, scale = prev / big, cur / big, scale + np.log(big)
        with np.errstate(divide="ignore"):
            logs[k + 1] = np.log(np.abs(cur)) + scale
    top = logs.max(axis=0)
    return -(2 * top + np.log(np.exp(2 * (logs - top)).sum(axis=0)))


def _beta_float64(a: float, b: float, n: int) -> Rule:
    """The `n`-point rule of ``Beta(a, b)`` in float64."""
    alpha, beta = _coefficients(a, b, n)
    u = _points(a, b, n)
    return Rule(u, _points(b, a, n)[::-1].copy(), _log_weights(u, alpha, beta, n))


def _beta_digits(a: float, b: float, n: int, digits: int = 80) -> Rule:
    """The `n`-point rule of ``Beta(a, b)`` from the eigenvalues and eigenvectors of its
    Jacobi matrix in `digits`-digit arithmetic, rounded to float64."""
    import mpmath as mp

    with mp.workdps(digits):
        al, be = mp.mpf(b) - 1, mp.mpf(a) - 1
        jacobi = mp.zeros(n, n)
        for k in range(n):
            s = 2 * k + al + be
            jacobi[k, k] = ((be**2 - al**2) / (s * (s + 2)) if s != 0
                            else (be - al) / (al + be + 2))
            if k >= 1:
                off = (4 * (1 + al) * (1 + be) / ((2 + al + be) ** 2 * (3 + al + be))
                       if k == 1 else
                       4 * k * (k + al) * (k + be) * (k + al + be) / (s**2 * (s + 1) * (s - 1)))
                jacobi[k, k - 1] = jacobi[k - 1, k] = mp.sqrt(off)
        values, vectors = mp.eigsy(jacobi)
        order = sorted(range(n), key=lambda j: values[j])
        weights = [vectors[0, j] ** 2 for j in order]
        total = mp.fsum(weights)
        return Rule(np.array([float((1 + values[j]) / 2) for j in order]),
                    np.array([float((1 - values[j]) / 2) for j in order]),
                    np.array([float(mp.log(w / total)) for w in weights]))


def _beta_bernstein(a: float, b: float, degree: int) -> np.ndarray:
    """``log E[u**k (1 - u)**(degree - k)]`` for ``u ~ Beta(a, b)``, ``k = 0, ...,
    degree``: sums of logarithms of the ratios ``(a + i) / (a + b + i)`` and ``(b + j) /
    (a + b + k + j)``, each accurate to a rounding."""
    out = np.empty(degree + 1)
    for k in range(degree + 1):
        i = np.arange(k, dtype=float)
        j = np.arange(degree - k, dtype=float)
        out[k] = (np.log((a + i) / (a + b + i)).sum()
                  + np.log((b + j) / (a + b + k + j)).sum())
    return out


def _rule_bernstein(rule: Rule, degree: int) -> np.ndarray:
    """``log sum_j w_j u_j**k (1 - u_j)**(degree - k)`` for ``k = 0, ..., degree``."""
    with np.errstate(divide="ignore"):
        log_u, log_c = np.log(rule.points), np.log(rule.complements)
    out = np.empty(degree + 1)
    for k in range(degree + 1):
        terms = rule.log_weights + k * log_u + (degree - k) * log_c
        top = terms.max()
        out[k] = top + math.log(np.exp(terms - top).sum())
    return out


def _within(rule: Rule, exact_logs: np.ndarray, degree: int) -> bool:
    """Whether every Bernstein moment of `rule` is within `TOLERANCE` of the logarithm
    given, relative to it."""
    if not (np.all(rule.points >= 0) and np.all(rule.complements >= 0)
            and np.all(np.isfinite(rule.log_weights))):
        return False
    errors = np.abs(np.expm1(_rule_bernstein(rule, degree) - exact_logs))
    return bool(np.all(errors <= TOLERANCE))


@lru_cache(maxsize=None)
def beta_rule(a: float, b: float, degree: int) -> Rule:
    """The Gauss rule exact up to `degree` for ``u ~ Beta(a, b)``, checked as the module
    docstring says.  Raises `RuleNotCertified` where neither float64 nor 80-digit
    arithmetic gives a rule passing the check."""
    n = points_for(degree)
    exact = _beta_bernstein(a, b, degree)
    rule = _beta_float64(a, b, n)
    if _within(rule, exact, degree):
        return rule
    rule = _beta_digits(a, b, n)
    if _within(rule, exact, degree):
        return rule
    raise RuleNotCertified(f"no Gauss rule of {n} points for Beta({a}, {b}) has Bernstein "
                           f"moments of degree {degree} within {TOLERANCE} of the prior's")


# -- Gamma priors read through 1 - exp(-time * lam), in extended precision ---------------

def _gamma_moments(shape, rate, time, count: int) -> list:
    """``E[u**k]``, ``k < count``, for ``u = 1 - exp(-time * lam)``, ``lam ~ Gamma(shape,
    rate)``, at the working precision of mpmath: ``sum_i (-1)**i C(k, i) (1 + i time /
    rate)**(-shape)``."""
    import mpmath as mp

    laplace = [(1 + i * mp.mpf(time) / mp.mpf(rate)) ** (-mp.mpf(shape))
               for i in range(count)]
    return [mp.fsum((-1) ** i * math.comb(k, i) * laplace[i] for i in range(k + 1))
            for k in range(count)]


def _chebyshev(moments: list, n: int) -> tuple[list, list] | None:
    """The recurrence coefficients ``alpha_k, beta_k``, ``k < n``, from ``2 n`` moments by
    Chebyshev's algorithm [2, Algorithm 2.1], at the working precision; `None` where a
    ``beta_k`` is not positive, which the precision being too low causes."""
    import mpmath as mp

    sig_prev = [mp.mpf(0)] * (2 * n)
    sig = list(moments)
    alpha = [moments[1] / moments[0]]
    beta = [moments[0]]
    for k in range(1, n):
        new = [mp.mpf(0)] * (2 * n)
        for l in range(k, 2 * n - k):
            new[l] = sig[l + 1] - alpha[k - 1] * sig[l] - beta[k - 1] * sig_prev[l]
        if new[k] <= 0:
            return None
        alpha.append(new[k + 1] / new[k] - sig[k] / sig[k - 1])
        beta.append(new[k] / sig[k - 1])
        sig_prev, sig = sig, new
    return alpha, beta


def _gamma_digits(shape, rate, time, n: int, digits: int) -> Rule | None:
    """The `n`-point rule for the failure probability within `time` of a rate drawn from
    ``Gamma(shape, rate)``, in `digits`-digit arithmetic; `None` where the precision is
    too low for the recurrence."""
    import mpmath as mp

    with mp.workdps(digits):
        found = _chebyshev(_gamma_moments(shape, rate, time, 2 * n), n)
        if found is None:
            return None
        alpha, beta = found
        jacobi = mp.zeros(n, n)
        for k in range(n):
            jacobi[k, k] = alpha[k]
            if k >= 1:
                jacobi[k, k - 1] = jacobi[k - 1, k] = mp.sqrt(beta[k])
        values, vectors = mp.eigsy(jacobi)
        order = sorted(range(n), key=lambda j: values[j])
        weights = [vectors[0, j] ** 2 for j in order]
        total = mp.fsum(weights)
        if any(not 0 <= values[j] <= 1 for j in order):
            return None
        return Rule(np.array([float(values[j]) for j in order]),
                    np.array([float(1 - values[j]) for j in order]),
                    np.array([float(mp.log(w / total)) for w in weights]))


def _gamma_certified(rule: Rule, shape, rate, time, degree: int, digits: int) -> bool:
    """Whether every Bernstein moment of `rule` lies within `TOLERANCE`, relative, of the
    prior's, both enclosed by interval arithmetic at `digits` digits."""
    import mpmath as mp

    iv = mp.iv
    saved = iv.dps
    iv.dps = digits
    try:
        return _gamma_enclosed(rule, shape, rate, time, degree)
    finally:
        iv.dps = saved


def _gamma_enclosed(rule: Rule, shape, rate, time, degree: int) -> bool:
    """`_gamma_certified` at the precision set.  Two intervals that overlap compare as
    `None` in mpmath, so every decision compares endpoints, which are single points."""
    import mpmath as mp

    iv: Any = mp.iv                 # the type stubs of mpmath do not describe intervals
    shape_, rate_, time_ = iv.mpf(shape), iv.mpf(rate), iv.mpf(time)
    laplace = [(1 + j * time_ / rate_) ** (-shape_) for j in range(degree + 1)]
    points = [iv.mpf(float(u)) for u in rule.points]
    complements = [iv.mpf(float(c)) for c in rule.complements]
    weights = [iv.exp(iv.mpf(float(w))) for w in rule.log_weights]
    tolerance = iv.mpf(TOLERANCE)
    for k in range(degree + 1):
        # E[u**k v**(degree - k)] with v = 1 - u = exp(-time * lam), u**k expanded.
        exact: Any = sum(((-1) ** i * math.comb(k, i) * laplace[i + degree - k]
                          for i in range(k + 1)), iv.mpf(0))
        if not exact.a > 0:
            return False
        ruled: Any = sum((w * u ** k * c ** (degree - k)
                          for w, u, c in zip(weights, points, complements)), iv.mpf(0))
        if not abs(ruled - exact).b <= (tolerance * exact.a).a:
            return False
    return True


@lru_cache(maxsize=None)
def gamma_rule(shape: float, rate: float, time: float, degree: int) -> Rule:
    """The Gauss rule exact up to `degree` for the probability ``u = 1 - exp(-time *
    lam)`` that a failure with rate ``lam ~ Gamma(shape, rate)`` occurs within `time`,
    checked by interval arithmetic as the module docstring says.  Raises
    `RuleNotCertified` where no precision up to 1600 digits gives one."""
    n = points_for(degree)
    for digits in _DIGITS:
        rule = _gamma_digits(shape, rate, time, n, digits)
        if rule is not None and _gamma_certified(rule, shape, rate, time, degree, digits):
            return rule
    raise RuleNotCertified(f"no Gauss rule of {n} points for 1 - exp(-{time} lam), lam ~ "
                           f"Gamma({shape}, {rate}), has Bernstein moments of degree "
                           f"{degree} within {TOLERANCE} of the prior's")
