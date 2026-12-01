"""Elimination of parameters against integration over them, computed independently of the
Gauss rules: at fixed parameter values a PP is a DPP (`pylea.pp.reference`), whose
semantics is a polynomial of known degree in each parameter's basis function, so it is
interpolated at Chebyshev points and integrated against the prior's closed-form
moments."""
import itertools
import math

import numpy as np
import pytest

from pylea import (DPP, PP, Bool, Enum, ExactInferenceInfeasible, Phi, Probabilities,
                   Probability, Rate, Real, UInt, count, exp, flip, log, maximum, minimum,
                   observe, prob)
from pylea.ir.prim import Prim
from pylea.ir.reference import semantics
from pylea.pp.eliminate import eliminated_program
from pylea.pp.ir import (Apply, Constant, Draw, Flip, Operation, PPBodyBuilder,
                         PPProgram)
from pylea.pp.priors import Beta, Dirichlet, Gamma, Uniform
from pylea.pp.reference import fixed, parameters


class Party(Enum):
    elements = ("con", "lab", "lib")


# -- the oracle ---------------------------------------------------------------------------

def _variables(prior, time: float) -> list[tuple[str, tuple]]:
    """The basis variables of one draw: one for a Beta or a Gamma prior, one per stick of
    a Dirichlet prior, each with what its moments need."""
    if isinstance(prior, Beta):
        return [("beta", (prior.a, prior.b))]
    if isinstance(prior, Uniform):
        return [("beta", (1.0, 1.0))]
    if isinstance(prior, Gamma):
        return [("gamma", (prior.shape, prior.rate, time))]
    c = prior.concentrations
    return [("beta", (c[k], sum(c[k + 1:]))) for k in range(len(c) - 1)]


def _moment(kind: str, args: tuple, k: int) -> float:
    if kind == "beta":
        a, b = args
        return math.prod((a + i) / (a + b + i) for i in range(k))
    shape, rate, time = args
    return math.fsum((-1) ** i * math.comb(k, i) * (rate / (rate + i * time)) ** shape
                     for i in range(k + 1))


def _value(prior, us: list[float], time: float):
    """The draw's value at the basis values `us`."""
    if isinstance(prior, Beta):
        return us[0]
    if isinstance(prior, Uniform):
        return prior.low + (prior.high - prior.low) * us[0]
    if isinstance(prior, Gamma):
        return -math.log1p(-us[0]) / time
    w, rest = [], 1.0
    for u in us:
        w.append(rest * u)
        rest *= 1 - u
    return w + [rest]


def _semantics_at(pp: PP, values: list) -> np.ndarray:
    """The semantics of `pp` with its draws fixed to `values`, by the exact engine of
    DPPs on the DPP that fixing them leaves (`pylea.pp.reference.fixed`)."""
    fixed_dpp = DPP._from_program(fixed(pp.program(), values), pp.input_types(),
                                  pp.output_types(), pp.name())
    matrix, log_scale = fixed_dpp.matrix()
    return np.asarray(matrix) * math.exp(log_scale)


def integrated(pp: PP, degrees: int | list[int], time: float = 1.0) -> np.ndarray:
    """The semantics of `pp` with every draw integrated against its prior, where the
    semantics is a polynomial of degree at most ``degrees[i]`` in basis variable `i`
    (``u`` for a Beta parameter and each stick, ``1 - exp(-time lam)`` for a Gamma rate),
    the variables in the order of the draws."""
    program = pp.program()
    priors = parameters(program)
    variables = [v for prior in priors for v in _variables(prior, time)]
    if isinstance(degrees, int):
        degrees = [degrees] * len(variables)
    assert len(degrees) == len(variables)
    nodes = [0.5 - 0.5 * np.cos((2 * np.arange(d + 1) + 1) * np.pi / (2 * d + 2))
             for d in degrees]
    shape = tuple(d + 1 for d in degrees)
    grid = None
    for index in itertools.product(*(range(n) for n in shape)):
        us = [float(nodes[axis][i]) for axis, i in enumerate(index)]
        values, at = [], 0
        for prior in priors:
            n = len(_variables(prior, time))
            values.append(_value(prior, us[at:at + n], time))
            at += n
        s = _semantics_at(pp, values)
        if grid is None:
            grid = np.zeros(shape + s.shape)
        grid[index] = s
    assert grid is not None
    # Monomial coefficients along each axis, then the moments.
    coefficients = grid
    for axis, d in enumerate(degrees):
        vandermonde = np.vander(nodes[axis], d + 1, increasing=True)
        moved = np.moveaxis(coefficients, axis, 0)
        solved = np.linalg.solve(vandermonde, moved.reshape(d + 1, -1))
        coefficients = np.moveaxis(solved.reshape(moved.shape), 0, axis)
    result = np.zeros(coefficients.shape[len(variables):])
    for index in itertools.product(*(range(n) for n in shape)):
        weight = math.prod(_moment(kind, args, k) for (kind, args), k
                           in zip(variables, index))
        result += weight * coefficients[index]
    return result


def eliminated_semantics(pp: PP) -> np.ndarray:
    """The semantics of the eliminated DPP, by the exact engine."""
    matrix, log_scale = pp.eliminated().matrix()
    return np.asarray(matrix) * math.exp(log_scale)


# -- the rules ----------------------------------------------------------------------------

def test_a_parameter_read_once_becomes_its_mean():
    @PP
    def once() -> Bool:
        return flip(Probability.beta(2.48, 7220))

    np.testing.assert_allclose(eliminated_semantics(once).ravel(),
                               [7220 / 7222.48, 2.48 / 7222.48], rtol=1e-14)
    program = once.eliminated().program()
    assert all(not isinstance(op.callee, Prim) or op.callee.tag.name != "MATRIX"
               or op.callee.in_bits == 0 for b in program.bodies for op in b.ops)


def test_the_number_of_successes_of_a_shared_parameter_is_beta_binomial():
    a, b, m = 2.0, 5.0, 6

    class Count(UInt):
        width = 3

    @PP
    def successes() -> Count:
        theta = Probability.beta(a, b)
        return count([flip(theta) for _ in range(m)], data_type=Count)

    got = successes.eliminated().distribution()
    want = [math.comb(m, k) * math.exp(math.lgamma(a + k) + math.lgamma(b + m - k)
                                       - math.lgamma(a + b + m) - math.lgamma(a)
                                       - math.lgamma(b) + math.lgamma(a + b))
            for k in range(m + 1)]
    np.testing.assert_allclose(got[:m + 1], want, rtol=1e-12)


def test_eliminated_semantics_equal_integration_over_the_parameters():
    rng = np.random.default_rng(1)
    for _ in range(3):
        a, b = rng.uniform(0.5, 4, size=2)
        shape, rate = rng.uniform(0.5, 3), rng.uniform(0.5, 4)
        concentrations = list(rng.uniform(0.5, 3, size=3))

        @PP
        def model() -> tuple[Bool, Bool]:
            p = Probability.beta(a, b)
            lam = Rate.gamma(shape, rate)
            w = Probabilities.dirichlet(Party, concentrations)
            fails = 1 - exp(-1 * lam)
            x = flip(p) | flip(fails)
            y = flip(1 - p) & (Party.random(w) == "lab")
            z = flip(p * fails) | flip(w["con"])
            observe(x | z)
            return x ^ y, z

        # Degrees: p is read three times, the rate twice, each stick twice.
        np.testing.assert_allclose(eliminated_semantics(model),
                                   integrated(model, [3, 2, 2, 2]), rtol=1e-10, atol=1e-14)


def test_a_conjugate_update_equals_integration_with_the_observation():
    @PP
    def screened() -> tuple[Bool, Bool]:
        theta = Probability.beta(2, 3)
        lam = Rate.gamma(2, 3)
        for _ in range(3):
            observe(flip(theta))
        observe(~flip(1 - theta))
        observe(~flip(1 - exp(-2 * lam)))           # survived a time of 2
        return flip(theta), flip(1 - exp(-2 * lam))

    program = screened.eliminated().program()
    observed_flips = sum(isinstance(op.callee, Prim) and op.callee.tag.name == "OBSERVE"
                         for b in program.bodies for op in b.ops)
    assert observed_flips == 0                      # all absorbed into the priors
    np.testing.assert_allclose(semantics(program), integrated(screened, 6, time=2.0),
                               rtol=1e-10)


def test_the_factor_of_a_conjugate_update_is_the_prior_predictive_probability():
    @PP
    def seen() -> Bool:
        theta = Probability.beta(2, 3)
        observe(flip(theta))
        observe(flip(theta))
        return Bool.const(True)

    total = float(eliminated_semantics(seen).sum())
    assert total == pytest.approx(2 * 3 / (5 * 6), rel=1e-14)    # E[theta**2]


def test_a_categorical_draw_observed_updates_the_sticks():
    @PP
    def poll() -> Party:
        w = Probabilities.dirichlet(Party, [2.0, 1.0, 1.5])
        observe(Party.random(w) == "lab")
        observe(Party.random(w) == "lib")
        return Party.random(w)

    np.testing.assert_allclose(eliminated_semantics(poll), integrated(poll, 3), rtol=1e-10)


def test_a_factor_below_the_smallest_float_is_kept():
    @PP
    def unlikely() -> Bool:
        theta = Probability.beta(1, 1e6)
        for _ in range(60):
            observe(flip(theta))
        return flip(theta)

    matrix, log_scale = unlikely.eliminated().matrix()
    log_total = math.log(float(np.sum(matrix))) + log_scale
    exact = sum(math.log((1 + i) / (1 + 1e6 + i)) for i in range(60))
    assert log_total == pytest.approx(exact, rel=1e-12)


# -- calls --------------------------------------------------------------------------------

@PP
def pump() -> Bool:
    q = Probability.beta(2, 8)
    return flip(q) | flip(q)


def test_two_calls_of_a_pp_drawing_a_parameter_give_independent_parameters():
    @PP
    def both() -> Bool:
        return pump() & pump()

    single = float(eliminated_semantics(pump)[1, 0])
    assert float(eliminated_semantics(both)[1, 0]) == pytest.approx(single ** 2, rel=1e-13)


def test_passing_a_parameter_shares_it():
    @PP
    def train(q: Probability) -> Bool:
        return flip(q)

    @PP
    def both() -> Bool:
        q = Probability.beta(2, 8)
        return train(q) & train(q)

    assert float(eliminated_semantics(both)[1, 0]) == pytest.approx(2 * 3 / (10 * 11),
                                                                     rel=1e-13)


def test_a_pp_called_with_the_same_parameters_is_lowered_once():
    @PP
    def train(q: Probability, power: Bool) -> Bool:
        return flip(q) | power

    @PP
    def plant() -> Bool:
        q = Probability.beta(2, 8)
        power = flip(0.01)
        return train(q, power) & train(q, power) & train(q, ~power)

    program = plant.eliminated().program()
    called = [op.callee for op in program.main.ops if isinstance(op.callee, int)]
    assert len(called) == 3 and len(set(called)) == 1
    np.testing.assert_allclose(semantics(program), integrated(plant, 4), rtol=1e-10)


def test_a_parameter_drawn_in_a_callee_and_returned_is_read_by_the_caller():
    @PP
    def data() -> Probability:
        return Probability.beta(3, 4)

    @PP
    def plant() -> Bool:
        q = data()
        return flip(q) & flip(q) & ~flip(q)

    np.testing.assert_allclose(eliminated_semantics(plant), integrated(plant, 4),
                               rtol=1e-10)


# -- coverage -----------------------------------------------------------------------------

def test_an_uncovered_reader_raises_naming_the_parameter():
    @PP
    def through_exp() -> Bool:
        return flip(exp(-Probability.beta(2, 3)))

    with pytest.raises(ExactInferenceInfeasible,
                       match=r"flip at step 4 of 'through_exp' reads Probability.beta\(2, 3\) "
                             r"at step 1 of 'through_exp' through exp of a parameter that is "
                             r"not a rate"):
        through_exp.eliminated()

    # (2 p - 1)**2, whose Bernstein coefficients are 1, -1, 1; the syntax refuses it
    # already, by its range, so the program is built here.
    b = PPBodyBuilder()
    (p,) = b.emit(Draw(Beta(2, 3)), ())
    (two,) = b.emit(Constant(2.0), ())
    (one,) = b.emit(Constant(1.0), ())
    (twice,) = b.emit(Apply(Operation.MUL), (two, p))
    (d,) = b.emit(Apply(Operation.SUB), (twice, one))
    (square,) = b.emit(Apply(Operation.MUL), (d, d))
    (x,) = b.emit(Flip(), (square,))
    program = PPProgram((b.finish((), (x,)),), 0)
    with pytest.raises(ExactInferenceInfeasible, match="Bernstein coefficients"):
        eliminated_program(program)


def test_a_uniform_prior_within_zero_to_one_is_eliminated():
    @PP
    def shared() -> tuple[Bool, Bool, Bool]:
        p = Real.uniform(0.25, 0.75)
        return flip(p), flip(p), flip(1 - p)

    np.testing.assert_allclose(eliminated_semantics(shared), integrated(shared, 3),
                               rtol=1e-12)
    # P(all three true) = E[p**2 (1 - p)], p uniform on [0.25, 0.75]
    exact = (0.75**3 / 3 - 0.75**4 / 4 - 0.25**3 / 3 + 0.25**4 / 4) / 0.5
    assert math.isclose(eliminated_semantics(shared).ravel()[0b111], exact, rel_tol=1e-12)


def test_a_parameter_read_through_a_comparison_makes_elimination_raise_naming_it():
    @PP
    def compared() -> Bool:
        p = Probability.beta(2, 3)
        return (p < 0.5) & flip(p)

    with pytest.raises(ExactInferenceInfeasible,
                       match=r"< at step 3 of 'compared' reads Probability.beta\(2, 3\) at "
                             r"step 1 of 'compared' through a comparison"):
        compared.eliminated()


def test_a_normal_prior_has_no_gauss_rule():
    @PP
    def probit() -> Bool:
        return flip(Phi(Real.normal(0, 1)))

    with pytest.raises(ExactInferenceInfeasible,
                       match=r"reads Real.normal\(0, 1\) at step 1 of 'probit' through a "
                             r"draw from Normal, which has no Gauss rule"):
        probit.eliminated()


def test_comparisons_maps_and_functions_of_numbers_are_computed_by_elimination():
    @PP
    def numbers() -> tuple[Bool, Bool, Bool]:
        quarter = Real.const(0.25)
        root = quarter.map(math.sqrt, data_type=Probability)       # 0.5
        tail = Phi(Real.const(-1.0))
        clipped = minimum(maximum(log(Real.const(2.0)), 0.0), 1.0)  # log 2
        return quarter < root, flip(root), flip(tail * clipped)

    table = eliminated_semantics(numbers).ravel()
    tail = 0.5 * math.erfc(1 / math.sqrt(2))
    p = tail * math.log(2)
    expected = np.zeros(8)
    for second in (0, 1):
        for third in (0, 1):
            expected[0b100 | second << 1 | third] = (0.5 * (p if third else 1 - p))
    np.testing.assert_allclose(table, expected, rtol=1e-14)


def test_a_rate_read_with_commensurable_times_is_covered():
    @PP
    def missions() -> tuple[Bool, Bool]:
        lam = Rate.gamma(1.5, 2.0)
        return flip(1 - exp(-0.5 * lam)), flip(1 - exp(-1.5 * lam))

    np.testing.assert_allclose(eliminated_semantics(missions),
                               integrated(missions, 4, time=0.5), rtol=1e-10)


def test_a_pp_with_a_continuous_input_has_no_eliminated_dpp():
    @PP
    def train(q: Probability) -> Bool:
        return flip(q)

    with pytest.raises(TypeError, match="continuous input or output"):
        train.eliminated()


def test_a_rate_read_at_times_of_no_small_integer_ratio_is_refused():
    @PP
    def missions() -> Bool:
        lam = Rate.gamma(1.26, 7.17e3)
        return flip(1 - exp(-24 * lam)) & flip(1 - exp(-0.1 * lam))

    with pytest.raises(ExactInferenceInfeasible, match=r"is read at the times 0.1, 24.0"):
        missions.eliminated()


def test_an_observed_survival_leaves_the_base_time_alone():
    @PP
    def after_test() -> Bool:
        lam = Rate.gamma(1.26, 7.17e3)
        observe(~flip(1 - exp(-1000.3 * lam)))          # absorbed by rule 2
        return flip(1 - exp(-24 * lam))

    np.testing.assert_allclose(eliminated_semantics(after_test).ravel(),
                               [math.exp(-1.26 * math.log1p(24 / (7.17e3 + 1000.3))) *
                                math.exp(-1.26 * math.log1p(1000.3 / 7.17e3)),
                                (1 - math.exp(-1.26 * math.log1p(24 / (7.17e3 + 1000.3))))
                                * math.exp(-1.26 * math.log1p(1000.3 / 7.17e3))],
                               rtol=1e-12)


def test_a_factor_above_the_largest_float_is_kept():
    @PP
    def weighed() -> Bool:
        p = Probability.beta(2, 5)
        for _ in range(3):
            observe(flip(p), if_true=1e300)
        return flip(p)

    matrix, log_scale = weighed.eliminated().matrix()
    total = math.log(float(np.sum(matrix))) + log_scale
    expected = 3 * math.log(1e300) + math.log(2 * 3 * 4 / (7 * 8 * 9))
    assert total == pytest.approx(expected, rel=1e-13)
    assert float(prob(weighed)) == pytest.approx(5 / 10, rel=1e-13)


def test_a_call_with_a_discrete_interface_is_analysed_once_and_keeps_its_factor():
    @PP
    def seen() -> Bool:
        theta = Probability.beta(2, 3)
        observe(flip(theta))
        return flip(theta)

    @PP
    def level0() -> Bool:
        return seen() & seen()

    layers = [level0]
    for depth in range(14):
        below = layers[-1]

        @PP
        def above() -> Bool:
            return below() | below()

        layers.append(above)
    top = layers[-1]
    program = top.eliminated().program()
    assert len(program.bodies) <= 20                    # one body per level, not per call

    @PP
    def twice() -> Bool:
        return seen() | seen()

    matrix, log_scale = twice.eliminated().matrix()
    total = float(np.sum(matrix)) * math.exp(log_scale)
    assert total == pytest.approx((2 / 5) ** 2, rel=1e-13)      # one factor per call


# -- tables of parameters ------------------------------------------------------------------

class Tri(Enum):
    elements = ("a", "b", "c")


_WEIGHTS = {"a": 0.5, "b": 0.3, "c": 0.2}
_SEEN = {"a": (3, 1), "b": (0, 2), "c": (0, 0)}         # (true, false) observed per row


def _posterior(row: str) -> tuple[float, float]:
    """The Beta posterior of a row's probability of true: prior concentrations 2 for
    false and 3 for true, updated by the observations of `_SEEN`."""
    true, false = _SEEN[row]
    return 3.0 + true, 2.0 + false


def _observed_table() -> Probabilities:
    table = Bool.cpt_prior([Tri], [2, 3])
    for row, (true, false) in _SEEN.items():
        for _ in range(true):
            observe(Bool.cpt(table)(row))
        for _ in range(false):
            observe(~Bool.cpt(table)(row))
    return table


def test_a_cpt_with_parents_not_known_reads_every_row():
    @PP
    def one() -> Bool:
        table = _observed_table()
        return Bool.cpt(table)(Tri.random(_WEIGHTS))

    expected = sum(w * a / (a + b) for row, w in _WEIGHTS.items()
                   for a, b in [_posterior(row)])
    assert prob(one, method="exact") == pytest.approx(expected, rel=1e-13)


def test_eliminated_tables_equal_integration_over_their_rows():
    @PP
    def two() -> Bool:
        table = _observed_table()
        first = Bool.cpt(table)(Tri.random(_WEIGHTS))
        second = Bool.cpt(table)(Tri.random(_WEIGHTS))
        return first & second

    def moment(q: str, r: str) -> float:
        a, b = _posterior(q)
        if q == r:
            return a * (a + 1) / ((a + b) * (a + b + 1))
        c, d = _posterior(r)
        return a / (a + b) * c / (c + d)

    expected = sum(_WEIGHTS[q] * _WEIGHTS[r] * moment(q, r) for q in Tri for r in Tri)
    assert prob(two, method="exact") == pytest.approx(expected, rel=1e-13)
    # Each row is read twice through parents not known, so it has a rule of two points.
    assert "table(" in str(two.eliminated())
