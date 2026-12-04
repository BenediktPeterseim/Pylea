"""Elimination of parameters against integration over them, computed independently of the
Gauss rules: at fixed parameter values a PP is a DPP (`pylea.pp.reference`), whose
semantics is a polynomial of known degree in each parameter's basis function, so it is
interpolated at Chebyshev points and integrated against the prior's closed-form
moments."""
import itertools
import math
import re
from typing import NamedTuple

import numpy as np
import pytest

from pylea import (DPP, PP, Bool, Enum, ExactInferenceInfeasible, Phi, Probabilities,
                   Probability, Rate, Real, UInt, count, exp, flip, log, maximum, minimum,
                   observe, prob, probability_mass_function)
from pylea.ir.prim import Prim
from pylea.ir.reference import semantics
from pylea.pp.eliminate import _Eliminator, eliminated_program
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


def _six_parameters_read_widely() -> PP:
    """A PP with a coin flip of the product of six parameters, each also read by 15 other
    coin flips, so that each Gauss rule has 9 points, an index of 4 bits, and the flip's
    table would have 2**24 columns."""
    @PP
    def widely_read() -> Bool:
        ps = [Probability.beta(20 + k, 20 + k) for k in range(6)]
        others = [flip(p) for p in ps for _ in range(15)]
        product = ps[0]
        for p in ps[1:]:
            product = product * p
        return flip(product) & Bool.any(others)
    return widely_read


def test_a_coin_flip_whose_table_over_its_parameters_rules_is_too_large_is_refused():
    with pytest.raises(ExactInferenceInfeasible,
                       match=r"together have 2\*\*24 patterns .* at most 2\*\*20 are built"):
        _six_parameters_read_widely().eliminated()


def test_the_batched_evaluation_samples_the_parameters_of_a_table_too_large():
    estimate = prob(_six_parameters_read_widely(), method="batched", rel_err=0.1, seed=0,
                    max_time=30)
    # E[product] = 1/64, and the other coin flips include a true one but with probability
    # prod_k E[(1 - p_k)**15], below 1e-25
    assert estimate.target_met and estimate.low <= 1 / 64 <= estimate.high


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


# -- observations made in a caller, and what they fix ------------------------------------------

@PP
def coin(theta: Probability) -> Bool:
    return flip(theta)


def test_an_observation_in_the_caller_of_a_coin_flip_updates_its_parameter():
    @PP
    def three() -> Bool:
        t = Probability.beta(2, 3)
        for _ in range(3):
            observe(coin(t))
        return flip(t)

    assert prob(three, method="exact") == pytest.approx(5 / 8, rel=1e-15)
    # A factor and the mean of Beta(5, 3): no rule of several points, no call left.
    listing = str(three.eliminated())
    assert listing.count("= table()") == 1 and "f0" not in listing


def test_a_reader_in_a_branch_a_known_selector_does_not_choose_is_no_reader():
    @PP
    def chosen() -> Bool:
        p, q = Probability.beta(1, 1), Probability.beta(2, 3)
        for _ in range(20):
            observe(Bool.const(True).match({True: flip(q), False: flip(p)}))
        return flip(p)

    assert prob(chosen, method="exact") == pytest.approx(0.5, rel=1e-15)
    # p is read by no coin flip but the last, so it needs no rule of several points.
    assert str(chosen.eliminated()).count("= table()") == 1


class Vote(Enum):
    elements = ("con", "lab", "none")


@PP
def respondent(turnout: Probabilities[Bool], vote: Probabilities[Vote]) -> tuple[Bool, Vote]:
    voted = Bool.cpt(turnout)()
    choice = Vote.random(vote)
    return voted, voted.match({True: choice, False: Vote.const("none")})


def test_an_observed_variable_read_elsewhere_is_replaced_by_its_value():
    records = [(True, "con")] * 3 + [(True, "lab")] + [(False, "none")] * 2

    @PP
    def next_vote() -> Vote:
        turnout = Probabilities.dirichlet(Bool, [1, 1])
        vote = Probabilities.dirichlet(Vote, [1, 1, 1])
        for voted, choice in records:
            v, c = respondent(turnout, vote)
            observe(v == voted)
            observe(c == choice)
        return respondent(turnout, vote)[1]

    # Turnout Beta(5, 3) and vote Dirichlet(4, 2, 1): every record is absorbed.
    voting = 5 / 8
    expected = {"con": voting * 4 / 7, "lab": voting * 2 / 7, "none": voting / 7 + 3 / 8}
    found = probability_mass_function(next_vote, method="exact")
    for element, p in expected.items():
        assert found[element] == pytest.approx(p, rel=1e-13)
    # Every record is absorbed: three factors, and one call, of the last respondent.
    assert _calls(next_vote.eliminated()) == 1


def test_readers_observed_together_are_updated_together():
    @PP
    def both() -> Bool:
        p, q = Probability.beta(1, 1), Probability.beta(2, 1)
        observe(flip(p) & flip(q))
        return flip(p)

    assert prob(both, method="exact") == pytest.approx(2 / 3, rel=1e-15)
    assert str(both.eliminated()).count("= table()") == 1


def test_a_call_observed_in_two_ways_is_analysed_once_for_each():
    @PP
    def own() -> Bool:
        return flip(Probability.beta(1, 1))

    @PP
    def calls() -> Bool:
        for _ in range(4):
            observe(own())
        for _ in range(4):
            observe(~own())
        return own() | own()

    eliminator = _Eliminator(calls.program(), calls._describe)
    top, _ = eliminator.analyse(calls.program().root, [])
    contexts = {key[2] for key in eliminator._closed}
    assert contexts == {(1,), (0,), (None,)}
    assert prob(calls, method="exact") == pytest.approx(0.75, rel=1e-15)


def test_an_observation_of_a_call_and_a_choosing_variable_keeps_its_weight():
    @PP
    def own(theta: Probability) -> Bool:
        heads = flip(theta)
        return heads

    @PP
    def matched() -> Bool:
        theta = Probability.beta(1, 1)
        s = flip(0.9)
        observe(own(theta) == s)
        return flip(theta)

    # Likelihood 0.9 theta + 0.1 (1 - theta) under Beta(1, 1).
    expected = (0.05 + 0.8 / 3) / 0.5
    assert prob(matched, method="exact") == pytest.approx(expected, rel=1e-14)


def test_a_call_shared_by_two_callers_weighs_the_run_in_each():
    @PP
    def agrees(k: Bool) -> None:
        theta = Probability.beta(2, 1)
        observe(flip(theta) == k)

    @PP
    def direct(k: Bool) -> None:
        agrees(k)

    @PP
    def computed(k: Bool) -> None:
        agrees(k & k)

    @PP
    def both() -> Bool:
        k = flip(0.5)
        direct(k)
        computed(k)
        return k

    # Each call of agrees weighs k = 1 by 2/3 and k = 0 by 1/3.
    assert prob(both, method="exact") == pytest.approx(0.8, rel=1e-14)


def test_partial_evaluation_preserves_the_semantics():
    @PP
    def answer(p: Probability, q: Probability, w: Probabilities[Party]
               ) -> tuple[Bool, Party, Bool]:
        first = flip(p)
        return first, Party.random(w), first.match({True: flip(q), False: Bool.const(False)})

    rng = np.random.default_rng(4)
    for _ in range(2):
        a, b, c, d = rng.uniform(0.5, 3, size=4)
        concentrations = list(rng.uniform(0.5, 3, size=3))
        records = []
        for _ in range(2):
            first = bool(rng.random() < 0.6)
            record = [first, ("con", "lab", "lib")[rng.integers(3)],
                      first and bool(rng.random() < 0.5)]
            for k in range(3):
                if rng.random() < 0.3:
                    record[k] = None                    # not observed
            records.append(record)

        @PP
        def model() -> tuple[Bool, Bool]:
            p, q = Probability.beta(a, b), Probability.beta(c, d)
            w = Probabilities.dirichlet(Party, concentrations)
            for record in records:
                for value, result in zip(record, answer(p, q, w)):
                    if value is not None:
                        observe(result == value)
            observe(flip(p) & flip(q))
            x = Bool.const(True).match({True: flip(q), False: flip(p)})
            _first, party, chosen = answer(p, q, w)
            return x, (party == "lab") | chosen

        # Degrees in the program as written: p and q five each, each stick three.
        np.testing.assert_allclose(eliminated_semantics(model),
                                   integrated(model, [5, 5, 3, 3]), rtol=1e-10, atol=1e-14)


class Age(Enum):
    elements = (0, 1)


class Interest(Enum):
    elements = (0, 1)


class Tables(NamedTuple):
    interest: Probabilities[Interest, Age]
    turnout: Probabilities[Bool, Interest]
    reported: Probabilities[Bool, Interest]
    vote: Probabilities[Vote, Interest]


@PP
def surveyed(age: Age, validated: Bool, t: Tables) -> tuple[Interest, Bool, Vote]:
    interest = Interest.cpt(t.interest)(age)
    voted = validated.match({True: Bool.cpt(t.turnout)(interest),
                             False: Bool.cpt(t.reported)(interest)})
    choice = Vote.cpt(t.vote)(interest)
    return interest, voted, voted.match({True: choice, False: Vote.const("none")})


def _calls(dpp) -> int:
    """The number of calls in the listing of `dpp`."""
    return len(re.findall(r"\bf\d+\(", str(dpp)))


def test_a_cone_reading_a_result_of_another_cone_joins_it():
    # Whether one voted is chosen between two tables, and chooses whether a vote is
    # drawn: the cone of the vote reads the result of the turnout's cone.
    records = [(0, True, 1, True, "con"), (1, False, 0, False, "none"),
               (0, False, 1, True, "lab"), (1, True, 1, True, "con")]

    @PP
    def next_vote() -> Vote:
        t = Tables(Interest.cpt_prior([Age], 1), Bool.cpt_prior([Interest], 1),
                   Bool.cpt_prior([Interest], 1), Vote.cpt_prior([Interest], 1))
        for age, validated, interest, voted, choice in records:
            i, v, c = surveyed(age, validated, t)
            observe(i == interest)
            observe(v == voted)
            observe(c == choice)
        return surveyed(0, True, t)[2]

    # Every record is absorbed, leaving the call of the last respondent alone.
    assert _calls(next_vote.eliminated()) == 1
    # Interest given age 0: Dirichlet(1, 3); turnout given interest 1: Beta(3, 1), given 0
    # Beta(1, 1); the vote given interest 1: Dirichlet(3, 2, 1), given 0 Dirichlet(1, 1, 1).
    expected = {"con": 31 / 96, "lab": 22 / 96, "none": 43 / 96}
    found = probability_mass_function(next_vote, method="exact")
    for element, p in expected.items():
        assert found[element] == pytest.approx(p, rel=1e-13)


class Coin(Enum):
    elements = ("heads", "tails")


def test_a_cpt_whose_parents_are_partly_known_reads_the_rows_they_leave():
    @PP
    def three() -> Bool:
        table = Bool.cpt_prior([Tri, Coin], 1)
        return Bool.all(Bool.cpt(table)("a", Coin.uniform()) for _ in range(3))

    # The rows ("a", heads) and ("a", tails) are read three times between them, the
    # others not at all: sum over n heads of C(3, n) / 8 / ((n + 1) (4 - n)) = 3 / 16.
    assert prob(three, method="exact") == pytest.approx(3 / 16, rel=1e-14)
    eliminator = _Eliminator(three.program(), three._describe)
    top, _ = eliminator.analyse(three.program().root, [])
    eliminator.decide(top)
    eliminator.forms(top)
    assert [p.degree for p in eliminator.params] == [3, 3, 0, 0, 0, 0]
