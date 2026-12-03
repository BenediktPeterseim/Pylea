"""The rewrite of selections into their readers (`pylea.pp.selections`) preserves the
semantics at every value of the draws, which the oracle computes for the program as
written, holding a value that depends on discrete wires per bit pattern of them."""
from typing import NamedTuple

import numpy as np
import pytest

from pylea import (PP, Bool, Enum, ExactInferenceInfeasible, Phi, Probabilities,
                   Probability, Real, flip, observe, prob)
from pylea.pp.priors import Beta, Dirichlet, DirichletRows, Normal, Uniform
from pylea.pp.reference import parameters, semantics_at
from pylea.pp.selections import MAX_SELECTOR_BITS, rewritten


class Party(Enum):
    elements = ("con", "lab", "lib")


class Bin(Enum):
    elements = ("low", "middle", "high")


def _value(prior, rng):
    if isinstance(prior, Beta):
        return float(rng.beta(prior.a, prior.b))
    if isinstance(prior, Uniform):
        return float(rng.uniform(prior.low, prior.high))
    if isinstance(prior, Normal):
        return float(rng.normal(prior.mean, prior.sd))
    if isinstance(prior, Dirichlet):
        return rng.dirichlet(prior.concentrations).tolist()
    assert isinstance(prior, DirichletRows)
    return [rng.dirichlet(row).tolist() for row in prior.rows]


def _preserved(pp, seed: int = 0, times: int = 3) -> None:
    program = pp.program()
    new = rewritten(program, pp._describe, ValueError).program
    assert new is not program
    priors = parameters(program)
    assert parameters(new) == priors
    rng = np.random.default_rng(seed)
    for _ in range(times):
        values = [_value(p, rng) for p in priors]
        np.testing.assert_allclose(semantics_at(new, values), semantics_at(program, values),
                                   rtol=1e-12, atol=1e-15)


@PP
def pick(s: Bool, x: Probability, y: Probability) -> Probability:
    chosen = s.match({True: x, False: y})
    return chosen


@PP
def use(p: Probability) -> Bool:
    heads = flip(p)
    return heads


@PP
def reported(b: Bool, p: Probability) -> Bool:
    said = b.match({True: flip(p), False: flip(0.1)})
    return said


def test_a_coin_flip_and_a_comparison_of_a_selection_keep_their_semantics():
    @PP
    def mixture() -> Bool:
        s = flip(0.3)
        x = s.match({True: Real.normal(0.0, 3.0), False: Real.normal(0.0, 1.0)})
        p = s.match({True: Probability.beta(2, 1), False: 0.25})
        observe(flip(p))
        return x > 1.0

    _preserved(mixture)


def test_a_selection_by_an_enum_with_a_pattern_encoding_no_value_keeps_its_semantics():
    @PP
    def binned() -> Bool:
        b = Bin.random([0.5, 0.3, 0.2])
        p = b.match({"low": Probability.beta(1, 3), "middle": 0.5,
                     "high": Probability.beta(3, 1)})
        return flip(p) & flip(1 - p)

    _preserved(binned)


def test_selections_by_the_same_and_by_different_selectors_combine():
    @PP
    def combined() -> Bool:
        s, t = flip(0.3), flip(0.6)
        x = s.match({True: Probability.beta(2, 1), False: Probability.beta(1, 2)})
        y = s.match({True: Probability.beta(1, 1), False: 0.5})
        z = t.match({True: x, False: y})
        return flip(x * y) | flip(z)

    _preserved(combined)


def test_a_map_with_discrete_arguments_and_a_selected_argument_keeps_its_semantics():
    @PP
    def mapped() -> Bool:
        b = Bin.random([0.2, 0.5, 0.3])
        s = flip(0.4)
        u = s.match({True: Real.uniform(0.0, 1.0), False: 0.5})
        q = u.map(lambda v, k, t: v / (2 if k == "low" else 1) if t else v * v, b, s,
                  data_type=Probability)
        return flip(q)

    _preserved(mapped)


def test_a_selection_returned_by_a_call_and_one_passed_to_a_call_keep_their_semantics():
    @PP
    def calls() -> Bool:
        s = flip(0.3)
        x, y = Probability.beta(2, 1), Probability.beta(1, 2)
        p = pick(s, x, y)
        q = s.match({True: y, False: 0.75})
        return use(p) & use(q) | flip(p)

    _preserved(calls)


def test_terms_with_a_computed_discrete_argument_and_a_selected_one_keep_their_semantics():
    @PP
    def terms() -> Bool:
        s, t = flip(0.3), flip(0.6)
        p = s.match({True: Probability.beta(2, 1), False: 0.5})
        return flip(prob(reported, s & t, p))

    _preserved(terms)


def test_records_with_a_selected_argument_keep_their_semantics():
    observed = use.given({"heads": [True, True, False]})

    @PP
    def learnt() -> Bool:
        s = flip(0.3)
        p = s.match({True: Probability.beta(2, 1), False: Probability.beta(1, 2)})
        observed(p)
        return s

    _preserved(learnt)


def test_a_categorical_draw_of_a_selected_point_and_a_selected_table_keep_their_semantics():
    class Tables(NamedTuple):
        flat: Probabilities[Party, Bool]
        peaked: Probabilities[Party, Bool]

    @PP
    def votes() -> Party:
        s = flip(0.3)
        w = s.match({True: Probabilities.dirichlet(Party, [1.0, 2.0, 3.0]),
                     False: Probabilities.dirichlet(Party, [3.0, 2.0, 1.0])})
        t = Tables(Party.cpt_prior([Bool], 1), Party.cpt_prior([Bool], 5))
        table = s.match({True: t.flat, False: t.peaked})
        first = Party.random(w)
        return Party.cpt(table)(first == "con")

    _preserved(votes)


def test_a_selection_by_a_constant_or_nested_in_another_keeps_its_semantics():
    @PP
    def nested() -> Bool:
        s, t = flip(0.3), flip(0.7)
        inner = t.match({True: Probability.beta(1, 1), False: 0.2})
        outer = s.match({True: inner, False: Probability.beta(2, 2)})
        fixed = Bool.const(True).match({True: outer, False: 0.9})
        return flip(fixed)

    _preserved(nested)


def test_elimination_answers_a_coin_flip_of_selected_beta_parameters_exactly():
    @PP
    def chosen() -> Bool:
        s = flip(0.3)
        p = s.match({True: Probability.beta(2, 1), False: Probability.beta(1, 2)})
        return flip(p) & flip(p)

    # E[p**2] is 1/2 under Beta(2, 1) and 1/6 under Beta(1, 2).
    assert prob(chosen, method="exact") == pytest.approx(0.3 / 2 + 0.7 / 6, rel=1e-14)


def test_a_term_whose_discrete_argument_the_pp_computes_is_exact():
    @PP
    def believed() -> Bool:
        both = flip(0.3) & flip(0.6)
        return flip(prob(reported, both, 0.9))

    assert prob(believed, method="exact") == pytest.approx(0.18 * 0.9 + 0.82 * 0.1, rel=1e-14)


def test_a_selection_by_too_many_bits_is_refused_naming_the_step():
    class Wide(Enum):
        elements = tuple(range(1 << (MAX_SELECTOR_BITS + 1)))

    @PP
    def wide() -> Bool:
        k = Wide.uniform()
        u = Real.uniform(0.0, 1.0)
        return flip(u.map(lambda v, i: v * (i % 2), k, data_type=Probability))

    with pytest.raises(ExactInferenceInfeasible, match=r"<lambda> at step 3 of 'wide' reads a "
                                                       r"value that depends on 11 bits"):
        wide.eliminated()


def test_a_coin_flip_of_a_term_of_a_program_observing_nothing_is_a_call_of_it():
    @PP
    def probit(x: Probability) -> Bool:
        return flip(Phi(Real.normal(0, 1))) | flip(x)

    @PP
    def shared(x: Probability) -> Bool:
        theta = Probability.beta(2, 3)
        return flip(x) & flip(theta) & flip(theta)

    @PP
    def sampled() -> Bool:
        return flip(prob(probit, Probability.beta(1, 1)))

    @PP
    def exact() -> Bool:
        return flip(prob(shared, Probability.beta(1, 1)))

    # 1 - (1 - E[Phi(Z)]) (1 - E[x]) = 0.75; E[x] E[theta**2] = 0.5 * 0.2.
    estimate = prob(sampled, method="batched", rel_err=0.01, seed=0)
    assert estimate.low <= 0.75 <= estimate.high
    assert prob(exact, method="exact") == pytest.approx(0.1, rel=1e-14)


@PP
def observes_its_input(s: Bool) -> Bool:
    y = flip(0.8)
    observe(s)
    return y


class Tri(Enum):
    elements = ("a", "b", "c")


@PP
def observes_not_c(t: Tri) -> Bool:
    y = flip(0.6)
    observe(t != "c")
    return y


@PP
def observes_a_flip(p: Probability) -> Bool:
    x = flip(p)
    observe(x)
    return flip(0.5)


def test_a_term_read_through_a_selection_weighs_a_run_only_where_its_copy_is_selected():
    # A copy of the term whose program has total probability 0 weighs only the runs that
    # select it: P = 0.8 where s, the runs with s false having weight 0.
    @PP
    def by_a_bit() -> Bool:
        s = flip(0.3)
        return flip(prob(observes_its_input, s))

    @PP
    def by_three_values() -> Bool:
        t = Tri.random({"a": 0.2, "b": 0.3, "c": 0.5})
        return flip(prob(observes_not_c, t))

    @PP
    def by_a_selected_value() -> Bool:
        s = flip(0.4)
        q = s.match({True: Probability.beta(2, 2), False: 0.0})
        return flip(prob(observes_a_flip, q)) & s

    assert prob(by_a_bit, method="exact") == pytest.approx(0.8, rel=1e-12)
    assert prob(by_three_values, method="exact") == pytest.approx(0.6, rel=1e-12)
    for pp, exact in ((by_a_bit, 0.8), (by_three_values, 0.6), (by_a_selected_value, 0.5)):
        p = prob(pp, method="batched", rel_err=0.02, seed=0)
        assert p.low <= exact <= p.high


def test_a_map_into_a_discrete_type_reading_a_selection_is_computed_by_engine_two():
    @PP
    def mapped() -> Bool:
        s, u = flip(0.4), Probability.beta(1, 1)
        return s.map(lambda b, v: b and v > 0.5 or not b and v < 0.2, u, data_type=Bool)

    p = prob(mapped, method="batched", rel_err=0.02, seed=0)
    assert p.low <= 0.4 * 0.5 + 0.6 * 0.2 <= p.high
