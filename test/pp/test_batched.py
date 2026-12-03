"""The batched evaluation of one part: at each sample, the table is the semantics of the PP
with the sampled parameters at the sample's values and the others integrated."""
import math

import mpmath
import numpy as np
import pytest

from pylea import (DPP, PP, Bool, Enum, Phi, Probabilities, Probability, Rate, Real, exp,
                   expectation, flip, maximum, minimum, observe, prob)  # noqa: F401
from pylea.pp.batched import Batched, Real as PerSample
from pylea.pp.priors import Dirichlet, DirichletRows
from pylea.pp.reference import parameters, semantics_at


class Party(Enum):
    elements = ("con", "lab", "lib")


class Count(Enum):
    elements = (0, 1, 2)


@PP
def both_given_either(p: Probability) -> Bool:
    a, b = flip(p), flip(p)
    observe(a | b)
    return a & b


@PP
def train(lam: Rate, q: Probability) -> Bool:
    return flip(1 - exp(-24 * lam)) | flip(minimum(q, 0.5))


@DPP
def two_coins() -> Count:
    a, b = flip(0.3), flip(0.6)
    return a.match({True: b.match({True: Count.const(2), False: Count.const(1)}),
                    False: b.match({True: Count.const(1), False: Count.const(0)})})


def logistic(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def model(seed: int) -> PP:
    """A PP with draws of every prior, comparisons, functions, `map`, terms, a categorical
    draw, observations and a PP called twice with continuous arguments; `seed` chooses its
    numbers and which of its parts it has."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0.5, 4, size=2)
    shape, rate = rng.uniform(0.5, 3), rng.uniform(10, 100)
    mean, sd = rng.uniform(-1, 1), rng.uniform(0.5, 2)
    threshold = rng.uniform(0.1, 0.6)
    parts = rng.random(4) < 0.5
    concentrations = list(rng.uniform(0.5, 3, size=3))

    @PP
    def random_model() -> tuple[Bool, Bool]:
        theta = Probability.beta(a, b)
        lam = Rate.gamma(shape, rate)
        z = Real.normal(mean, sd)
        u = Real.uniform(-2, 2)
        w = Probabilities.dirichlet(Party, concentrations)
        q = prob(both_given_either, theta)
        x = train(lam, Phi(z)) & (theta <= threshold)
        y = train(lam, q) | flip(u.map(logistic, data_type=Probability))
        if parts[0]:
            observe(flip(theta) | x)
        if parts[1]:
            y = y & (Party.random(w) == "lab")
        if parts[2]:
            y = y | flip(maximum(q, w["con"]) * theta)
        if parts[3]:
            observe(flip(expectation(two_coins) / 2) | y)
        return x, y

    return random_model


def per_sample(part, program, i: int) -> list:
    """The values the part drew at sample `i`, as the oracle takes them; a draw the part
    does not sample, which no live step reads, at a value of its prior."""
    return [_any_value(prior) if d is None else d.value[i] if isinstance(d, PerSample)
            else d[i] for d, prior in zip(part.draws, parameters(program))]


def sampled_at(part, i: int) -> list:
    """The values of the draws the part sampled, at sample `i`."""
    return [d.value[i] if isinstance(d, PerSample) else d[i]
            for d in part.draws if d is not None]


def _any_value(prior):
    """A value `prior` can draw."""
    if isinstance(prior, DirichletRows):
        return np.array([np.array(row) / sum(row) for row in prior.rows])
    if isinstance(prior, Dirichlet):
        return np.array(prior.concentrations) / sum(prior.concentrations)
    low, high = prior.support
    return low if math.isinf(high) else (low + high) / 2


def everything_sampled(f: PP, index_bits: int = 3) -> Batched:
    """`f` prepared with every parameter sampled, Gauss rules for none."""
    probe = Batched(f.program(), f._describe, index_bits)
    eligible = [p.index for p in probe.eliminator.params if not p.sampled]
    return Batched(f.program(), f._describe, index_bits, sampled=eligible)


def test_each_batched_value_equals_the_oracle_at_that_samples_values():
    for seed in range(4):
        f = model(seed)
        part = everything_sampled(f).part(np.random.default_rng(seed))
        table = part.table * math.exp(part.log_scale)
        for i in range(table.shape[1]):
            np.testing.assert_allclose(table[:, i],
                                       semantics_at(f.program(),
                                                    per_sample(part, f.program(), i)).ravel(),
                                       rtol=1e-12, atol=1e-300)


def test_parameters_with_gauss_rules_give_the_values_of_elimination():
    @PP
    def mixed() -> Bool:
        theta = Probability.beta(2, 8)
        rho = Probability.beta(3, 1)
        lam = Rate.gamma(1.26, 50)
        return (theta <= 0.4) & (flip(rho) & flip(rho) | flip(1 - exp(-2 * lam)))

    batched = Batched(mixed.program(), mixed._describe, index_bits=3)
    assert [p.sampled for p in batched.eliminator.params] == [True, False, False]
    part = batched.part(np.random.default_rng(0))
    table = part.table * math.exp(part.log_scale)
    for i in range(table.shape[1]):
        (theta,) = sampled_at(part, i)
        fixed = mixed.do(theta=float(theta))
        expected = np.asarray(fixed.eliminated().distribution()).ravel()
        np.testing.assert_allclose(table[:, i] / table[:, i].sum(), expected, rtol=1e-12)


def test_complements_of_small_failure_probabilities_keep_their_relative_precision():
    @PP
    def valve() -> Bool:
        aov_fc = Rate.gamma(1.26, 7.17e6)        # per hour, the AOV-FC row of the 2020 data
        return flip(1 - exp(-24 * aov_fc)) | (aov_fc <= 0.0)

    batched = Batched(valve.program(), valve._describe, index_bits=4)
    rng = np.random.default_rng(5)
    matrices, _ = batched._program.data(rng, {})
    (drawn,) = batched._program._draws
    assert isinstance(drawn, PerSample)
    rates = drawn.value
    (flip_table,) = [m for m in matrices.values() if m.shape == (2, 16)
                     and not set(np.unique(m)) <= {0.0, 1.0}]
    for lam, survives, fails in zip(rates, flip_table[0], flip_table[1]):
        exact_fails = -mpmath.expm1(-24 * mpmath.mpf(float(lam)))
        assert abs(fails / float(exact_fails) - 1) < 1e-15
        assert abs(survives / float(1 - exact_fails) - 1) < 1e-15


def test_a_term_of_terms_is_computed_after_its_arguments():
    @PP
    def nested() -> Bool:
        theta = Probability.beta(2, 8)
        inner = prob(both_given_either, theta)
        return flip(prob(both_given_either, inner))

    part = everything_sampled(nested).part(np.random.default_rng(2))
    table = part.table * math.exp(part.log_scale)
    for i in range(table.shape[1]):
        (theta,) = sampled_at(part, i)
        q = theta * theta / (1 - (1 - theta) ** 2)
        r = q * q / (1 - (1 - q) ** 2)
        np.testing.assert_allclose(table[:, i], [1 - r, r], rtol=1e-12)


def test_a_sample_whose_mass_underflows_the_common_scale_keeps_its_table():
    @PP
    def seen_often(p: Probability) -> Bool:
        for _ in range(400):
            observe(flip(p))
        return flip(p)

    @PP
    def outer() -> Bool:
        p = Real.uniform(0.05, 0.95)
        return flip(prob(seen_often, p))

    part = Batched(outer.program(), outer._describe, index_bits=4).part(
        np.random.default_rng(3))
    (p,) = part.draws
    assert isinstance(p, PerSample)
    assert p.value.min() ** 400 < 1e-308 * p.value.max() ** 400     # beyond one scale
    table = part.table * math.exp(part.log_scale)
    np.testing.assert_allclose(table[1], p.value, rtol=1e-12)


def test_continuous_outputs_have_their_values_per_sample():
    @PP
    def doubled() -> Real:
        return 2 * Probability.beta(2, 8)

    part = Batched(doubled.program(), doubled._describe, index_bits=3).part(
        np.random.default_rng(4))
    (theta,) = part.draws
    (output,) = part.outputs
    assert isinstance(theta, PerSample) and isinstance(output, PerSample)
    np.testing.assert_allclose(output.value, 2 * theta.value, rtol=1e-15)


def test_a_seeded_part_is_reproducible():
    f = model(1)
    batched = Batched(f.program(), f._describe, index_bits=3)
    first, second = (batched.part(np.random.default_rng(7)) for _ in range(2))
    assert np.array_equal(first.table, second.table)


def test_a_value_that_is_not_a_real_number_raises_naming_the_step():
    @PP
    def doubled() -> Bool:
        p = Probability.beta(1, 1)
        return flip(p.map(lambda x: 2 * x, data_type=Probability))

    @PP
    def divided() -> Bool:
        z = Real.uniform(-1, 1)
        return 1 / (z - z) > 0

    with pytest.raises(ValueError, match="<lambda> at step 2 of 'doubled': map: <lambda> "
                                         "returned"):
        Batched(doubled.program(), doubled._describe, 3).part(np.random.default_rng(0))
    with pytest.raises(ValueError, match="a division by 0"):
        Batched(divided.program(), divided._describe, 3).part(np.random.default_rng(0))


def test_one_plan_gives_every_part_the_values_of_a_plan_compiled_for_it():
    f = model(2)
    once = Batched(f.program(), f._describe, index_bits=3)
    for seed in (11, 12, 13):
        reused = once.part(np.random.default_rng(seed))
        fresh = Batched(f.program(), f._describe, index_bits=3).part(
            np.random.default_rng(seed))
        np.testing.assert_allclose(reused.table * math.exp(reused.log_scale),
                                   fresh.table * math.exp(fresh.log_scale),
                                   rtol=1e-12, atol=1e-300)
    assert once._program._compiled is not None


def test_the_part_size_keeps_every_tensor_within_kappa():
    f = model(3)
    batched = Batched.sized(f.program(), f._describe, kappa=9, seconds=1e3)
    assert batched.index_bits == 9 - 2                  # two output bits; 2**9 entries
    part = batched.part(np.random.default_rng(1))
    compiled = batched._program._compiled
    assert compiled is not None
    plans, _ = compiled
    assert max(plan.peak_entries() for plan in plans.values()) <= 2 ** 9
    assert part.table.shape == (4, 2 ** 7)


# -- found by the review of phase 3 -----------------------------------------------------------

def test_a_sample_outside_the_range_of_float64_is_refused_naming_the_draw():
    from pylea import log
    from pylea.pp.fragment import BatchedEvaluationInfeasible

    @PP
    def tiny() -> Bool:
        t = Probability.beta(0.01, 1)
        return log(t) <= -50

    with pytest.raises(BatchedEvaluationInfeasible,
                       match=r"Probability.beta\(0.01, 1\) at step 1 of 'tiny': a sample "
                             r"lies outside the range of float64"):
        Batched(tiny.program(), tiny._describe, 12).part(np.random.default_rng(0))


@PP
def closed() -> Bool:
    return flip(Probability.beta(2, 2))


@PP
def with_a_call(x: Probability) -> Bool:
    return flip(x) & closed()


@PP
def holding_a_term() -> Bool:
    return flip(prob(with_a_call, Phi(Real.normal(0, 1))))     # 1/4


def test_a_call_holding_a_term_whose_program_calls_a_pp_can_be_called_twice():
    @PP
    def twice() -> Bool:
        return holding_a_term() & holding_a_term()             # independent: 1/16

    for f, exact in ((holding_a_term, 0.25), (twice, 1 / 16)):
        p = prob(f, rel_err=0.03, seed=0)
        assert p.low <= exact <= p.high


def test_parameters_of_terms_inside_terms_get_their_gauss_rules():
    @PP
    def outer(p: Probability) -> Bool:
        return flip(prob(with_a_call, p))                      # p / 2

    @PP
    def nested() -> Bool:
        return flip(prob(outer, Phi(Real.normal(0, 1))))       # 1/4

    p = prob(nested, rel_err=0.03, seed=0)
    assert p.low <= 0.25 <= p.high


# -- tables of parameters ------------------------------------------------------------------

class Region(Enum):
    elements = ("north", "south", "wales")      # 2 bits, one pattern encoding no element


def _parties(region) -> tuple[str, ...]:
    return ("con", "lab") if region == "north" else ("con", "lab", "lib")


@PP
def from_a_table() -> Party:
    # No observation reads one draw alone, so that rule 2 absorbs none and each sample's
    # table is the oracle's at the sample's values.
    table = Party.cpt_prior([Region], [1, 2, 3], allowed=_parties)
    region = Region.random([0.5, 0.25, 0.25])
    vote = Party.cpt(table)(region)
    observe((Party.cpt(table)("north") == "lab") | (vote == "lib"))
    observe(flip(table[("south",)]["lib"]) | (vote == "con"))
    return vote


def test_each_batched_row_equals_the_oracle_at_that_samples_values():
    part = everything_sampled(from_a_table).part(np.random.default_rng(3))
    table = part.table * math.exp(part.log_scale)
    rows = np.asarray(part.draws[0])
    assert np.all(rows[:, 0, 2] == 0)                   # "lib" is not allowed in the north
    for i in range(table.shape[1]):
        np.testing.assert_allclose(table[:, i],
                                   semantics_at(from_a_table.program(),
                                                per_sample(part, from_a_table.program(),
                                                           i)).ravel(),
                                   rtol=1e-12, atol=1e-300)


def test_the_part_size_bounds_the_data_table_of_a_cpt():
    probe = everything_sampled(from_a_table)
    eligible = [p.index for p in probe.eliminator.params]
    batched = Batched.sized(from_a_table.program(), from_a_table._describe,
                            sampled=eligible, kappa=10, seconds=1e3)
    # The data table of the draw whose parents are not known has 2 parent bits and 2
    # output bits besides the sample index.
    assert batched.index_bits == 10 - 4


# -- records observed by given -------------------------------------------------------------

@PP
def voter(region: Region, table: Probabilities[Party, Region]) -> tuple[Region, Party]:
    home = Region.uniform()
    vote = Party.cpt(table)(home)
    return home, vote


@PP
def with_records() -> Party:
    # A record without the home region is kept: its vote reads every row, so that rule 2
    # absorbs nothing and each sample's table is the oracle's.  It is counted twice.
    table = Party.cpt_prior([Region], [1, 2, 3], allowed=_parties)
    voter.given({"region": ["north"], "home": [None], "vote": ["lab"], "n": [2]},
                count="n")(table)
    return Party.cpt(table)(Region.random([0.5, 0.25, 0.25]))


def test_each_batched_table_with_records_equals_the_oracle():
    part = everything_sampled(with_records).part(np.random.default_rng(5))
    table = part.table * math.exp(part.log_scale)
    for i in range(table.shape[1]):
        np.testing.assert_allclose(table[:, i],
                                   semantics_at(with_records.program(),
                                                per_sample(part, with_records.program(),
                                                           i)).ravel(),
                                   rtol=1e-12, atol=1e-300)


def test_a_rate_read_at_times_with_no_common_base_is_sampled_without_its_rule():
    @PP
    def plain_times() -> Bool:
        lam = Rate.gamma(2, 3)
        observe(~flip(1 - exp(-2 * lam)))
        observe(flip(1 - exp(-0.7 * lam)))
        return flip(1 - exp(-lam))

    # E[exp(-a lam)] = (3 / (3 + a))**2: the weight is exp(-2 lam) (1 - exp(-0.7 lam)).
    def moment(a: float) -> float:
        return (3 / (3 + a)) ** 2

    exact = 1 - (moment(3.0) - moment(3.7)) / (moment(2.0) - moment(2.7))
    p = prob(plain_times, method="batched", rel_err=0.02, seed=0, max_time=60)
    assert p.target_met and p.low <= exact <= p.high
