"""Tests of `pylea.common_cause`: each model's subgroup probabilities against the Open-PSA
format's formulas, the members' joint distribution against an enumeration of the subgroup
coin flips, elimination against closed-form moments, the non-staggered alpha factor
model by the batched evaluation, names, and the refusals."""
import subprocess
import sys
from collections import defaultdict
from itertools import combinations, product
from math import comb, prod

import pytest
from scipy.integrate import quad
from scipy.special import poch

from pylea import DPP, PP, Bool, Enum, Probability, Probabilities, prob
from pylea.common_cause import alpha_factor, beta_factor, mgl, phi_factor


def enumerated(m: int, probability: dict[int, float]) -> dict[tuple[bool, ...], float]:
    """The joint distribution of the members' failures, by enumerating every outcome of
    the independent subgroup coin flips, a subgroup of `k` members failing with
    ``probability[k]``."""
    subgroups = [s for k in probability for s in combinations(range(m), k)]
    joint: dict[tuple[bool, ...], float] = defaultdict(float)
    for outcome in product((False, True), repeat=len(subgroups)):
        p, failed = 1.0, [False] * m
        for subgroup, happened in zip(subgroups, outcome):
            q = probability[len(subgroup)]
            p *= q if happened else 1.0 - q
            if happened:
                for i in subgroup:
                    failed[i] = True
        joint[tuple(failed)] += p
    return joint


def computed(m: int, group) -> dict[tuple[bool, ...], float]:
    """The joint distribution of the members' failures that `group`, a function returning
    them inside a DPP, gives, by one exact query per pattern of failures."""
    joint = {}
    for pattern in product((False, True), repeat=m):
        @DPP
        def matches() -> Bool:
            failures = group()
            return Bool.all([x if want else ~x for x, want in zip(failures, pattern)])
        joint[pattern] = float(prob(matches, method="exact"))
    return joint


def assert_same(m: int, group, probability: dict[int, float]) -> None:
    expected = enumerated(m, probability)
    for pattern, p in computed(m, group).items():
        assert p == pytest.approx(expected[pattern], rel=1e-12, abs=1e-300)


def test_the_staggered_alpha_factor_model_gives_each_subgroup_alpha_k_q_over_its_binomial():
    q, alphas = 0.01, [0.9, 0.06, 0.03, 0.01]
    assert_same(4, lambda: alpha_factor(4, q, alphas, testing="staggered"),
                {k: alphas[k - 1] * q / comb(3, k - 1) for k in range(1, 5)})


def test_the_non_staggered_alpha_factor_model_divides_by_the_weighted_sum_of_the_factors():
    q, alphas = 0.01, [0.9, 0.06, 0.04]
    weighted = sum(k * a for k, a in enumerate(alphas, start=1))
    assert_same(3, lambda: alpha_factor(3, q, alphas, testing="non-staggered"),
                {k: k * alphas[k - 1] * q / (comb(2, k - 1) * weighted) for k in range(1, 4)})


def test_the_mgl_model_gives_the_formulas_of_the_formats_group_of_four():
    # The format's example: rho_2, rho_3, rho_4 = 0.10, 0.20, 0.30, and
    # Q_1 = (1 - rho_2) Q, Q_2 = rho_2 (1 - rho_3) Q / 3, Q_3 = rho_2 rho_3 (1 - rho_4) Q / 3,
    # Q_4 = rho_2 rho_3 rho_4 Q.
    q, (r2, r3, r4) = 0.01, (0.10, 0.20, 0.30)
    assert_same(4, lambda: mgl(4, q, [r2, r3, r4]),
                {1: (1 - r2) * q, 2: r2 * (1 - r3) * q / 3, 3: r2 * r3 * (1 - r4) * q / 3,
                 4: r2 * r3 * r4 * q})


def test_an_mgl_model_with_fewer_factors_has_no_larger_subgroups():
    q, r2 = 0.01, 0.1
    assert_same(3, lambda: mgl(3, q, [r2]), {1: (1 - r2) * q, 2: r2 * q / 2})


def test_the_beta_factor_model_has_subgroups_of_one_member_and_of_all():
    q, beta = 0.01, 0.1
    assert_same(3, lambda: beta_factor(3, q, beta), {1: (1 - beta) * q, 3: beta * q})


def test_the_phi_factor_model_gives_each_subgroup_phi_k_q():
    q, phis = 0.01, [0.9, 0.07, 0.03]
    assert_same(3, lambda: phi_factor(3, q, phis), {k: phis[k - 1] * q for k in range(1, 4)})


def test_the_staggered_model_gives_the_common_cause_events_of_the_generic_pwr_model():
    # The generic PWR model's events, from the 2015 data: AFW-MDP-CF-FR, 1.059e-5, is
    # alpha_2 = 2.74e-2 (template MDP-FR-AFW) times 3.865e-4, a motor-driven pump of
    # auxiliary feedwater failing to run; ACC-CKV-CF-CC001, 1.214e-7, is the sum over the
    # subgroups of at least 3 of the 4 accumulator check valves (template CKV-CC) at
    # 9.24e-6, a check valve failing to open.
    @DPP
    def pair_by_common_cause() -> Bool:
        a, b = alpha_factor(2, 3.865e-4, [1 - 2.74e-2, 2.74e-2], testing="staggered")
        return a & b
    independent = ((1 - 2.74e-2) * 3.865e-4) ** 2
    assert float(prob(pair_by_common_cause, method="exact")) == pytest.approx(
        1.059e-5 + independent, rel=5e-4)

    @DPP
    def at_least_three() -> Bool:
        valves = alpha_factor(4, 9.24e-6, [0.9680109, 2.12e-2, 6.97e-3, 3.84e-3],
                              testing="staggered")
        return Bool.any([Bool.all([valves[i] for i in s]) for s in combinations(range(4), 3)])
    assert float(prob(at_least_three, method="exact")) == pytest.approx(1.214e-7, rel=5e-4)


def rising(a: float, n: int) -> float:
    return float(poch(a, n))


def test_elimination_of_the_total_and_the_alpha_factors_equals_their_closed_form_moments():
    a, b, c1, c2 = 2.0, 50.0, 20.0, 2.0

    class Size(Enum):
        elements = (1, 2)

    @PP
    def both_fail() -> Bool:
        q = Probability.beta(a, b)
        alpha = Probabilities.dirichlet(Size, [c1, c2])
        x, y = alpha_factor(2, q, alpha, testing="staggered")
        return x & y

    def q_moment(n: int) -> float:
        return rising(a, n) / rising(a + b, n)

    def alpha_moment(i: int, j: int) -> float:
        return rising(c1, i) * rising(c2, j) / rising(c1 + c2, i + j)

    # P(both) = E[Q_2 + (1 - Q_2) Q_1**2], Q_1 = alpha_1 q, Q_2 = alpha_2 q
    exact = (alpha_moment(0, 1) * q_moment(1) + alpha_moment(2, 0) * q_moment(2)
             - alpha_moment(2, 1) * q_moment(3))
    assert float(prob(both_fail, method="exact")) == pytest.approx(exact, rel=1e-10)


def test_the_non_staggered_model_with_alpha_factors_as_parameters_holds_its_integral():
    a, b, c1, c2 = 2.0, 50.0, 20.0, 2.0
    q_moments = [rising(a, n) / rising(a + b, n) for n in range(4)]

    def integrand(alpha_2: float) -> float:
        from scipy.stats import beta
        weighted = 1 + alpha_2                       # alpha_1 + 2 alpha_2
        share_1, share_2 = (1 - alpha_2) / weighted, 2 * alpha_2 / weighted
        both = (share_2 * q_moments[1] + share_1 ** 2 * q_moments[2]
                - share_2 * share_1 ** 2 * q_moments[3])
        return both * float(beta.pdf(alpha_2, c2, c1))
    exact = quad(integrand, 0, 1, epsabs=0, epsrel=1e-12)[0]

    @PP
    def both_fail() -> Bool:
        q = Probability.beta(a, b)
        alpha_2 = Probability.beta(c2, c1)
        x, y = alpha_factor(2, q, [1 - alpha_2, alpha_2], testing="non-staggered")
        return x & y

    estimate = prob(both_fail, method="batched", rel_err=0.05, seed=0, max_time=60)
    assert estimate.low <= exact <= estimate.high


def test_a_call_names_its_subgroups_by_the_members_names():
    @PP
    def pumps_fail() -> Bool:
        q = Probability.beta(2, 50)
        a, b = alpha_factor(["a", "b"], q, [Probability.beta(20, 2), 0.05],
                            testing="staggered")
        return a & b
    inside = pumps_fail.names("a")
    assert {"a/events[('a',)]", "a/events[('b',)]", "a/events[('a', 'b')]",
            "a/probability[1]", "a/probability[2]"} <= set(inside)


def test_groups_of_one_model_and_size_share_one_program():
    @PP
    def two_groups() -> Bool:
        q = Probability.beta(2, 50)
        x = mgl(2, q, [Probability.beta(1, 9)])
        y = mgl(2, q, [Probability.beta(1, 19)])
        return (x[0] & x[1]) | (y[0] & y[1])
    assert len(two_groups._callees()) == 1


def test_numbers_outside_the_unit_interval_are_refused():
    with pytest.raises(ValueError, match="not a probability"):
        @DPP
        def bad() -> Bool:
            return beta_factor(2, 1.5, 0.1)[0]


@pytest.mark.parametrize("call, error, match", [
    (lambda: alpha_factor(2, 0.1, [0.9, 0.1],
                          testing="both"),  # pyright: ignore[reportArgumentType]
     ValueError, "testing"),
    (lambda: alpha_factor(1, 0.1, [1.0], testing="staggered"), ValueError, "at least 2"),
    (lambda: alpha_factor(["a", "a"], 0.1, [0.9, 0.1], testing="staggered"), ValueError,
     "distinct"),
    (lambda: alpha_factor(2, 0.1, [0.8, 0.1, 0.1], testing="staggered"), ValueError,
     "1 to 2 alpha factors"),
    (lambda: mgl(2, 0.1, [0.1, 0.2]), ValueError, "1 to 1 factors"),
    (lambda: phi_factor(2, 0.1, []), ValueError, "1 to 2 phi factors"),
    (lambda: alpha_factor(2, 0.1, [0.0, 0.0], testing="non-staggered"), ValueError,
     "all 0"),
])
def test_ill_formed_groups_are_refused_with_the_reason(call, error, match):
    with pytest.raises(error, match=match):
        @DPP
        def group() -> Bool:
            return call()[0]


def test_a_group_outside_a_definition_raises():
    with pytest.raises(RuntimeError, match="outside a definition"):
        beta_factor(2, 0.1, 0.1)


def test_groups_with_numbers_never_import_the_pp_package():
    code = (
        "import sys\n"
        "from pylea import DPP, Bool, prob\n"
        "from pylea.common_cause import alpha_factor\n"
        "@DPP\n"
        "def f() -> Bool:\n"
        "    a, b = alpha_factor(2, 1e-3, [0.97, 0.03], testing='staggered')\n"
        "    return a & b\n"
        "assert prob(f) > 0\n"
        "assert not any(m.startswith('pylea.pp') for m in sys.modules), "
        "sorted(m for m in sys.modules if m.startswith('pylea.pp'))\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
