"""`make_output`, `make_input` and `do` on PPs, continuous variables included, checked by
the semantics at fixed parameter values (`pylea.pp.reference`)."""
import numpy as np
import pytest

from pylea import PP, Bool, Enum, Probabilities, Probability, Rate, exp, flip, observe
from pylea.pp.reference import parameters, semantics_at


class Party(Enum):
    elements = ("con", "lab", "lib")


@PP
def screened() -> Bool:
    theta = Probability.beta(2, 8)
    ill = flip(theta)
    observe(ill | flip(theta))
    return ill & flip(0.9)


def test_do_of_a_parameter_equals_the_pp_written_with_the_number():
    fixed = screened.do(theta=0.3)
    # The draw stays, read by nothing, so its value changes nothing.
    for unused in (0.1, 0.9):
        np.testing.assert_allclose(semantics_at(fixed.program(), [unused]),
                                   semantics_at(screened.program(), [0.3]), rtol=1e-14)


def test_a_parameter_opened_and_given_a_value_equals_its_draw_fixed_to_it():
    opened = screened.make_input("theta")
    assert repr(opened) == "<PP screened(theta: Probability) -> Bool>"

    @PP
    def at() -> Bool:
        return opened(0.3)

    np.testing.assert_allclose(semantics_at(at.program(), [0.6]),
                               semantics_at(screened.program(), [0.3]), rtol=1e-14)


def test_make_output_of_a_parameter_returns_it_as_well():
    exposed = screened.make_output("theta")
    assert exposed.output_types() == (Bool, Probability)
    assert exposed._output_names() == (None, "theta")


def test_a_value_outside_the_range_of_a_continuous_variable_raises():
    @PP
    def pump() -> Bool:
        lam = Rate.gamma(1.26, 7.17e6)
        p = 1 - exp(-24 * lam)
        shares = Probabilities.dirichlet(Party, [1, 1, 1])
        return flip(p) & (Party.random(shares) == "lab")

    with pytest.raises(ValueError, match=r"do: 'p': -0.1 is outside the range \[0.0, 1.0\]"):
        pump.do(p=-0.1)
    with pytest.raises(ValueError, match="must be non-negative and sum to 1"):
        pump.do(shares=[0.5, 0.5, 0.5])
    with pytest.raises(TypeError, match="expected a real number; got bool"):
        pump.do(lam=True)
    assert pump.do(lam=1e-6).input_types() == ()


def test_do_of_a_point_of_a_simplex_fixes_the_categorical_draw():
    @PP
    def vote() -> Bool:
        shares = Probabilities.dirichlet(Party, [1, 1, 1])
        return Party.random(shares) == "lab"

    fixed = vote.do(shares={"lab": 0.25, "con": 0.75})
    np.testing.assert_allclose(semantics_at(fixed.program(), [[1 / 3, 1 / 3, 1 / 3]]),
                               [[0.75], [0.25]], rtol=1e-14)


def test_setting_a_parameter_inside_one_call_leaves_the_other_call_unchanged():
    @PP
    def pump() -> Bool:
        q = Probability.beta(2, 8)
        return flip(q)

    @PP
    def both() -> Bool:
        a = pump()
        b = pump()
        return a & b

    fixed = both.do({"a/q": 1.0})
    assert len(parameters(fixed.program())) == 2
    np.testing.assert_allclose(semantics_at(fixed.program(), [0.7, 0.3]), [[0.7], [0.3]],
                               rtol=1e-14)
    np.testing.assert_allclose(semantics_at(both.program(), [0.7, 0.3]), [[0.79], [0.21]],
                               rtol=1e-14)


def test_discarding_a_new_output_of_a_pp_gives_its_semantics():
    exposed = screened.make_output("ill")
    joint = semantics_at(exposed.program(), [0.4])          # rows: (output, ill)
    np.testing.assert_allclose(joint.reshape(2, 2).sum(axis=1),
                               semantics_at(screened.program(), [0.4]).ravel(), rtol=1e-14)
