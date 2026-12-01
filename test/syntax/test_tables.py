"""Tables of parameters: `cpt_prior` draws one, `cpt` of a table draws from the row its
parents choose, and ``t[v]`` is a row."""
import math

import numpy as np
import pytest

from pylea import PP, Bool, Enum, Probabilities, observe, prob, probability_mass_function
from pylea.pp.priors import DirichletRows
from pylea.pp.reference import parameters, semantics_at


class Tri(Enum):
    elements = ("a", "b", "c")                  # 2 bits, one pattern encoding no element


class Colour(Enum):
    elements = ("x", "y", "z")


def test_a_cpt_of_a_table_equals_a_match_over_its_rows():
    @PP
    def by_cpt(parent: Tri) -> Colour:
        table = Colour.cpt_prior([Tri], 1)
        return Colour.cpt(table)(parent)

    @PP
    def by_match(parent: Tri) -> Colour:
        table = Colour.cpt_prior([Tri], 1)
        return parent.match({v: Colour.random(table[(v,)]) for v in Tri})

    rng = np.random.default_rng(0)
    for _ in range(5):
        rows = rng.dirichlet(np.ones(3), size=3)
        np.testing.assert_allclose(semantics_at(by_cpt.program(), [rows]),
                                   semantics_at(by_match.program(), [rows]),
                                   rtol=0, atol=1e-15)


def test_values_a_row_does_not_allow_have_probability_zero():
    def allowed(parent):
        return ["x", "y"] if parent == "a" else ["z"]

    @PP
    def given(parent: Tri) -> Colour:
        table = Colour.cpt_prior([Tri], 1, allowed=allowed)
        return Colour.cpt(table)(parent)

    (prior,) = parameters(given.program())
    assert isinstance(prior, DirichletRows)
    assert prior.rows == ((1.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    assert probability_mass_function(given, "a") == {"x": 0.5, "y": 0.5, "z": 0.0}
    assert probability_mass_function(given, "b") == {"x": 0.0, "y": 0.0, "z": 1.0}

    @PP
    def impossible() -> Bool:
        table = Colour.cpt_prior([Tri], 1, allowed=allowed)
        observe(Colour.cpt(table)("b") == "x")
        return Colour.cpt(table)("a") == "x"

    with pytest.raises(ZeroDivisionError):
        prob(impossible, method="exact")
    with pytest.raises(ValueError, match=r"allowed\('a',\) allows no value"):
        @PP
        def empty() -> Colour:
            return Colour.cpt(Colour.cpt_prior([Tri], 1, allowed=lambda p: []))("a")


def test_probabilities_without_parents_is_a_dirichlet_draw():
    @PP
    def by_cpt() -> Colour:
        w = Colour.cpt_prior([], [2, 3, 5])
        return Colour.cpt(w)()

    @PP
    def by_random() -> Colour:
        return Colour.random(Probabilities.dirichlet(Colour, [2, 3, 5]))

    assert str(by_cpt).splitlines()[2] == "    w = Colour.cpt_prior([], [2, 3, 5])"
    exact = probability_mass_function(by_random)
    for element, p in probability_mass_function(by_cpt).items():
        assert p == pytest.approx(exact[element], rel=1e-15)

    @PP
    def on_a_face() -> Colour:
        return Colour.cpt(Colour.cpt_prior([], 1, allowed=lambda: ["x", "z"]))()

    assert probability_mass_function(on_a_face) == {"x": 0.5, "y": 0.0, "z": 0.5}


def test_a_row_of_a_table_is_named_by_its_parent_values():
    @PP
    def row_of_b() -> Colour:
        table = Colour.cpt_prior([Tri], [1, 2, 7])
        return Colour.random(table[("b",)])

    assert probability_mass_function(row_of_b)["z"] == pytest.approx(0.7, rel=1e-15)
    with pytest.raises(KeyError, match="names no row"):
        @PP
        def no_row() -> Colour:
            return Colour.random(Colour.cpt_prior([Tri], 1)[("d",)])
    with pytest.raises(TypeError, match=r"Colour.cpt\(table\)\(parents...\)"):
        @PP
        def whole_table() -> Colour:
            return Colour.random(Colour.cpt_prior([Tri], 1))  # type: ignore[arg-type]
