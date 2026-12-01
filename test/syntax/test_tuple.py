"""`Tuple`: the checks of `types`, and values written as plain Python tuples."""
import numpy as np
import pytest

from pylea import DPP, Bool, Enum, Tuple, prob


class Rank(Enum):
    elements = ["A", "K"]


class Colour(Enum):
    elements = ["red", "black", "green"]       # 2 bits, one pattern spare


class Card(Tuple):
    types = (Rank, Colour)


class Hand(Tuple):
    types = (Card, Card)


def test_a_tuple_with_no_types_or_a_non_variable_type_is_refused_when_the_class_is_created():
    with pytest.raises(ValueError, match="empty"):
        class Empty(Tuple):
            types = ()
    with pytest.raises(TypeError, match="use Bool"):
        class Plain(Tuple):
            types = (bool, Rank)
    with pytest.raises(TypeError, match=r"types = \(Rank,\)"):
        class Lone(Tuple):
            types = (Rank)


def test_using_a_tuple_without_types_raises_not_implemented_error():
    class Abstract(Tuple):
        pass

    with pytest.raises(NotImplementedError, match="declares no types"):
        Abstract.nbits()
    with pytest.raises(NotImplementedError, match="declares no types"):
        @DPP
        def built() -> Bool:
            Abstract.of(Rank.const("A"))
            return Bool.const(True)


def test_a_tuple_constant_is_written_as_a_plain_python_tuple():
    @DPP
    def fixed() -> Card:
        return Card.const(("A", "black"))

    assert fixed.distribution()[0b001] == 1.0


def test_a_tuple_variable_compares_with_a_plain_python_tuple():
    @DPP
    def red_ace() -> Bool:
        return Card.of(Rank.uniform(), Colour.uniform()) == ("A", "red")

    assert prob(red_ace) == pytest.approx(1 / 6)


def test_a_tuple_takes_plain_values_as_components():
    @DPP
    def built() -> Card:
        return Card.of("K", Colour.const("green"))

    assert built.distribution()[0b110] == 1.0


def test_a_tuple_decodes_to_plain_python_tuples():
    assert Card.encoding().decoded() == {
        0: ("A", "red"), 1: ("A", "black"), 2: ("A", "green"),
        4: ("K", "red"), 5: ("K", "black"), 6: ("K", "green")}


def test_nested_tuples_decode_to_nested_python_tuples():
    decoded = Hand.encoding().decoded()
    assert decoded[0b001_110] == (("A", "black"), ("K", "green"))
    assert len(decoded) == 36


def test_n_values_counts_only_the_patterns_that_encode_a_value():
    assert Card.encoding().n_values() == 6
    assert Hand.encoding().n_values() == 36


def test_a_table_over_a_tuple_type_prints_its_values():
    @DPP
    def dealt() -> Card:
        return Card.of(Rank.uniform(), Colour.uniform())

    text = str(dealt.evaluated())
    assert "object at" not in text
    assert "('A', 'red')" in text and "('K', 'green')" in text


def test_a_tuple_constant_with_a_component_outside_its_type_is_refused():
    with pytest.raises(ValueError, match="Card component 1: 'blue' is not an element of Colour"):
        @DPP
        def wrong() -> Card:
            return Card.const(("A", "blue"))
    with pytest.raises(ValueError, match="2 components"):
        @DPP
        def short() -> Card:
            return Card.const(("A",))


def test_a_tuple_refuses_a_component_variable_of_another_type():
    with pytest.raises(TypeError, match="component 0 must be a Rank; got a Colour"):
        @DPP
        def swapped() -> Card:
            return Card.of(Colour.uniform(), Rank.uniform())


# -- random and cpt -----------------------------------------------------------------------

class Wide(Enum):
    elements = tuple(range(256))                # 8 bits


class Triple(Tuple):
    types = (Wide, Wide, Wide)                  # 24 bits, beyond a dense table's 2**20


def test_a_tuple_drawn_from_counts_has_their_distribution():
    counts = {("A", "red"): 3, ("K", "green"): 1, ("A", "black"): 4}

    @DPP
    def card() -> Card:
        return Card.random(counts)

    expected = np.zeros(1 << Card.nbits())
    for value, c in counts.items():
        expected[Card._pattern(Card.encoding()(value))] = c / 8
    assert np.allclose(card.distribution(), expected, rtol=0, atol=1e-15)

    @DPP
    def from_list() -> Card:
        # One weight per value in the order of itertools.product over the components.
        return Card.random([3, 4, 0, 0, 0, 1])

    assert np.allclose(from_list.distribution(), expected, rtol=0, atol=1e-15)


def test_a_tuple_beyond_the_table_bound_is_drawn_through_its_cells():
    counts = {(1, 2, 3): 5, (200, 0, 7): 2, (255, 255, 255): 1}

    @DPP
    def first_is_large() -> Bool:
        first, _second, _third = Triple.random(counts).components()
        return first >= 200

    assert prob(first_is_large) == pytest.approx(3 / 8, rel=1e-15)

    @DPP
    def third_given_first() -> Bool:
        first, _second, third = Triple.random(counts).components()
        return (first == 200) & (third == 7)

    assert prob(third_given_first) == pytest.approx(2 / 8, rel=1e-15)


def test_a_tuple_cpt_gives_each_parent_value_its_row():
    rows = {("A",): {("A", "red"): 1, ("K", "black"): 3},
            ("K",): {("K", "green"): 1}}
    table = Card.cpt([Rank], rows)

    @DPP
    def given_ace() -> Card:
        return table(Rank.const("A"))

    expected = np.zeros(1 << Card.nbits())
    expected[Card._pattern(Card.encoding()(("A", "red")))] = 0.25
    expected[Card._pattern(Card.encoding()(("K", "black")))] = 0.75
    assert np.allclose(given_ace.distribution(), expected, rtol=0, atol=1e-15)

    wide = Triple.cpt([Rank], {("A",): {(1, 1, 1): 1}, ("K",): {(2, 2, 2): 1, (3, 3, 3): 1}})

    @DPP
    def two_given_king() -> Bool:
        first, _second, _third = wide(Rank.const("K")).components()
        return first == 2

    assert prob(two_given_king) == pytest.approx(0.5, rel=1e-15)


def test_a_weight_for_something_that_is_not_a_value_of_the_tuple_raises_naming_it():
    with pytest.raises(ValueError, match=r"Card.random: a value of Card has 2 components"):
        @DPP
        def wrong_arity() -> Card:
            return Card.random({("A",): 1})
    with pytest.raises(ValueError, match=r"Card.random: .*'blue'"):
        @DPP
        def wrong_colour() -> Card:
            return Card.random({("A", "blue"): 1})
