"""Product types.

A `Tuple` subclass declares its component types in the class variable `types`.  The encoding
is the components' encodings concatenated in declaration order, so the width is their sum,
and a value is a plain Python tuple of one value per component.  `Tuple.of` builds a
variable from one variable or value per component, and `Tuple.components` takes one apart
again; neither needs the caller to know how the components are packed into bits.

    >>> from pylea import DPP, Enum
    >>> class Coin(Enum):
    ...     elements = ["H", "T"]
    >>> class Colour(Enum):
    ...     elements = ["R", "G", "B"]
    >>> class CoinAndColour(Tuple):
    ...     types = (Coin, Colour)
    >>> CoinAndColour.nbits()
    3
    >>> @DPP
    ... def colour_of(pair: CoinAndColour) -> Colour:
    ...     _coin, colour = pair.components()
    ...     return colour
    >>> @DPP
    ... def green() -> Colour:
    ...     return colour_of(CoinAndColour.of(Coin.const("H"), Colour.const("G")))
    >>> green.distribution().tolist()
    [0.0, 1.0, 0.0, 0.0]

A pattern encodes a value where each component's part encodes one, so `n_values` is the
product of the components' counts.

`Tuple.random` draws a value from weights over the values, and `Tuple.cpt` builds a
conditional probability table of a `Tuple`, so that a known joint distribution of several
variables, such as a census table to poststratify to, is one draw.  Where the table over
the parents and every pattern of the tuple would exceed ``2**20`` entries, the bound of
`pylea.syntax.enum.Enum.cpt`, it is held as a draw of one of the values of positive weight
followed by one table per component, which has the same distribution.
"""
from __future__ import annotations
import math
from collections.abc import Mapping, Sequence
import numpy as np
from pylea.ir.prim import Prim as _Prim
from pylea.syntax.dpp import DPP, Bool, Primitive
from pylea.syntax.encoding import Encoding, BitEncoded
from pylea.syntax.enum import (_normalised, _parent_rows, _table_fits, _weight, _TABLE_BITS)
from pylea.syntax.variable import (
    Variable, DataType, as_variable, require_definition, require_variable_type, _prefixed,
)
from typing import ClassVar, Self


def _value_patterns(cls) -> np.ndarray:
    """The bit pattern of each value of the `Tuple` `cls`, in the order of
    ``itertools.product`` over its components' values, the first varying slowest."""
    patterns = np.zeros(1, dtype=np.int64)
    for t in cls.types:
        own = np.fromiter(t.encoding().decoded().keys(), dtype=np.int64)
        patterns = ((patterns[:, None] << t.nbits()) | own[None, :]).ravel()
    return patterns


def _distribution(cls, spec, where: str) -> tuple[np.ndarray, np.ndarray]:
    """The bit patterns of the values of the `Tuple` `cls` that `spec` gives positive
    weight, in increasing order, and their probabilities.

    `spec` maps a value to its weight, an omitted value weighing zero, or lists one weight
    per value in the order of `_value_patterns`.  Raises `ValueError`, starting with
    `where`, for a value of the wrong form or not of `cls`, a value given twice, a list
    of the wrong length, and every fault `pylea.syntax.enum.Enum.random` refuses in a
    weight; `TypeError` where `spec` is neither a mapping nor a list.
    """
    if isinstance(spec, Mapping):
        patterns, raw, shown = [], [], []
        seen: dict[int, object] = {}
        for value, w in spec.items():
            try:
                pattern = cls._pattern(cls.encoding()(value))
            except (TypeError, ValueError) as exc:
                raise _prefixed(exc, where) from None
            if pattern in seen:
                raise ValueError(f"{where}: {value!r} is given twice, as {seen[pattern]!r}")
            seen[pattern] = value
            patterns.append(pattern)
            raw.append(_weight(w, where, value))
            shown.append(value)
        found = np.asarray(patterns, dtype=np.int64)
    elif isinstance(spec, (Sequence, np.ndarray)) and not isinstance(spec, (str, bytes)):
        if isinstance(spec, np.ndarray) and spec.ndim != 1:
            raise ValueError(f"{where}: weights must be one-dimensional; got an array of "
                             f"shape {spec.shape}")
        entries = spec.tolist() if isinstance(spec, np.ndarray) else list(spec)
        n = cls.encoding().n_values()
        if len(entries) != n:
            raise ValueError(f"{where}: a list of weights needs {n} entries, one per value "
                             f"of {cls.__name__} in the order of its components' values; "
                             f"got {len(entries)}")
        found = _value_patterns(cls)
        shown = [cls.encoding().from_bits(*(bool((int(q) >> (cls.nbits() - 1 - i)) & 1)
                                            for i in range(cls.nbits()))).value
                 for q in found] if n <= 64 else [f"value {i}" for i in range(n)]
        raw = [_weight(w, where, e) for w, e in zip(entries, shown)]
    else:
        raise TypeError(f"{where}: weights must be a dict from a value, a tuple of one value "
                        f"per component, to a weight, or a list of one weight per value; got "
                        f"a {type(spec).__name__}")
    probabilities = _normalised(raw, shown, where)
    positive = probabilities > 0
    order = np.argsort(found[positive], kind="stable")
    return found[positive][order], probabilities[positive][order]


def _table(cls, parents: tuple, rows: list, row_of_column: np.ndarray,
           where: str) -> Primitive:
    """The conditional probability table of the `Tuple` `cls` given `parents`: `rows`
    holds, per row, the patterns of positive weight and their probabilities, and
    `row_of_column` the row each bit pattern of the parents reads.

    A single dense matrix where the parents and the tuple span at most ``2**20`` entries.
    Otherwise a definition of its own: a table from the parents to the position of the
    value among those of positive weight in any row, and from that position a table to
    each component.  Raises `ValueError`, starting with `where`, where even these exceed
    the bound.
    """
    out_bits = cls.nbits()
    in_bits = sum(p.nbits() for p in parents)
    if _table_fits(in_bits, out_bits):
        R = np.zeros((1 << out_bits, len(rows)))
        for row, (patterns, probabilities) in enumerate(rows):
            R[patterns, row] = probabilities
        return Primitive(input_types=parents, output_types=(cls,),
                         name=f"_CPT_{cls.__name__}_",
                         prim=_Prim.from_matrix(R[:, row_of_column]))
    cells = np.unique(np.concatenate([patterns for patterns, _ in rows]))
    k = max(1, (len(cells) - 1).bit_length())
    widest = max(t.nbits() for t in cls.types)
    if not (_table_fits(in_bits, k) and _table_fits(k, widest)):
        raise ValueError(
            f"{where}: {len(cells)} values have positive weight, which takes {k} bits to "
            f"tell apart; a table from the parents' {in_bits} bits to them, or from them "
            f"to a component of {widest} bits, would have more than the 2**{_TABLE_BITS} "
            "entries a table may have")
    C = np.zeros((1 << k, len(rows)))
    for row, (patterns, probabilities) in enumerate(rows):
        C[np.searchsorted(cells, patterns), row] = probabilities
    position = Primitive(input_types=parents, output_types=(Bool,) * k,
                         name=f"_CELL_{cls.__name__}_",
                         prim=_Prim.from_matrix(C[:, row_of_column]))
    # Positions past the last value of positive weight have weight zero; they read as the
    # first, which no run of positive weight reaches.
    value_at = np.concatenate([cells, np.full((1 << k) - len(cells), cells[0])])
    parts = []
    shift = out_bits
    for t in cls.types:
        shift -= t.nbits()
        component = (value_at >> shift) & ((1 << t.nbits()) - 1)
        M = np.zeros((1 << t.nbits(), 1 << k))
        M[component, np.arange(1 << k)] = 1.0
        parts.append(Primitive(input_types=(Bool,) * k, output_types=(t,),
                               name=f"_CELL_{t.__name__}_", prim=_Prim.from_matrix(M)))

    def drawn(args, types=parents):
        bits = position(*args)
        bits = bits if isinstance(bits, tuple) else (bits,)
        return cls.of(*(part(*bits) for part in parts))

    source = DPP(drawn, name=f"{cls.__name__}.cpt")
    return Primitive(input_types=parents, output_types=(cls,), name=source.name(),
                     source=source)


def _require_types(cls, what: str) -> None:
    """Nothing, or `NotImplementedError` where `cls` declares no `types`."""
    if cls.types is None:
        raise NotImplementedError(
            f"{what}: {cls.__name__} declares no types; set its class variable `types` in "
            "a subclass")


class Tuple(Variable):
    """A fixed-length tuple of variables, each of its own type.

    A subclass declares its component types by setting the class variable `types` to a
    non-empty tuple or list of variable types, checked when the class is created.  The
    encoding is the components' encodings concatenated in order, so `nbits` is their sum,
    and a value is a plain tuple, which `const` and `==` take:

        >>> from pylea import DPP, Bool, Enum, prob
        >>> class Rank(Enum):
        ...     elements = ["A", "K"]
        >>> class Suit(Enum):
        ...     elements = ["red", "black", "green"]
        >>> class Card(Tuple):
        ...     types = (Rank, Suit)
        >>> @DPP
        ... def red_ace() -> Bool:
        ...     return Card.of(Rank.uniform(), Suit.uniform()) == ("A", "red")
        >>> round(prob(red_ace), 6)
        0.166667
        >>> @DPP
        ... def fixed() -> Card:
        ...     return Card.const(("K", "green"))
        >>> fixed.distribution().tolist()
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    Using a subclass that has not set `types` raises `NotImplementedError`.
    """

    types: ClassVar[tuple[DataType, ...] | None] = None
    # The built encoding, stored on the class that built it and read from its own
    # namespace only, so a subclass declaring its own parameters never inherits it.
    _encoding: ClassVar[Encoding | None] = None

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        types = vars(cls).get("types")
        if types is None:
            return
        if isinstance(types, type):
            raise TypeError(f"{cls.__name__}.types must be a tuple of types; for one "
                            f"component write types = ({types.__name__},)")
        if not isinstance(types, (tuple, list)):
            raise TypeError(f"{cls.__name__}.types must be a tuple of types; got a "
                            f"{type(types).__name__}")
        if not types:
            raise ValueError(f"{cls.__name__}.types is empty; a Tuple needs at least one "
                             "component")
        for i, t in enumerate(types):
            require_variable_type(t, f"{cls.__name__}.types[{i}]")
        cls.types = tuple(types)

    def __init__(self, *xs: Bool, name: str | None = None) -> None:
        _require_types(type(self), f"Cannot create a {type(self).__name__} variable")
        super().__init__(*xs, name=name)

    @classmethod
    def _value_table(cls) -> object:
        _require_types(cls, cls.__name__)
        return tuple((t.nbits(), t._value_table()) for t in cls.types)  # type: ignore[union-attr]

    @classmethod
    def random(cls, weights: Mapping[tuple, float] | Sequence[float]) -> Self:
        """A random variable over this type, distributed according to `weights`.

        `weights` maps a value, a tuple of one value per component, to its weight, an
        omitted value weighing zero, or lists one weight per value in the order of
        ``itertools.product`` over the components' values, the first component varying
        slowest.  Weights are normalised, so counts serve as they are.  The people aboard
        the Titanic by sex and age (R's ``datasets::Titanic``, from R. J. M. Dawson, 1995):

            >>> from pylea import DPP, Enum, probability_mass_function
            >>> class Sex(Enum):
            ...     elements = ["Male", "Female"]
            >>> class Age(Enum):
            ...     elements = ["Child", "Adult"]
            >>> class Person(Tuple):
            ...     types = (Sex, Age)
            >>> ABOARD = {("Male", "Child"): 64, ("Male", "Adult"): 1667,
            ...           ("Female", "Child"): 45, ("Female", "Adult"): 425}
            >>> @DPP
            ... def age_aboard() -> Age:
            ...     _sex, age = Person.random(ABOARD).components()
            ...     return age
            >>> {a: round(p, 6) for a, p in probability_mass_function(age_aboard).items()}
            {'Child': 0.049523, 'Adult': 0.950477}

        Raises `ValueError` for a key that is not a value of this type, a value given
        twice, a list of the wrong length, and every fault `pylea.syntax.enum.Enum.random`
        refuses in a weight.  Must be called inside an active definition.
        """
        where = f"{cls.__name__}.random"
        _require_types(cls, where)
        row = _distribution(cls, weights, where)
        require_definition(where)
        return _table(cls, (), [row], np.zeros(1, dtype=np.int64), where)()  # type: ignore[return-value]

    @classmethod
    def cpt(cls, parent_types: Sequence[DataType], rows: Mapping[tuple, object]
            ) -> Primitive:
        """A conditional probability table of this type: `parent_types` and the keys of
        `rows` are as for `pylea.syntax.enum.Enum.cpt`, and each row is a distribution
        over the values of this type, as `random` takes it.  A population frame per
        constituency, say, is a table of this kind given the constituency.

        Raises as `pylea.syntax.enum.Enum.cpt` and `random` do.
        """
        where = f"{cls.__name__}.cpt"
        _require_types(cls, where)
        parents, row_of_column, found = _parent_rows(where, parent_types, rows)
        distributions = [_distribution(cls, spec, f"{where}: row {key!r}")
                         for _, key, spec in found]
        return _table(cls, parents, distributions, row_of_column, where)

    @classmethod
    def of(cls, *components) -> Self:
        """This tuple's value, built from one variable or value per component, in `types`
        order.

        Each component is accepted as `pylea.syntax.variable.as_variable` accepts a value
        for its type, so a plain value becomes a constant.  `TypeError` if a component is
        a variable of another type, `ValueError` if the count is wrong or a value is not
        one of its type's.  Must be called inside an active DPP definition.

            >>> from pylea import DPP, Enum
            >>> class Coin(Enum):
            ...     elements = ["H", "T"]
            >>> class CoinPair(Tuple):
            ...     types = (Coin, Coin)
            >>> @DPP
            ... def both_heads() -> CoinPair:
            ...     return CoinPair.of(Coin.const("H"), "H")
            >>> both_heads.distribution().tolist()
            [1.0, 0.0, 0.0, 0.0]
        """
        _require_types(cls, f"{cls.__name__}.of")
        types: tuple[DataType, ...] = cls.types  # type: ignore[assignment]
        if len(components) != len(types):
            raise ValueError(
                f"{cls.__name__} has {len(types)} components; got {len(components)}.")
        parts = [as_variable(x, t, f"{cls.__name__}.of: component {i}")
                 for i, (x, t) in enumerate(zip(components, types))]
        return cls.make(*(b for x in parts for b in x.bits()))  # type: ignore[return-value]

    def components(self) -> tuple[Variable, ...]:
        """This tuple's value, taken apart into one variable per component, in `types` order.

            >>> from pylea import DPP, Enum
            >>> class Coin(Enum):
            ...     elements = ["H", "T"]
            >>> class CoinPair(Tuple):
            ...     types = (Coin, Coin)
            >>> @DPP
            ... def first_of(pair: CoinPair) -> Coin:
            ...     head, _tail = pair.components()
            ...     return head
            >>> @DPP
            ... def first_when_heads_tails() -> Coin:
            ...     return first_of(CoinPair.of(Coin.const("H"), Coin.const("T")))
            >>> first_when_heads_tails.distribution().tolist()
            [1.0, 0.0]
        """
        types: tuple[DataType, ...] = type(self).types  # type: ignore[assignment]
        at = 0
        parts: list[Variable] = []
        for t in types:
            n = t.nbits()
            parts.append(t.make(*self.bits()[at:at + n]))
            at += n
        return tuple(parts)

    @classmethod
    def encoding(cls) -> Encoding:
        cached = vars(cls).get("_encoding")
        if cached is not None:
            return cached
        _require_types(cls, f"{cls.__name__}.encoding")
        ts: tuple[DataType, ...] = cls.types  # type: ignore[assignment]
        name = cls.__name__
        widths = [t.nbits() for t in ts]
        offsets = [sum(widths[:i]) for i in range(len(ts) + 1)]

        class EncodedTuple(BitEncoded):
            """A value of a `Tuple`, a plain tuple encoded component after component."""

            def __init__(self, value: tuple) -> None:
                if not isinstance(value, tuple):
                    raise TypeError(f"a value of {name} is a tuple of {len(ts)} values, one "
                                    f"per component; got {value!r}")
                if len(value) != len(ts):
                    raise ValueError(f"a value of {name} has {len(ts)} components; got "
                                     f"{value!r}")
                parts = []
                for i, (v, t) in enumerate(zip(value, ts)):
                    try:
                        parts.append(t.encoding()(v))
                    except (TypeError, ValueError) as exc:
                        raise _prefixed(exc, f"{name} component {i}") from None
                self._parts = tuple(parts)

            @property
            def value(self) -> tuple:
                return tuple(p.value for p in self._parts)

            @classmethod
            def nbits(cls) -> int:
                return offsets[-1]

            @classmethod
            def n_values(cls) -> int:
                return math.prod(t.encoding().n_values() for t in ts)

            @classmethod
            def base_type(cls) -> type:
                return tuple

            @classmethod
            def from_bits(cls, *bits: bool) -> EncodedTuple:
                if len(bits) != offsets[-1]:
                    raise ValueError(f"Expected {offsets[-1]} bits; got {len(bits)}.")
                return EncodedTuple(tuple(
                    t.encoding().from_bits(*bits[offsets[i]:offsets[i + 1]]).value
                    for i, t in enumerate(ts)))

            def to_bits(self: EncodedTuple) -> tuple[bool, ...]:
                return tuple(bit for p in self._parts for bit in p.to_bits())

        cls._encoding = EncodedTuple
        return EncodedTuple
