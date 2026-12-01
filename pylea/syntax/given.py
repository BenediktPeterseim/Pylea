"""`given`: a program observed on records.

For a program `f` whose inputs `X` have a column in the records and whose inputs `Theta`
have none, ``f.given(records)`` is the program with inputs `Theta` and no outputs that
calls `f` once per record, passing the record's values for `X` and its own inputs for
`Theta`, and observes each output that has a column to equal the record's value.  Its
weight is the product, over the records, of the probability that `f` gives the record's
outputs:

    >>> from pylea import PP, Bool, Probability, flip, prob
    >>> @PP
    ... def coin(bias: Probability) -> Bool:
    ...     heads = flip(bias)
    ...     return heads
    >>> tosses = coin.given({"heads": [True, True, False, True]})
    >>> @PP
    ... def next_toss() -> Bool:
    ...     bias = Probability.beta(1, 1)
    ...     tosses(bias)
    ...     return coin(bias)
    >>> round(prob(next_toss), 6)
    0.666667

The records are columns, a mapping from column name to the values, such as a dict of lists
or a pandas `DataFrame`, or a sequence of records, each a mapping or a named tuple.  A
column names an input of `f` by its parameter's name, ``p.field`` for a field of a record
parameter, or an output: a field of a returned record, or any name
`pylea.syntax.traced.Traced.names` gives the variable returned but those of inputs; two
columns naming one output raise.  A column naming neither raises, naming the closest
names, since its data would otherwise be left out without a word.

* A missing value, `None`, a NaN or pandas' `NA`, of an output leaves that output
  unobserved in that record: it is marginalised, which assumes it is missing at random.
* A missing value of an input raises, since a program has no distribution for its inputs.
* `count` names a column of the number of times each record occurs, non-negative
  integers, as in a table of counts; survey weights, which are not counts, are refused.

Equal records are one observation raised to the power of their number, so the cost of
`given` depends on the number of distinct records.  A complete record, one whose values
fix every coin flip and categorical draw of parameters its call makes, is absorbed by
conjugate updates (`pylea.pp.eliminate`, rule 2); a record that leaves a variable unknown
which its observed outputs depend on is kept, its call made as many times as it occurs.

`given` of a DPP is a DPP, whose inputs are those of the DPP without a column.  A column
of a continuous output raises: observing a real number is an event of probability zero,
and is written as the observation of an interval, ``observe((low <= x) & (x < high))``.
"""
from __future__ import annotations

import difflib
import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

from pylea.syntax.variable import Continuous, is_bool


def given(f, records, count: str | None = None):
    """The program `f` observed on `records`, as the module docstring describes; `f` is a
    DPP or a PP.  Raises `ValueError` for a column naming no input or output of `f`, two
    columns naming one output, a missing value of an input, a value that is not one of its
    column's type or, for a continuous input, lies outside the input's range, a column of
    a continuous output, a record parameter with columns for some of its fields only, and
    a count that is not a non-negative integer; `TypeError` for records of another form.
    """
    from pylea.pp.ir import Given, PPBodyBuilder, PPProgram, kinds_of
    from pylea.syntax.dpp import DPP
    from pylea.syntax.pp import PP
    from pylea.syntax.traced import _flat_names, _record_fields

    where = f"{f.name()}.given"
    columns, n = _columns(records, where)
    multiplicity = [1] * n
    if count is not None:
        if count not in columns:
            raise ValueError(f"{where}: the count column {count!r} is not a column of the "
                             f"records")
        multiplicity = [_count(v, where, r) for r, v in enumerate(columns.pop(count))]

    input_names = list(f._input_names())
    input_types = list(f.input_types())
    input_variables = list(f.input_variables())
    output_types = list(f.output_types())
    names_of_outputs = _names_of_outputs(f, _record_fields)
    output_names: list[str | None] = []
    for names in names_of_outputs:
        given_names = [c for c in names if c in columns]
        if len(given_names) > 1:
            raise ValueError(f"{where}: the columns {', '.join(map(repr, given_names))} name "
                             "the same output; give one of them")
        output_names.append(given_names[0] if given_names else None)
    known = list(dict.fromkeys(input_names + [c for names in names_of_outputs for c in names]))
    unknown = [c for c in columns if c not in known]
    if unknown:
        hints = []
        for c in unknown:
            close = difflib.get_close_matches(c, known, n=3)
            hints.append(f"{c!r}" + (f" (closest: {', '.join(map(repr, close))})"
                                     if close else ""))
        raise ValueError(f"{where}: no input or output is named {'; '.join(hints)}; the "
                         f"names are {', '.join(map(repr, known))}")
    for name, t in zip(output_names, output_types):
        if name in columns and issubclass(t, Continuous):
            raise ValueError(f"{where}: the output {name!r} is a {t.__name__}, and observing "
                             "a real number is an event of probability zero; observe an "
                             "interval instead, observe((low <= x) & (x < high))")
    for name, shape in zip(f.parameter_names(), f._parameter_shapes()):
        fields = _flat_names(name, shape)
        given_fields = [c for c in fields if c in columns]
        if given_fields and len(given_fields) != len(fields):
            raise ValueError(f"{where}: the record parameter {name!r} has columns for "
                             f"{', '.join(given_fields)} but not for the rest of its "
                             "fields; give all of them or none")

    # One tuple of wire values per record: inputs, then observed outputs.
    distinct: dict[tuple, int] = {}
    for r in range(n):
        if multiplicity[r] == 0:
            continue
        inputs: list[int | float | None] = []
        for name, t, x in zip(input_names, input_types, input_variables):
            if name not in columns:
                inputs.extend([None] * t._n_wires())
                continue
            value = columns[name][r]
            if _missing(value):
                raise ValueError(f"{where}: record {r} has no value of the input {name!r}; "
                                 "a program has no distribution for its inputs, so draw the "
                                 "variable inside it and observe it instead")
            inputs.extend(_wire_values(value, t, f"{where}: record {r}, {name!r}", x))
        outputs: list[int | None] = []
        for name, t in zip(output_names, output_types):
            value = columns[name][r] if name in columns else None
            if _missing(value):
                outputs.extend([None] * t._n_wires())
            else:
                outputs.extend(_wire_values(value, t, f"{where}: record {r}, {name!r}"))  # type: ignore[arg-type]
        key = (tuple(inputs), tuple(outputs))
        distinct[key] = distinct.get(key, 0) + multiplicity[r]

    program = f.program()
    bodies = list(program.bodies)
    main = bodies[program.root]
    kinds = kinds_of(main)
    free = [w for name, t, ws in _wires_by_input(f, main) for w in ws if name not in columns]
    builder = PPBodyBuilder(bodies)
    args = [builder.fresh(kinds[w]) for w in free]
    builder.emit(Given(program.root, tuple(distinct), tuple(distinct.values()), f.name()),
                 args)
    bodies.append(builder.finish(args, ()))
    free_names, free_types, free_shapes = [], [], []
    for name, shape in zip(f.parameter_names(), f._parameter_shapes()):
        if not any(c in columns for c in _flat_names(name, shape)):
            free_names.append(name)
            free_shapes.append(shape)
    for name, t in zip(input_names, input_types):
        if name not in columns:
            free_types.append(t)
    made = PP._from_program(PPProgram(tuple(bodies), len(bodies) - 1), tuple(free_types),
                            (), where, parameter_names=tuple(free_names),
                            parameter_shapes=tuple(free_shapes), labels_from=f)
    if isinstance(f, DPP):
        return made.eliminated()
    return made


def _columns(records, where: str) -> tuple[dict[str, list], int]:
    """`records` as a mapping from column name to a list of values, and the number of
    records."""
    if hasattr(records, "columns") and not isinstance(records, Mapping):
        columns = {str(c): list(records[c]) for c in records.columns}     # a DataFrame
    elif isinstance(records, Mapping):
        columns = {str(k): list(v) for k, v in records.items()}
    elif isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        rows = [r._asdict() if hasattr(r, "_asdict") else r for r in records]
        if not all(isinstance(r, Mapping) for r in rows):
            raise TypeError(f"{where}: a record must be a mapping or a named tuple")
        names = list(dict.fromkeys(str(k) for r in rows for k in r))
        columns = {k: [r.get(k) for r in rows] for k in names}
    else:
        raise TypeError(f"{where}: records must be columns, a mapping from name to values "
                        "such as a dict of lists or a pandas DataFrame, or a sequence of "
                        f"records; got a {type(records).__name__}")
    lengths = {len(v) for v in columns.values()}
    if len(lengths) > 1:
        raise ValueError(f"{where}: the columns have different lengths, {sorted(lengths)}")
    return columns, lengths.pop() if lengths else 0


def _missing(value) -> bool:
    """Whether `value` stands for a missing value: `None`, a NaN of any type of real
    number, such as a float or a NumPy scalar, or pandas' `NA`."""
    if value is None:
        return True
    if isinstance(value, numbers.Real) and math.isnan(float(value)):
        return True
    return type(value).__name__ == "NAType"


def _count(value, where: str, r: int) -> int:
    """The count `value` of record `r`, a non-negative integer."""
    number = float(value) if isinstance(value, numbers.Real) else math.nan
    if isinstance(value, bool) or not (number.is_integer() and number >= 0):
        raise ValueError(f"{where}: record {r} has the count {value!r}; a count is the "
                         "number of times a record occurs, a non-negative integer, and "
                         "survey weights are not counts")
    return int(number)


def _wire_values(value, t, what: str, variable=None) -> list:
    """The values of the wires of a variable of type `t` holding `value`: its bits, most
    significant first, or, for a continuous type, the number, which must lie in the range
    of `variable`, the input it is the value of."""
    if issubclass(t, Continuous):
        assert variable is not None             # a continuous output raised before
        if is_bool(value) or not isinstance(value, numbers.Real):
            raise ValueError(f"{what}: {value!r} is not a real number")
        low, high = variable.range
        if not (math.isfinite(float(value)) and low <= float(value) <= high):
            raise ValueError(f"{what}: {value!r} is not a finite number within the range "
                             f"[{low}, {high}] of the input")
        return [float(value)]
    try:
        pattern = t._pattern(t.encoding()(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what}: {exc}") from None
    n = t.nbits()
    return [(pattern >> (n - 1 - i)) & 1 for i in range(n)]


def _names_of_outputs(f, record_fields) -> list[list[str]]:
    """The names of each output of `f`: for a field of a returned record its name, nested
    ones as ``field.sub``; for any other output each name of the variable returned, as
    `pylea.syntax.traced.Traced.names` gives them, the identifier returned first, except
    the names of inputs, which name the inputs."""
    try:
        named = f._named_variables()
    except ValueError:                  # made from a program, so its variables have no names
        named = {}
    inputs = set(f._input_names())
    by_wires: dict[tuple[int, ...], list[str]] = {}
    for name, x in named.items():
        if name not in inputs:
            by_wires.setdefault(x._wires(), []).append(name)
    labels = list(f._output_names())
    variables = f.output_variables()

    def fields_of(prefix: str, shape) -> list[str]:
        fields = record_fields(shape)
        if fields is None:
            return [prefix]
        return [n for field, t in fields
                for n in fields_of(f"{prefix}.{field}" if prefix else field, t)]

    names: list[list[str]] = []
    at = 0
    for shape in f._output_shapes():
        if record_fields(shape) is None:
            label = labels[at] if at < len(labels) else None
            found = [label] if label is not None and label not in inputs else []
            found.extend(n for n in by_wires.get(variables[at]._wires(), []) if n not in found)
            names.append(found)
            at += 1
        else:
            flat = fields_of("", shape)
            names.extend([n] for n in flat)
            at += len(flat)
    return names


def _wires_by_input(f, main) -> list[tuple[str, Any, tuple[int, ...]]]:
    """Each input of `f` with its name, type and the wires of the main body it takes."""
    out = []
    at = 0
    for name, t in zip(f._input_names(), f.input_types()):
        n = t._n_wires()
        out.append((name, t, tuple(main.inputs[at:at + n])))
        at += n
    return out
