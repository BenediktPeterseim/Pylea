"""Method resolution and dispatch shared by the query entry points.

Every query accepts `method` (``None``, ``"exact"``, ``"smc"``, ``"auto"``), the
sampling contract's options (`rel_err`, `floor`, `confidence`, `seed`, `strict`),
`max_time`, and the compile keyword arguments of `pylea.syntax.dpp.DPP.compiled`.
`resolve` checks every one of them and turns them into a `Contract`, an effective method
with its accuracy options:

  * Any other keyword argument raises `TypeError`, naming the closest valid one, under
    every method.  A value of the wrong type raises `TypeError` and one out of range
    `ValueError`: `rel_err` must lie in ``[0, 1)``, `confidence` in ``(0, 1)``, `floor`
    on the query's scale, `max_time` at least 0, `seed` a non-negative integer.  A
    `max_time` of infinity means no deadline.
  * ``rel_err = 0.0`` is a request for exactness and forces ``"exact"``; with
    ``"smc"`` or with a sampling option it raises.
  * With no method named, an exact-engine option (`order_finder`, `kappa`, `simplify`,
    `recompile`, or a `device` naming an accelerator) pins ``"exact"``: the option
    states how the answer must be computed, and the sampling engine cannot honour it.
  * Otherwise ``None`` resolves to `DEFAULT_METHOD`, and the sampling defaults are
    `DEFAULT_REL_ERR` and `DEFAULT_CONFIDENCE`.
  * Under ``"exact"``, whether named or pinned, a sampling option (a positive
    `rel_err`, `floor`, `confidence`, `seed`, or `strict`) raises rather than being
    silently ignored, the two asking for different engines.  `max_time` applies to
    both engines.
  * ``"smc"`` with an exact-engine option raises, since honouring it is impossible;
    under an explicit ``"auto"`` the options are allowed and reach the exact engine
    only, which the portfolio algorithm may or may not run.

`query_target` checks that what a query is given is a DPP it can answer, `at_values`
fixes the inputs of a DPP to the values the query is given, one per input, and
`refuse_wide_output` checks that the output has at most `MAX_OUTPUT_BITS` bits where the
query builds one value per bit pattern of the output.

`scalar_query` is the one dispatch every scalar entry point runs: the exact value in
this process or, under `max_time`, in the killable subprocess; the portfolio algorithm
under ``"auto"``; the certified sampling run under ``"smc"``.  A PP is answered through
its eliminated DPP where elimination covers it, and otherwise by the batched evaluation or
by particles, the two sampling lanes of a PP (`_of_a_pp`).

This module imports nothing from `pylea.sample` at module level: resolving to
``"exact"`` must leave the sampling machinery unimported, so that Python programs never
asking for it never load it.
"""
from __future__ import annotations

import difflib
import math
import numbers
import threading
import time
from dataclasses import dataclass

import numpy as np

from pylea.eval.backend import is_cpu_device
from pylea.syntax.compiled import COMPILE_OPTIONS, check_compile_options
from pylea.syntax.estimate import Estimate

# The method a query uses when none is named and no option pins one.  "auto" runs the
# portfolio algorithm, whose fast path answers every DPP the exact engine finds trivial
# with the exact value; exactness remains available by method="exact" or rel_err=0.0.
DEFAULT_METHOD = "auto"

# The portfolio algorithm's default accuracy target: relative error at the default
# confidence.
DEFAULT_REL_ERR = 0.01
DEFAULT_CONFIDENCE = 0.95

# Keyword arguments of `DPP.compiled` that only the exact engine understands.
_EXACT_ONLY = ("order_finder", "kappa", "simplify", "recompile")

# The widest output, in bits, of which `expectation` and `probability_mass_function`
# give the distribution: one value per bit pattern, ``2**20`` of them at most.  The
# sampling engine's limit on the output bits of a table is the same number.
MAX_OUTPUT_BITS = 20


def query_target(f, what: str, *, outputs: tuple | None = None, output_kind: str = ""):
    """`f`, checked to be a DPP or a PP that query `what` can answer.

    Raises `TypeError` for anything else, naming what to do instead, and `ValueError` for
    one whose output types are not `outputs`, where that is given; `output_kind`
    describes them in the message.

        >>> from pylea import DPP, Bool, flip
        >>> def coin() -> Bool:
        ...     return flip(0.5)
        >>> query_target(coin, "prob")
        Traceback (most recent call last):
          ...
        TypeError: prob needs a DPP or a PP; coin is a function not decorated with @DPP or @PP.  Decorate it with one of them.
    """
    from pylea.syntax.traced import Traced
    from pylea.semantics.likelihood_table import LikelihoodTable

    if not isinstance(f, Traced):
        if isinstance(f, LikelihoodTable):
            raise TypeError(f"{what} needs a DPP or a PP; got a LikelihoodTable.  Call the "
                            "table inside a DPP and query that DPP.")
        if callable(f) and hasattr(f, "__name__"):
            raise TypeError(f"{what} needs a DPP or a PP; {f.__name__} is a function not "
                            "decorated with @DPP or @PP.  Decorate it with one of them.")
        raise TypeError(f"{what} needs a DPP or a PP; got {f!r} ({type(f).__name__})")
    takes, gives = f.input_types(), f.output_types()
    if outputs is not None and gives != outputs:
        raise ValueError(
            f"{what} needs a {type(f).__name__} with {output_kind}; {f.name()!r} takes "
            f"{_types_in_words(takes)} and returns {_types_in_words(gives)}.")
    return f


def at_values(f, values: tuple, what: str):
    """The DPP without inputs whose queries are those of `f` at `values`, one value per
    parameter of `f`; `f` itself where it is a DPP without inputs.  For a PP, the DPP of
    the same semantics, `pylea.syntax.pp.PP.eliminated`.

    The result calls `f` with the values, each becoming a constant of its input's type,
    as an argument of a call does.  It is made once per DPP and tuple of values, so that
    a repeated query compiles once, as a query of a DPP without inputs does.

        >>> from pylea import DPP, Bool, flip
        >>> @DPP
        ... def noisy(x: Bool) -> Bool:
        ...     return x & flip(0.9) | ~x & flip(0.1)
        >>> at_values(noisy, (True,), "prob")
        <DPP noisy(True)() -> Bool>
        >>> at_values(noisy, (), "prob")
        Traceback (most recent call last):
          ...
        TypeError: prob: 'noisy' takes 1 input (x: Bool), so the query needs 1 value after the DPP; got 0

    Raises `TypeError` for a wrong number of values, as a call does, and for a variable
    among them, since a query is made of a DPP rather than inside one; a value its input's
    type cannot hold raises `ValueError`, as an argument of a call does.
    """
    from pylea.syntax.dpp import DPP
    from pylea.syntax.variable import Continuous, Variable

    declared = f._parameter_shapes()
    if len(values) != len(declared):
        names = f.parameter_names()
        inputs = ", ".join(f"{names[i]}: {t.__name__}" if i < len(names) else t.__name__
                           for i, t in enumerate(declared))
        raise TypeError(
            f"{what}: {f.name()!r} takes {len(declared)} "
            f"input{'' if len(declared) == 1 else 's'}"
            f"{f' ({inputs})' if inputs else ''}, so the query needs {len(declared)} "
            f"value{'' if len(declared) == 1 else 's'} after the DPP; got {len(values)}")
    for i, value in enumerate(f._flat_arguments(values, what)):
        if isinstance(value, (Variable, Continuous)):
            raise TypeError(
                f"{what}: value {i + 1} for {f.name()!r} is a variable of the DPP "
                f"{value.to_be_used_within().name()!r}; a query takes a value for each "
                f"input, such as True or an element of an Enum")
    return f._at(values) if values else f


def _types_in_words(types: tuple) -> str:
    """`types` by name, for a message."""
    return ", ".join(t.__name__ for t in types) if types else "nothing"


def refuse_wide_output(f, what: str) -> None:
    """Nothing, where the single output of `f` has at most `MAX_OUTPUT_BITS` bits;
    `ValueError` otherwise, before anything of the output's size is built."""
    output = f.output_types()[0]
    bits = output.nbits()
    if bits > MAX_OUTPUT_BITS:
        raise ValueError(
            f"{what} of {f.name()!r} would need a table of 2**{bits} entries, one per bit "
            f"pattern of its {bits}-bit output {output.__name__}; the limit is "
            f"2**{MAX_OUTPUT_BITS}.  Query an event about the output instead, with prob "
            "of a DPP returning a comparison such as 'x > 100'.")


@dataclass(frozen=True)
class Contract:
    """A query's effective method and accuracy options, every value checked.

    Under ``"exact"`` the sampling options hold their defaults: `rel_err` 0.0,
    `confidence` 1.0, no `floor`, no `seed`, `strict` False.  `max_time` is `None` for
    no deadline, otherwise a finite number of seconds at least 0.
    """

    method: str
    rel_err: float
    floor: float | None
    confidence: float
    max_time: float | None
    seed: int | None
    strict: bool


# The keyword arguments every query takes besides the compile options.
QUERY_OPTIONS = ("method", "rel_err", "floor", "confidence", "max_time", "seed", "strict")


def resolve(method: str | None, rel_err: float | None, compile_kwargs: dict, *,
            floor: float | None = None, confidence: float | None = None,
            max_time: float | None = None, seed: int | None = None,
            strict: bool = False, what: str = "query",
            floor_range: tuple[float, float] = (0.0, 1.0)) -> Contract:
    """The `Contract` of a query.

        >>> resolve(None, None, {})
        Contract(method='auto', rel_err=0.01, floor=None, confidence=0.95, max_time=None, seed=None, strict=False)
        >>> resolve(None, None, {"kappa": 20}).method
        'exact'
        >>> resolve("auto", None, {}).rel_err, resolve(None, 0.05, {}).method
        (0.01, 'auto')
        >>> resolve(None, 0.0, {}).method, resolve("exact", None, {}).rel_err
        ('exact', 0.0)
        >>> resolve("exact", None, {}, seed=3)
        Traceback (most recent call last):
          ...
        ValueError: seed configure(s) the sampling engine and cannot be honoured under method='exact'; remove them or use method='smc' or 'auto'

    `what` names the query in messages.  A keyword in `compile_kwargs` that is neither a
    compile option nor a query option raises `TypeError`, with the closest valid name:

        >>> resolve(None, None, {"max_tme": 5}, what="prob")
        Traceback (most recent call last):
          ...
        TypeError: prob() got an unexpected keyword argument 'max_tme'; did you mean 'max_time'?

    A value of the wrong type raises `TypeError`, and one out of range `ValueError`.
    `floor` must lie in `floor_range`.  A `max_time` of infinity, or too large for
    `threading` to wait for, means no deadline:

        >>> resolve(None, None, {}, max_time=float("inf")).max_time is None
        True
    """
    for name in compile_kwargs:
        if name not in COMPILE_OPTIONS:
            close = difflib.get_close_matches(name, COMPILE_OPTIONS + QUERY_OPTIONS, n=1)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            raise TypeError(f"{what}() got an unexpected keyword argument {name!r}{hint}")
    check_compile_options(**compile_kwargs)
    if method not in (None, "exact", "smc", "auto", "batched"):
        raise ValueError(f"method must be 'exact', 'smc', 'batched' or 'auto'; got "
                         f"{method!r}")
    if rel_err is not None:
        rel_err = _real("rel_err", rel_err)
        if not 0.0 <= rel_err < 1.0:
            raise ValueError(f"rel_err must lie in [0, 1); got {rel_err!r}")
    if confidence is not None:
        confidence = _real("confidence", confidence)
        if not 0.0 < confidence < 1.0:
            raise ValueError(f"confidence must lie strictly in (0, 1); got {confidence!r}")
    if floor is not None:
        floor = _real("floor", floor)
        low, high = float(floor_range[0]), float(floor_range[1])
        if not low <= floor <= high:
            raise ValueError(f"floor must lie in [{low!r}, {high!r}]; got {floor!r}")
    if max_time is not None:
        max_time = _real("max_time", max_time, finite=False)
        if math.isnan(max_time) or max_time < 0.0:
            raise ValueError(f"max_time must be None or a number of seconds at least 0; "
                             f"got {max_time!r}")
        if max_time >= threading.TIMEOUT_MAX:
            max_time = None
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            raise TypeError(f"seed must be None or a non-negative integer; got {seed!r}")
        if seed < 0:
            raise ValueError(f"seed must be None or a non-negative integer; got {seed!r}")
        seed = int(seed)
    if not isinstance(strict, (bool, np.bool_)):
        raise TypeError(f"strict must be True or False; got {strict!r}")
    strict = bool(strict)

    pinning = [name for name in _EXACT_ONLY if name in compile_kwargs]
    if not is_cpu_device(compile_kwargs.get("device")):
        pinning.append(f"device={compile_kwargs.get('device')!r}")
    sampling = [name for name, value in (("floor", floor), ("confidence", confidence),
                                         ("seed", seed))
                if value is not None]
    if strict:
        sampling.append("strict")
    if rel_err == 0.0:
        if method in ("smc", "batched"):
            raise ValueError(f"rel_err=0 asks for the exact value, which method={method!r} "
                             "cannot give; give a positive rel_err or use method='exact'")
        if sampling:
            raise ValueError(
                f"rel_err=0 asks for the exact value, which {', '.join(sampling)} "
                f"cannot configure; remove {', '.join(sampling)} or give a positive "
                "rel_err")
        return Contract("exact", 0.0, None, 1.0, max_time, None, False)
    if rel_err is not None:
        sampling.insert(0, "rel_err")
    if method is None:
        if pinning and sampling:
            raise ValueError(
                f"{', '.join(pinning)} configure(s) the exact engine, but "
                f"{', '.join(sampling)} need(s) the sampling engine; name a method to say "
                "which is meant")
        method = "exact" if pinning else DEFAULT_METHOD
    if method == "exact":
        if sampling:
            raise ValueError(
                f"{', '.join(sampling)} configure(s) the sampling engine and cannot be "
                "honoured under method='exact'; remove them or use method='smc' or "
                "'auto'")
        return Contract("exact", 0.0, None, 1.0, max_time, None, False)
    if method in ("smc", "batched") and pinning:
        raise ValueError(
            f"{', '.join(pinning)} configure(s) the exact engine and cannot be "
            f"honoured under method={method!r}; remove them or use method='exact' or "
            "'auto'")
    return Contract(method, DEFAULT_REL_ERR if rel_err is None else rel_err,
                    floor, DEFAULT_CONFIDENCE if confidence is None else confidence,
                    max_time, seed, strict)


def _real(name: str, value, finite: bool = True) -> float:
    """`value` as a float; `TypeError` unless it is a real number that is not a `bool`,
    `ValueError` where `finite` and it is not finite."""
    if type(value) is not float and (isinstance(value, (bool, np.bool_))
                                     or not isinstance(value, numbers.Real)):
        raise TypeError(f"{name} must be a number; got {value!r}")
    try:
        value = float(value)
    except OverflowError:                       # an integer beyond the float range
        value = math.inf if value > 0 else -math.inf
    if finite and not math.isfinite(value):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return value


@dataclass(frozen=True)
class ExactTable:
    """The exact engine's answer to a table query: the evaluator's `array` and the
    `log_scale` it took out, kept apart so that a caller can normalise before folding the
    scale in, the query's `elapsed` seconds, and its `trace`."""

    array: np.ndarray
    log_scale: float
    elapsed: float
    trace: tuple[str, ...] = ()

    @property
    def target_met(self) -> bool:
        """True: an exact answer meets every accuracy target."""
        return True


def table_query(dpp, contract: Contract, compile_kwargs: dict, *,
                normalised_contract: bool, what: str, alternative=None):
    """The answer to one table query over a DPP without inputs under `contract`: an
    `ExactTable`, or the `pylea.sample.run.TableOutcome` of a certified sampling run.

    Under ``"exact"`` the exact engine answers, in this process or, under `max_time`, in
    its subprocess; under ``"smc"`` the sampling engine does; under ``"auto"``
    `pylea.sample.portfolio.decide_table` chooses between them.  `normalised_contract`
    says whether the table's entries are certified relative to its total, as a
    distribution wants.  `alternative` is the batched evaluation of the PP whose
    eliminated DPP `dpp` is, the second sampling lane of ``"auto"``.
    """
    if not _is_dpp(dpp):
        lane = _BatchedLane(dpp, contract, what, table=True) if normalised_contract else None
        result = _of_a_pp(dpp, contract, what, lambda eliminated: table_query(
            eliminated, contract, compile_kwargs, normalised_contract=normalised_contract,
            what=what, alternative=lane), _BatchedLane(dpp, contract, what, table=True),
            _ParticlesLane(dpp, contract, what, table=True,
                           normalised_contract=normalised_contract))
        assert not isinstance(result, Estimate)
        return result
    _refuse_batched(dpp, contract, what)
    if contract.method == "smc":
        from pylea.sample.query import certified_table

        return certified_table(
            dpp, rel_err=contract.rel_err, confidence=contract.confidence,
            floor=contract.floor, max_time=contract.max_time, seed=contract.seed,
            normalised_contract=normalised_contract, what=what)
    if contract.method == "auto":
        from pylea.sample.portfolio import decide_table

        return decide_table(
            dpp, rel_err=contract.rel_err, confidence=contract.confidence,
            floor=contract.floor, max_time=contract.max_time, seed=contract.seed,
            normalised_contract=normalised_contract, what=what,
            compile_kwargs=compile_kwargs, alternative=alternative)
    started = time.perf_counter()
    if contract.max_time is None:
        array, log_scale = dpp.compiled(**compile_kwargs).matrix()
    else:
        from pylea.sample.exact_lane import exact_matrix_within

        array, log_scale = exact_matrix_within(dpp, contract.max_time, compile_kwargs)
    return ExactTable(array, log_scale, time.perf_counter() - started)


def refuse_stray_mass(distribution: np.ndarray, patterns, type_name: str,
                      what: str) -> None:
    """Nothing, where no probability in `distribution` lies outside `patterns`, the bit
    patterns that encode a value of the type named `type_name`; `ValueError` otherwise.

    `pylea.syntax.variable.Variable.uniform_bits` puts mass on such patterns for a type
    whose number of values is not a power of two, and a query over the type's values is
    then undefined.

        >>> refuse_stray_mass(np.array([0.5, 0.5, 0.0, 0.0]), [0, 1, 2], "Three", "query")
        >>> refuse_stray_mass(np.array([0.25] * 4), [0, 1, 2], "Three", "query")
        Traceback (most recent call last):
          ...
        ValueError: query is undefined: probability 0.25 lies on bit patterns that encode no value of Three.
    """
    has_value = np.zeros(distribution.shape, dtype=bool)
    has_value[list(patterns)] = True
    # Summed over the patterns that encode nothing rather than taken as one minus the
    # rest, so that the exact zeros the DPP puts there stay exactly zero.
    stray = float(distribution[~has_value].sum())
    if stray > 0.0:
        raise ValueError(
            f"{what} is undefined: probability {stray:.4g} lies on bit patterns that "
            f"encode no value of {type_name}.")


def scalar_query(dpp, contract: Contract, compile_kwargs: dict, *, what: str, values,
                 exact_value, exact_from_matrix, forbidden=None,
                 affine: tuple[float, float] = (1.0, 0.0), alternative=None) -> Estimate:
    """The answer to one scalar query under `contract`.

    `exact_value` computes the exact answer in this process and `exact_from_matrix`
    maps a subprocess result's ``(array, scale)`` to it; `values`, `forbidden` and
    `affine` describe the sampled quantity as `pylea.sample.query.certified_scalar`
    takes them.  The result is an `pylea.syntax.estimate.Estimate` under every method.

    For a PP, `dpp` is a PP without inputs, answered as `_of_a_pp` says; `alternative` is
    then, for its eliminated DPP, its batched evaluation, the second sampling lane of
    ``"auto"`` (`pylea.sample.portfolio.decide_scalar`).
    """
    if not _is_dpp(dpp):
        lane = _BatchedLane(dpp, contract, what, values=values, forbidden=forbidden,
                            affine=affine)
        result = _of_a_pp(dpp, contract, what, lambda eliminated: scalar_query(
            eliminated, contract, compile_kwargs, what=what, values=values,
            exact_value=exact_value, exact_from_matrix=exact_from_matrix,
            forbidden=forbidden, affine=affine, alternative=lane), lane,
            _ParticlesLane(dpp, contract, what, values=values, forbidden=forbidden,
                           affine=affine))
        assert isinstance(result, Estimate)
        return result
    _refuse_batched(dpp, contract, what)
    if contract.method == "exact":
        started = time.perf_counter()
        if contract.max_time is None:
            value = exact_value()
        else:
            from pylea.sample.exact_lane import exact_matrix_within

            array, scale = exact_matrix_within(dpp, contract.max_time, compile_kwargs)
            value = exact_from_matrix(array, scale)
        return Estimate.from_exact(value, elapsed=time.perf_counter() - started)
    if contract.method == "auto":
        from pylea.sample.portfolio import decide_scalar

        result = decide_scalar(
            dpp, values, rel_err=contract.rel_err, confidence=contract.confidence,
            floor=contract.floor, max_time=contract.max_time, seed=contract.seed,
            what=what, exact_value=exact_value,
            exact_from_matrix=exact_from_matrix, compile_kwargs=compile_kwargs,
            forbidden=forbidden, affine=affine, alternative=alternative)
    else:
        from pylea.sample.query import certified_scalar

        result = certified_scalar(
            dpp, values, rel_err=contract.rel_err, confidence=contract.confidence,
            floor=contract.floor, max_time=contract.max_time, seed=contract.seed,
            what=what, forbidden=forbidden, affine=affine)
    report_missed_target(result, contract, what, result.target_met,
                         f"{float(result):.4g} in [{result.low:.4g}, {result.high:.4g}]")
    return result


def _is_dpp(f) -> bool:
    """Whether `f` is a DPP, as opposed to a PP."""
    from pylea.syntax.dpp import DPP

    return isinstance(f, DPP)


def _refuse_batched(dpp, contract: Contract, what: str) -> None:
    """Nothing, unless `contract` asks a DPP for the batched evaluation: `ValueError`."""
    if contract.method == "batched":
        raise ValueError(f"{what}: method='batched' samples the parameters of a PP, and "
                         f"{dpp.name()!r} is a DPP, which has none; use method='exact', "
                         "'smc' or 'auto'")


def _of_a_pp(pp, contract: Contract, what: str, of_the_dpp, batched: _BatchedLane,
             particles: _ParticlesLane):
    """The answer to a query of `pp`, a PP without inputs: by the batched evaluation, the
    lane `batched`, under ``"batched"``; otherwise from the DPP of the same semantics,
    elimination's, by `of_the_dpp`, which answers it as a query of a DPP under the same
    method.  Where elimination refuses the PP, by particles, the lane `particles`, under
    ``"smc"``; and under ``"auto"`` by the batched evaluation where its pilot predicts a
    time below `pylea.sample.cost_model.T_FAST_S`, as the portfolio algorithm commits a
    fast lane, and otherwise by the lane whose pilot predicts the shorter time, of those
    that do not refuse the PP.  The batched evaluation computes the discrete part exactly
    at each sample, which particles sample.  A scalar answer of a lane has its missed
    target reported here.

    Raises what elimination raises under ``"exact"``, what the batched evaluation raises
    under ``"batched"``, what particles raise under ``"smc"``, and under ``"auto"``
    `pylea.pp.fragment.BatchedEvaluationInfeasible` naming every reason where both lanes
    refuse.
    """
    from pylea.compile.lower import ExactInferenceInfeasible

    if contract.method == "batched":
        return _reported(batched.run(None, _seconds_of(contract)), contract, what)
    try:
        eliminated = pp.eliminated()
    except ExactInferenceInfeasible as refused:
        if contract.method == "smc":
            return _reported(particles.answer(), contract, what)
        if contract.method == "auto":
            return _reported(_without_elimination(pp, what, str(refused), batched,
                                                  particles, contract), contract, what)
        raise
    return of_the_dpp(eliminated)


def _without_elimination(pp, what: str, refused: str, batched: _BatchedLane,
                         particles: _ParticlesLane, contract: Contract):
    """The answer of the faster of the two sampling lanes, as `_of_a_pp` says, with the
    choice in its trace."""
    from dataclasses import replace

    from pylea.pp.fragment import BatchedEvaluationInfeasible

    from pylea.sample.cost_model import T_FAST_S

    started = time.perf_counter()
    b_seconds, b_line = batched.seconds()
    lines = [f"elimination refused: {refused}", b_line]
    if batched.refused is None and b_seconds <= T_FAST_S:
        take_particles = False
        lines.append(f"batched evaluation chosen; its predicted time is below {T_FAST_S} s")
    else:
        p_seconds, p_line = particles.seconds()
        if batched.refused is not None and particles.refused is not None:
            raise BatchedEvaluationInfeasible(
                f"{what}: no engine computes {pp.name()!r}: {refused}; and "
                f"{batched.refused}; and particles: {particles.refused}")
        take_particles = batched.refused is not None or (
            particles.refused is None and p_seconds < b_seconds)
        lines += [p_line, f"{'particles' if take_particles else 'batched evaluation'} "
                          "chosen"]
    remaining = _seconds_of(contract) - (time.perf_counter() - started)
    result = (particles if take_particles else batched).run(None, max(remaining, 0.0))
    trace = tuple(lines)
    if isinstance(result, Estimate):
        return result.replace(trace=trace + result.trace)
    return replace(result, trace=trace + result.trace)


def _seconds_of(contract: Contract) -> float:
    """The seconds `contract` allows, infinite without `max_time`."""
    return math.inf if contract.max_time is None else contract.max_time


def _reported(result, contract: Contract, what: str):
    """`result`, its missed target reported where it is a scalar answer; the caller of a
    table query reports a table's."""
    if isinstance(result, Estimate):
        report_missed_target(result, contract, what, result.target_met,
                             f"{float(result):.4g} in [{result.low:.4g}, {result.high:.4g}]")
    return result


class _BatchedLane:
    """The batched evaluation of the PP `pp` as a sampling lane: the second lane of the
    portfolio algorithm on its eliminated DPP (`pylea.sample.portfolio.decide_scalar`), and
    one of the two where elimination refuses it (`_of_a_pp`).  `seconds` predicts its time
    from one part (`pylea.pp.certified.batched_seconds`), infinite where it refuses the PP,
    which `refused` then says; `run` answers the query, a scalar or, with `table`, a
    table."""

    def __init__(self, pp, contract: Contract, what: str, *, values=None, forbidden=None,
                 affine: tuple[float, float] = (1.0, 0.0), table: bool = False):
        self.pp, self.contract, self.what = pp, contract, what
        self.values, self.forbidden, self.affine, self.table = values, forbidden, affine, table
        self.refused: str | None = None

    def seconds(self) -> tuple[float, str]:
        from pylea.pp.certified import batched_seconds, batched_table_seconds
        from pylea.pp.fragment import BatchedEvaluationInfeasible

        c = self.contract
        try:
            if self.table:
                return batched_table_seconds(self.pp, rel_err=c.rel_err,
                                             confidence=c.confidence, floor=c.floor,
                                             seed=c.seed, what=self.what)
            assert self.values is not None
            return batched_seconds(self.pp, self.values, rel_err=c.rel_err,
                                   confidence=c.confidence, seed=c.seed, what=self.what,
                                   forbidden=self.forbidden, affine=self.affine)
        except BatchedEvaluationInfeasible as exc:
            self.refused = str(exc)
            return math.inf, f"batched evaluation refused: {exc}"

    def run(self, stop, remaining: float):
        from pylea.pp.certified import batched_scalar, batched_table

        max_time = None if math.isinf(remaining) else remaining
        if self.table:
            return batched_table(self.pp, rel_err=self.contract.rel_err,
                                 confidence=self.contract.confidence,
                                 floor=self.contract.floor, max_time=max_time,
                                 seed=self.contract.seed, what=self.what, stop=stop)
        assert self.values is not None
        return batched_scalar(self.pp, self.values, rel_err=self.contract.rel_err,
                              confidence=self.contract.confidence, floor=self.contract.floor,
                              max_time=max_time, seed=self.contract.seed, what=self.what,
                              forbidden=self.forbidden, affine=self.affine, stop=stop)


class _ParticlesLane:
    """Particles (`pylea.pp.particles`) for the PP `pp`, the sampling engine of a PP that
    elimination refuses: `answer` runs the query; `seconds` predicts its time from its
    pilot, infinite where particles refuse the PP, which `refused` then says; `run` answers
    the query after that pilot.  A scalar, or with `table` a table, normalised where
    `normalised_contract`."""

    def __init__(self, pp, contract: Contract, what: str, *, values=None, forbidden=None,
                 affine: tuple[float, float] = (1.0, 0.0), table: bool = False,
                 normalised_contract: bool = True):
        self.pp, self.contract, self.what = pp, contract, what
        self.values, self.forbidden, self.affine, self.table = values, forbidden, affine, table
        self.normalised_contract = normalised_contract
        self.refused: str | None = None
        self._piloted = None
        self._floor = 0.0

    def answer(self):
        from pylea.pp.particles import certified_scalar, certified_table

        c = self.contract
        if self.table:
            return certified_table(self.pp, rel_err=c.rel_err, confidence=c.confidence,
                                   floor=c.floor, max_time=c.max_time, seed=c.seed,
                                   normalised_contract=self.normalised_contract,
                                   what=self.what)
        assert self.values is not None
        return certified_scalar(self.pp, self.values, rel_err=c.rel_err,
                                confidence=c.confidence, floor=c.floor, max_time=c.max_time,
                                seed=c.seed, what=self.what, forbidden=self.forbidden,
                                affine=self.affine)

    def seconds(self) -> tuple[float, str]:
        from pylea.pp.particles import piloted, table_floor
        from pylea.sample.query import origin_of
        from pylea.sample.run import Deadline

        c = self.contract
        try:
            if self.table:
                self._floor = table_floor(self.pp, c.rel_err, c.floor)
                values = np.ones(1 << sum(t.nbits() for t in self.pp.output_types()))
            else:
                assert self.values is not None
                values = self.values
            self._piloted = piloted(self.pp, values, rel_err=c.rel_err,
                                    confidence=c.confidence, deadline=Deadline.after(
                                        c.max_time), seed=c.seed,
                                    origin=0.0 if self.table else origin_of(self.affine))
        except ValueError as exc:
            self.refused = str(exc)
            return math.inf, f"particles refused: {exc}"
        _, report, _ = self._piloted
        seconds = (report.table_seconds(self._floor, c.rel_err, c.confidence,
                                        self.normalised_contract)
                   if self.table else report.predicted_seconds)
        return seconds, f"particles: predicted {seconds:.3g} s"

    def run(self, stop, remaining: float):
        from pylea.pp.particles import scalar_run, table_run
        from pylea.sample.run import Deadline

        assert self._piloted is not None
        program, report, run_sequence = self._piloted
        c = self.contract
        deadline = Deadline.after(None if math.isinf(remaining) else remaining)
        if self.table:
            return table_run(program, report, run_sequence, rel_err=c.rel_err,
                             confidence=c.confidence, floor=self._floor,
                             normalised_contract=self.normalised_contract,
                             deadline=deadline, stop=stop, pp=self.pp, seed=c.seed)
        assert self.values is not None
        return scalar_run(program, report, run_sequence, self.values, rel_err=c.rel_err,
                          confidence=c.confidence, floor=c.floor, deadline=deadline,
                          forbidden=self.forbidden, affine=self.affine, stop=stop,
                          pp=self.pp, seed=c.seed)


def report_missed_target(result, contract: Contract, what: str, target_met: bool,
                         returned: str) -> None:
    """Nothing where `target_met`; otherwise the
    `pylea.sample.estimate.TargetNotMet` warning at the caller's line, or
    `pylea.sample.estimate.TargetNotMetError` carrying `result` under `contract.strict`.

    Every public query function calls this once, on the object it returns; `returned`
    describes that object in a few words.
    """
    if target_met:
        return
    from pylea.sample.estimate import notify_missed_target

    notify_missed_target(result, target_met=target_met, strict=contract.strict,
                         what=what, contract=contract, returned=returned)
