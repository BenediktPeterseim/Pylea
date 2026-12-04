"""Subprocess worker evaluating a DPP on the exact engine.

The portfolio algorithm's hedge runs the exact lane in a fresh process so that it can be
killed the moment the sampling lane certifies, or the moment a deadline passes; a worker
thread would instead hold the interpreter lock through the Python-heavy order search and
starve the sampler.  The protocol is one pickled request on stdin, ``(mode, program,
compile_kwargs, name)`` with `program` a `pylea.ir.program.Program` and `name` the DPP's
name, for messages, and one pickled response on stdout.  Mode ``"evaluate"`` compiles with
the full ladder and evaluates, responding with `array` and `scale` as
`pylea.syntax.compiled.Compiled.matrix` returns them, plus `trace`; mode ``"predict"``
compiles a greedy plan of the program without its dead steps (`live`), and where its
prediction misses the portfolio algorithm's fast path also of the program with its
constants propagated (`propagated`), and responds with `predicted_ms` and `propagated`,
as `refined_prediction` gives them, so the portfolio
algorithm can budget the predictor by killing this process; mode ``"importance"`` takes
for `program` the split program of `pylea.syntax.importance`, the number of variables and
whether the DPP conditions on nothing, and responds with the `parts` of
`pylea.syntax.importance.exact_parts`, so that importance measures under `max_time` stop at
the deadline.  Any failure becomes an `error`
string; a refusal, `pylea.compile.lower.ExactInferenceInfeasible`, also carries the
exception itself under `infeasible`, so that the caller raises it as it is and the
portfolio algorithm can tell a refusal from a failure.  Pickling the traced `Program`
rather than re-importing the DPP keeps the worker independent of where the DPP was
defined.

The worker is served by `pylea.compile._process_tree.serve`, which reads the request
inside its error handling, so a request that cannot be read, such as one naming a class
the worker cannot import, is answered with an `error` string too.  It is run by
`pylea.compile._process_tree.ProcessTree`, so that killing it also kills the processes it
started: the order search of the planner's last stage, and the processes that search
starts.  It starts no process before it has read the request, and once it has read it, the
end of its standard input stops it, since the parent keeps that open while it waits.
"""
from __future__ import annotations

import math


def evaluate_program(program, compile_kwargs: dict, name: str | None = None):
    """`program`'s root matrix and log scale, through the same `planned`,
    `chosen_backend` and `evaluated_matrix` pipeline `Compiled` evaluates with."""
    from pylea.syntax.compiled import (
        DEFAULT_KAPPA, chosen_backend, evaluated_matrix, planned,
    )

    _program, plans, root, trace = planned(
        program, compile_kwargs.get("order_finder"),
        compile_kwargs.get("kappa", DEFAULT_KAPPA),
        compile_kwargs.get("simplify", True), name)
    backend = chosen_backend(plans, compile_kwargs.get("device"))
    array, scale, _path = evaluated_matrix(plans, root, backend)
    return array, scale, trace


def live(program):
    """`program` without the steps whose results nothing reads, by
    `pylea.simplify.dce.dce`: the program the exact engine contracts wherever its
    contraction costs more than one compile, since dead-code elimination is the first rule
    of the planner's simplification stage.  The probes price it rather than `program`:
    dead steps can join many variables, so that a greedy tree over them costs decades more
    than any contraction the exact engine runs, while removing them takes time linear in
    the size of `program` and leaves the semantics unchanged."""
    from pylea.simplify.dce import dce
    return dce(program)


def probe_compile_kwargs(compile_kwargs: dict) -> dict:
    """The compile options of the greedy exact-cost probe: cotengra's greedy tree, no
    simplification beyond the removal of dead steps that `live` makes first, and the
    query's `kappa`.

    `pylea.sample.portfolio` compiles the live program with these in this process, and
    this worker likewise, both through `pylea.syntax.compiled.planned`, so the two probes
    price the exact lane identically.
    """
    from pylea.compile.order import GreedyOrderFinder
    from pylea.syntax.compiled import DEFAULT_KAPPA

    return {"order_finder": GreedyOrderFinder(), "simplify": False,
            "kappa": compile_kwargs.get("kappa", DEFAULT_KAPPA)}


def propagated(program):
    """`live(program)` with its constants propagated: the fixpoint of the rules
    `pylea.simplify.dce`, `pylea.simplify.inline` (of bodies called once),
    `pylea.simplify.const_fold` and `pylea.simplify.bool_rules`, which the planner's
    simplification stage applies before contracting.  A coin flip of probability 0 or 1,
    as a setting of a model is, decides the gates reading it through the Boolean
    identities, and with them whole parts of a program, which a greedy tree over the
    live program still prices.  None of the rules copies a body."""
    from pylea.simplify import bool_rules, const_fold, dce, fixpoint, inline
    return fixpoint(live(program), (dce, inline, const_fold, bool_rules))


def greedy_ms(program, compile_kwargs: dict, kappa: int | None,
              name: str | None = None) -> float:
    """The predicted evaluation cost, in milliseconds, of the greedy plan of `program` as
    it is, at `kappa`, compiled with `probe_compile_kwargs`.

    Raises `pylea.compile.lower.ExactInferenceTooLarge` where the DPP exceeds the size
    limit of `kappa`.
    """
    from pylea.compile.cost import predicted_ms
    from pylea.syntax.compiled import planned

    options = probe_compile_kwargs(compile_kwargs)
    _program, plans, _root, _trace = planned(program, options["order_finder"], kappa,
                                             options["simplify"], name)
    return predicted_ms(plans)


def predict_program(program, compile_kwargs: dict, name: str | None = None) -> float:
    """The predicted evaluation cost, in milliseconds, of the greedy plan of the live
    program, `live`.

    Raises `pylea.compile.lower.ExactInferenceTooLarge` where the DPP exceeds the size
    limit of the query's `kappa`.
    """
    return greedy_ms(live(program), compile_kwargs,
                     probe_compile_kwargs(compile_kwargs)["kappa"], name)


def refined_prediction(program, compile_kwargs: dict,
                       name: str | None = None) -> tuple[float, bool]:
    """The portfolio algorithm's prediction of the exact lane, in milliseconds, and
    whether it is that of the program with its constants propagated: `predict_program`,
    and where that is not below `pylea.sample.cost_model.T_FAST_S`, the smaller of it and
    the greedy plan's prediction for `propagated(program)`, as the planner keeps the
    cheaper of its stages.

    Raises `pylea.compile.lower.ExactInferenceTooLarge` where both exceed the size limit
    of the query's `kappa`.
    """
    from pylea.compile.lower import ExactInferenceTooLarge
    from pylea.sample.cost_model import T_FAST_S

    try:
        first = predict_program(program, compile_kwargs, name)
    except ExactInferenceTooLarge:
        first = math.inf
    if first < T_FAST_S * 1e3:
        return first, False
    try:
        second = greedy_ms(propagated(program), compile_kwargs,
                           probe_compile_kwargs(compile_kwargs)["kappa"], name)
    except ExactInferenceTooLarge:
        if math.isinf(first):
            raise
        return first, False
    return (second, True) if second < first else (first, False)


def _handle(request) -> dict:
    from pylea.compile._process_tree import error_response
    from pylea.compile.lower import ExactInferenceInfeasible

    mode, program, compile_kwargs, name = request
    try:
        if mode == "predict":
            ms, refined = refined_prediction(program, compile_kwargs, name)
            return {"predicted_ms": ms, "propagated": refined}
        if mode == "importance":
            from pylea.syntax.importance import exact_parts

            split, n, discardable = program
            return {"parts": exact_parts(split, n, discardable, compile_kwargs, name)}
        array, scale, trace = evaluate_program(program, compile_kwargs, name)
    except ExactInferenceInfeasible as exc:
        return {**error_response(exc), "infeasible": exc}
    return {"array": array, "scale": scale, "trace": trace}


def main() -> None:
    from pylea.compile._process_tree import serve

    serve(_handle)


if __name__ == "__main__":
    main()
