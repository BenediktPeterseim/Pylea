"""The parameter fragment: the PPs the batched evaluation computes, and how it treats each
parameter.

The batched evaluation samples some parameters and computes everything else exactly at
each sample.  A PP is in its fragment where

1. every continuous value is computed from draws, numbers, inputs and terms, and not from
   a discrete variable the PP computes, which the rewrite of selections
   (`pylea.pp.selections`), applied first, ensures for every PP whose selections it spells
   out, leaving the discrete arguments of each term constants;
2. every parameter drawn inside the program of a term, at any depth, is eliminated
   (`pylea.pp.eliminate`), since a term is computed exactly at each sample: none of them
   is read through an operation the Gauss rules do not cover, or by a coin flip that also
   reads an argument of the term;
3. the program of every term has discrete outputs, which recording a term checks.

`analysis` checks this, raising `BatchedEvaluationInfeasible` with the reason, and sorts
the parameters drawn outside every term.  A parameter is *sampled* where a reader the rules
do not cover reads it (a comparison, `map`, `log`, `Phi`, `minimum`, `maximum`, a division
by a parameter, a coin flip of a polynomial whose Bernstein coefficients leave ``[0, 1]``),
where its prior has no Gauss rule, where it reaches a continuous output or the argument of
a term, where a coin flip or categorical draw reading it also reads a sampled value, or
where another stick of its Dirichlet draw is sampled, a draw being sampled as a whole.
Rule 2 of elimination is decided first, so a conjugate observation updates the prior a
parameter is sampled from.  Every other parameter is *eligible* for a Gauss rule.

    >>> from pylea import PP, Bool, Probability, flip
    >>> @PP
    ... def checked() -> Bool:
    ...     theta = Probability.beta(2, 8)
    ...     rho = Probability.beta(1, 1)
    ...     return (theta <= 0.5) & flip(theta) & flip(rho)
    >>> eliminator, _, _, _ = analysis(checked.program(), checked._describe)
    >>> [(p.where, p.sampled) for p in eliminator.params]
    [("Probability.beta(2, 8) at step 1 of 'checked'", True), ("Probability.beta(1, 1) at step 2 of 'checked'", False)]
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pylea.pp.eliminate import Value, _Eliminator, _Instance
    from pylea.pp.ir import PPProgram


class BatchedEvaluationInfeasible(Exception):
    """The batched evaluation does not compute this PP; the message says why."""


def analysis(program: PPProgram, describe: Callable[[int, int], str]
             ) -> tuple[_Eliminator, _Instance, list[Value | None], tuple[int | None, ...]]:
    """The analysis of the batched evaluation of `program`, a PP without inputs, after its
    selections are rewritten into their readers (`pylea.pp.selections`): the eliminator
    holding every parameter, sorted, the analysis of the main body, the values of its
    outputs, and for each output of `program` the selector bits it became where it is a
    selection (`pylea.pp.selections.Rewritten.outputs`).  `describe` says what a message
    calls the step at a body and an op position.

    Raises `BatchedEvaluationInfeasible` for a PP outside the fragment, naming the step and
    the reason, and `ValueError` for a main body with inputs, which a query fixes first.
    """
    from pylea.pp.eliminate import _Eliminator
    from pylea.pp.selections import rewritten

    root = program.main
    if root.inputs:
        raise ValueError("the batched evaluation needs a PP without inputs; a query fixes "
                         "them first")
    rewrite = rewritten(program, describe, BatchedEvaluationInfeasible,
                        selected_outputs=True)
    program, describe, shape = rewrite.program, rewrite.describe, rewrite.outputs
    eliminator = _Eliminator(program, describe, sampling=True)
    eliminator.groups = rewrite.groups
    eliminator.guards = rewrite.guards
    top, outputs = eliminator.analyse(program.root, [])
    eliminator.decide(top)
    eliminator.classify(top, outputs)
    return eliminator, top, outputs, shape
