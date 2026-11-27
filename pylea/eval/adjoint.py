"""Environments of leaves, by a backward pass through the root's plan.

The environment of a leaf, for a seed `g` over the entries of the root's result, is the
contraction of every other matrix of the root's network, weighted by `g`, with the leaf's
own axes left open.  A plan's result is linear in each of its leaves, every leaf being one
factor of the product the network sums, so the environment is the derivative of
``g . result`` by the leaf's matrix, and the leaf's matrix contracted with its environment
gives ``g . result``:

    >>> from pylea import DPP, Bool, flip
    >>> from pylea.compile.lower import compile_program
    >>> @DPP
    ... def both() -> Bool:
    ...     return flip(0.5) & flip(0.25)
    >>> plans, root = compile_program(both.program())
    >>> [env] = environments(plans, root, [0], [np.array([0.0, 1.0])])
    >>> env[0].array.round(4).tolist()          # flip(0.5): P(true | false), P(true | true)
    [0.0, 0.25]

`environments` gives them for the leaves asked for, all from one pass per seed, which runs
each step of the plan in reverse with the operations of the forward pass: a contraction by
two products, each with the other operand; a permutation by its inverse; a sum by spreading
its values back over the axes summed; a selection by placing its values at the selected
position; a diagonal and a spread by each other.  The bodies the root calls are evaluated
as `pylea.eval.interp.evaluate` evaluates them, and their results are leaves.  Only the
values on the way to a leaf asked for are followed.

**Every array carries the certificate of `pylea.eval.interp`**, by the same rules: a
backward product is a contraction of two non-negative arrays, and the adjoints of one value
from several slices are added as slices are.  An environment is accepted as
`pylea.eval.interp.evaluate_certified` accepts a result, and otherwise all of them are
computed again in float64 on the CPU, and then with an exponent per entry.

**Memory.**  The backward product of a contraction reads the forward value of the other
operand, which the forward pass would have dropped.  Forward values are therefore held
within a budget of entries, and a value not held is computed again from those held below
it when it is read.  Each value is read once, by the backward step of its one consumer, and
dropped then.  A recomputation holds the values the backward pass reads next, nearest the
value recomputed first, as far as the budget allows, so that descending into the part just
recomputed does not compute it again.  A value is therefore computed again at most once for
each contraction above it in the plan, which bounds the work by the forward pass's times
one more than the depth of the contraction tree; with a budget holding every value read,
nothing is computed again.
"""
from __future__ import annotations

import math
from collections import ChainMap
from dataclasses import dataclass
from math import prod
from typing import Sequence

import numpy as np

from pylea.compile.lower import MAX_TENSOR_ENTRIES
from pylea.compile.network import Ones, Tensor
from pylea.compile.plan import (
    Contract, Diagonal, Load, Plan, Reduce, Select, Spread, Transpose, operands,
)
from pylea.eval import kernels as K
from pylea.eval.backend import Backend, ExtendedRangeBackend, NumpyBackend, _parts
from pylea.eval.interp import (
    _NO_ERROR, _apply, _assignments, _callees_first, _certified, _slice_sum, product_of, run,
)


@dataclass(frozen=True)
class Environment:
    """The environment of one leaf: ``array * exp(log_scale)``, `array` having the leaf's
    shape, and which evaluation produced it, as `pylea.eval.interp.Evaluation.path` says.

    `log_array` holds the natural logarithm of each entry, minus infinity for zero.  It
    keeps the entries `array` cannot hold beside its largest one, more than about
    ``2**1074`` times smaller, which an evaluation with an exponent per entry computes.
    """

    array: np.ndarray
    log_scale: float
    path: str
    log_array: np.ndarray


def environments(plans: dict[int, Plan], root: int, leaves: Sequence[int],
                 seeds: Sequence[np.ndarray], backend: Backend | None = None,
                 budget: int | None = None) -> list[dict[int, Environment]]:
    """The environment of each of `leaves`, indices into the leaves of the root's plan, for
    each of `seeds`, one dict per seed.

    A seed has one weight per entry of the root's result, a ``(2**out_bits, 2**in_bits)``
    matrix, in any shape of that size.  `budget` bounds the entries of the forward values
    held at once, `pylea.compile.lower.MAX_TENSOR_ENTRIES` by default; the module docstring
    says what is held.  Raises `ValueError` for a leaf index outside the plan, a seed of
    the wrong size, or a negative seed, the backward pass being defined for non-negative
    weights only.
    """
    plan = plans[root]
    leaves = list(dict.fromkeys(leaves))
    for leaf in leaves:
        if not 0 <= leaf < len(plan.leaves):
            raise ValueError(f"leaf {leaf} is not a leaf of the root's plan, which has "
                             f"{len(plan.leaves)}")
    size = 1 << (plan.out_bits + plan.in_bits)
    host = [np.asarray(g, dtype=np.float64).reshape(-1) for g in seeds]
    for g in host:
        if g.size != size:
            raise ValueError(f"a seed has {g.size} entries; the root's result has {size}")
        if (g < 0).any() or not np.isfinite(g).all():
            raise ValueError("a seed must be finite and non-negative")
    B: Backend = NumpyBackend() if backend is None else backend
    budget = MAX_TENSOR_ENTRIES if budget is None else budget
    attempts = [(B, "backend")]
    if type(B) is not NumpyBackend:
        attempts.append((NumpyBackend(), "float64"))
    attempts.append((ExtendedRangeBackend(), "extended"))
    for k, (backend_k, path) in enumerate(attempts):
        found = _Backward(plans, root, leaves, backend_k, budget).environments(host)
        last = k == len(attempts) - 1
        if last or all(certified for per_seed in found for _, certified in per_seed.values()):
            return [{leaf: Environment(array.reshape(_leaf_shape(plan.leaves[leaf])), scale,
                                       path, logs.reshape(_leaf_shape(plan.leaves[leaf])))
                     for leaf, ((array, scale, logs), _) in per_seed.items()}
                    for per_seed in found]
    raise AssertionError("the last evaluation is always accepted")


def _leaf_shape(leaf) -> tuple[int, ...]:
    return leaf.shape if isinstance(leaf, Tensor) else leaf.dims


class _Backward:
    """One computation of environments on one backend: the callees evaluated, then a
    backward pass through the root's plan per seed."""

    def __init__(self, plans: dict[int, Plan], root: int, leaves: list[int], B: Backend,
                 budget: int) -> None:
        self.plan = plan = plans[root]
        self.B = B
        self.budget = budget
        memo: dict[int, tuple] = {}
        for i in _callees_first(plans, root):
            if i != root:
                memo[i] = run(plans[i], memo.__getitem__, B)
        self.matrix_of = memo.__getitem__
        requested = set(leaves)
        # Whether a value's subtree loads a leaf asked for; only those receive adjoints.
        self.matters = [False] * len(plan.steps)
        for i, step in enumerate(plan.steps):
            self.matters[i] = (step.leaf in requested if isinstance(step, Load)
                               else any(self.matters[s] for s in operands(step)))
        self.consumer = [-1] * len(plan.steps)
        for i, step in enumerate(plan.steps):
            for s in operands(step):
                self.consumer[s] = i
        # The values a backward product reads: an operand of a contraction whose other
        # operand leads to a leaf asked for.
        self.read = set()
        for step in plan.steps:
            if isinstance(step, Contract):
                if self.matters[step.b]:
                    self.read.add(step.a)
                if self.matters[step.a]:
                    self.read.add(step.b)
        self.sizes = [prod(shape) for shape in plan.shapes]
        self.leaves = leaves
        self.peak_held = 0

    def environments(self, seeds: list[np.ndarray]) -> list[dict[int, tuple]]:
        """Per seed, each leaf asked for mapped to ``((array, log_scale, log_array),
        certified)``."""
        return [self._one(seed) for seed in seeds]

    def _one(self, seed: np.ndarray) -> dict[int, tuple]:
        plan, B = self.plan, self.B
        found: dict[int, tuple] = {}
        self.held: dict[int, tuple] = {}            # forward values not varying per slice
        self.slice_held: dict[int, tuple] = {}      # forward values of the current slice
        self.entries = 0
        self.assignment: tuple = ()
        adjoints = {plan.result: self._seed(seed)}
        if not plan.sliced_dims:
            self._backward(range(len(plan.steps) - 1, -1, -1), adjoints, adjoints, found)
        else:
            # The steps past the slice sum reshape it; they read no forward value.
            self._backward(range(len(plan.steps) - 1, plan.contracted, -1), adjoints,
                           adjoints, found)
            total = adjoints.pop(plan.contracted)
            varying = [i for i in range(plan.contracted, -1, -1) if plan.varying[i]]
            for assignment in _assignments(plan.sliced_dims):
                self.assignment = assignment
                # Each slice's value enters the sum unchanged, so its adjoint is the sum's.
                local = {plan.contracted: total}
                self._backward(varying, local, adjoints, found)
                for i in list(self.slice_held):
                    self._release(i)
            self.assignment = ()
            # Fixed values read by varying steps, read once per slice, are read no more.
            for i in list(self.held):
                if plan.varying[self.consumer[i]]:
                    self._release(i)
            fixed = [i for i in range(len(plan.steps) - 1, -1, -1) if not plan.varying[i]]
            self._backward(fixed, adjoints, adjoints, found)
        finished = {}
        for leaf in self.leaves:
            if leaf not in found:
                # No adjoint reached it: the result does not depend on it under this seed.
                shape = _leaf_shape(plan.leaves[leaf])
                found[leaf] = (B.zeros(prod(shape)), -math.inf,
                               (-math.inf, math.inf, _NO_ERROR))
            array, scale, record = found[leaf]
            logs = _logs(B, array, scale)
            host, log_scale = B.finish(array, scale)
            if logs is None:
                with np.errstate(divide="ignore"):
                    logs = np.log(np.asarray(host, dtype=np.float64)) + log_scale
            finished[leaf] = ((host, log_scale, logs), _certified(host, record))
        return finished

    def _seed(self, seed: np.ndarray) -> tuple:
        """`seed` as a value, with its scale and certificate."""
        top = float(seed.max()) if seed.size else 0.0
        if top <= 0.0:
            array, scale = self.B.leaf(np.zeros_like(seed), 0.0)
            return array, -math.inf, (-math.inf, math.inf, _NO_ERROR)
        smallest = float(seed[seed > 0.0].min())
        array, scale = self.B.leaf(seed / top, math.log(top))
        return array, scale, (0.0, math.log(smallest / top), _NO_ERROR)

    def _backward(self, order, adjoints: dict, outer: dict, found: dict) -> None:
        """The steps `order`, run in reverse in that order: each passes the adjoint of its
        value in `adjoints` on to its operands, an operand outside the current slice
        receiving it in `outer`, and a leaf asked for into `found`."""
        plan = self.plan
        for i in order:
            adjoint = adjoints.pop(i, None)
            if adjoint is None:
                continue
            step = plan.steps[i]
            if isinstance(step, Load):
                if self.matters[i]:
                    _added(found, step.leaf, adjoint, self.B)
                continue
            for src, value in self._back(i, step, adjoint):
                # Within a slice, a fixed operand's adjoint collects the slices' shares.
                inside = adjoints is not outer and plan.varying[src]
                _added(adjoints if inside or adjoints is outer else outer, src, value, self.B)

    def _back(self, i: int, step, adjoint: tuple) -> list[tuple[int, tuple]]:
        """The adjoints step `i` passes to those of its operands that lead to a leaf asked
        for, given the adjoint of its value."""
        plan, B = self.plan, self.B
        array, scale, record = adjoint
        if isinstance(step, Contract):
            return self._back_contract(i, step, adjoint)
        if not self.matters[step.src]:
            return []
        shape = plan.shapes[step.src]
        if isinstance(step, Transpose):
            inverse = tuple(int(p) for p in np.argsort(step.perm))
            back = K.permute(B, array, plan.shapes[i], inverse)
        elif isinstance(step, Reduce):
            back = _spread_over(B, array, shape, step.axes)
        elif isinstance(step, Select):
            back = _placed(B, array, shape, step.axis, self.assignment[step.which])
        elif isinstance(step, Diagonal):
            back = K.spread(B, array, shape, step.groups)
        elif isinstance(step, Spread):
            back = K.diagonal(B, array, step.shape, step.positions)
        else:
            raise TypeError(f"unknown plan step {step!r}")
        return [(step.src, (back, scale, record))]

    def _back_contract(self, i: int, step: Contract, adjoint: tuple) -> list[tuple[int, tuple]]:
        """The adjoints of a contraction's operands: the adjoint of its value multiplied by
        the other operand, summed over the axes the other operand brought."""
        plan, B = self.plan, self.B
        found = []
        shape_a, shape_b = plan.shapes[step.a], plan.shapes[step.b]
        if self.matters[step.a]:
            value_b = self._value(step.b)

            def to_a():
                right = K.permute(B, value_b[0], shape_b, step.perm_b)
                swapped = K.permute(B, right, (step.batch, step.sum, step.right), (0, 2, 1))
                left = K.contract(B, adjoint[0], swapped, step.batch, step.left,
                                  step.right, step.sum)
                return K.permute(B, left, [shape_a[p] for p in step.perm_a],
                                 tuple(int(p) for p in np.argsort(step.perm_a)))

            found.append((step.a, product_of(adjoint, value_b, step.right, to_a, B)))
            self._release(step.b)
        if self.matters[step.b]:
            value_a = self._value(step.a)

            def to_b():
                left = K.permute(B, value_a[0], shape_a, step.perm_a)
                swapped = K.permute(B, left, (step.batch, step.left, step.sum), (0, 2, 1))
                right = K.contract(B, swapped, adjoint[0], step.batch, step.sum,
                                   step.left, step.right)
                return K.permute(B, right, [shape_b[p] for p in step.perm_b],
                                 tuple(int(p) for p in np.argsort(step.perm_b)))

            found.append((step.b, product_of(value_a, adjoint, step.left, to_b, B)))
            self._release(step.a)
        return found

    def _store(self, i: int) -> dict:
        """Where value `i` is held: per slice where it varies, else once."""
        plan = self.plan
        return (self.slice_held if plan.sliced_dims and plan.varying[i]
                and i <= plan.contracted else self.held)

    def _hold(self, i: int, value: tuple) -> None:
        self._store(i)[i] = value
        self.entries += self.sizes[i]
        self.peak_held = max(self.peak_held, self.entries)

    def _release(self, i: int) -> None:
        """Value `i` dropped, unless it is a fixed value a varying step reads, which every
        slice reads again."""
        plan = self.plan
        store = self._store(i)
        if i not in store:
            return
        if (plan.sliced_dims and not plan.varying[i] and plan.varying[self.consumer[i]]
                and self.assignment):
            return
        del store[i]
        self.entries -= self.sizes[i]

    def _value(self, x: int) -> tuple:
        """The forward value `x`, held, or computed again from the values held below it."""
        store = self._store(x)
        if x in store:
            return store[x]
        plan = self.plan
        held = ChainMap(self.slice_held, self.held)
        todo: set[int] = set()
        stack = [x]
        while stack:
            n = stack.pop()
            if n in todo or n in held:
                continue
            todo.add(n)
            stack.extend(operands(plan.steps[n]))
        # Which of the values computed now to hold: those the backward pass reads, nearest
        # `x` first, within what the budget leaves.
        free = self.budget - self.entries
        keep = set()
        # A fixed value a varying step reads is read again in every slice.
        again = bool(self.assignment) and not plan.varying[x]
        for n in sorted((n for n in todo if (n != x or again) and n in self.read),
                        reverse=True):
            if self.sizes[n] <= free:
                keep.add(n)
                free -= self.sizes[n]
        fresh: dict[int, tuple] = {}
        values = ChainMap(fresh, self.slice_held, self.held)
        for n in sorted(todo):
            step = plan.steps[n]
            fresh[n] = _apply(step, plan, values, self.matrix_of, self.assignment, self.B)
            for src in operands(step):
                fresh.pop(src, None)
            if n in keep:
                self._hold(n, fresh[n])
        return fresh[x]


def _logs(B, array, scale) -> np.ndarray | None:
    """The natural logarithm of each entry of `array` at `scale`, from the exponent of each
    entry, for an `pylea.eval.backend.ExtendedRangeBackend` array; `None` for any other
    backend, whose float64 result holds what it computed."""
    if not isinstance(B, ExtendedRangeBackend):
        return None
    mantissa, exponent = _parts(array)
    logs = np.full(mantissa.shape, -math.inf)
    positive = mantissa > 0.0
    logs[positive] = (np.log(mantissa[positive]) + exponent[positive] * math.log(2.0)
                      + float(scale))
    return logs


def _added(adjoints: dict, i: int, value: tuple, B) -> None:
    """`value` added to the adjoint of value `i` in `adjoints`, as slices are added."""
    adjoints[i] = value if i not in adjoints else _slice_sum(adjoints[i], value, B)


def _spread_over(B, t, shape, axes):
    """`t`, the sum of an array of `shape` over `axes`, spread back over those axes: each
    entry of the result is the entry of `t` it was summed into."""
    kept = [1 if ax in axes else d for ax, d in enumerate(shape)]
    index = np.broadcast_to(np.arange(prod(kept), dtype=np.intp).reshape(kept), shape)
    return B.gather(t, B.indices(np.ascontiguousarray(index).reshape(-1)))


def _placed(B, t, shape, axis: int, position: int):
    """`t`, one position of `axis` of an array of `shape`, placed there in an array of
    zeros of that shape."""
    before, here, after = prod(shape[:axis]), shape[axis], prod(shape[axis + 1:])
    index = (np.arange(before, dtype=np.intp)[:, None] * (here * after) + position * after
             + np.arange(after, dtype=np.intp)[None, :])
    return B.scatter(B.indices(index.reshape(-1)), t, prod(shape))
