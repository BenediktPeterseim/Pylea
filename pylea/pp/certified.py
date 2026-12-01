"""Certified answers of the batched evaluation (`pylea.pp.batched`) for discrete outputs.

Each sample `i` of the batched evaluation gives the table ``T_i`` over the outputs, exact
given the sample, whose total ``w_i`` is the weight of the observations at the sample.
The samples are independent, so a query whose answer is ``sum_o v_o E[T(o)] / E[w]``, for
values ``v_o`` in ``[0, 1]``, is a quotient of two means of values in ``[0, 1]``: those of
``x_i = sum_o v_o T_i(o)`` and of ``w_i``.  Each mean is certified by the empirical
Bernstein bound of `pylea.sample.certify`, each part of samples one step of its
anytime-valid sequence, and the quotient by `pylea.sample.certify.ratio_interval`, the
failure budget split between the two.  Where observations weigh a sample by more than 1,
as a soft observation may, every mass is divided first by a bound of a sample's total mass
known before sampling, which leaves the quotient as it is.  A PP whose total probability
is known to be 0 raises `ZeroDivisionError`; one whose total is 0 without that being known
is out of reach of sampling, which then runs until `max_time`, as the sampling engine of
DPPs does.  Where the PP observes nothing, every ``w_i`` is 1,
and the numerator alone is certified with the whole budget.  `batched_scalar` answers
`prob` and `expectation`, `batched_table` answers `probability_mass_function`.

**Which parameters get Gauss rules.**  The parameters eligible for a Gauss rule
(`pylea.pp.fragment`) of degree 1 get theirs, which costs nothing: it is their mean.  The
others get theirs in order of increasing degree, all of one degree at once, while the
predicted cost of contracting a part stays within `GAUSS_COST_FACTOR` times its cost with
all of them sampled; the rest are sampled.  A Gauss rule removes its parameter's share of
the sampling error and adds an index to the contraction (`DESIGN.md`'s experiment E3:
cost ``2**1`` higher for groups of at most 4 basic events, ``2**4.6`` for 8).

The cost of a small probability is that of every sampled mean: an empirical Bernstein bound
needs about ``7 L / (3 rel_err p)`` samples to certify a relative error `rel_err` of a mean
`p` of values in ``[0, 1]``, `L` its log factor, since nothing bounds the values of the
samples not drawn below 1.  `floor` answers a threshold question at bounded cost, as for a
DPP.
"""
from __future__ import annotations

import math
import time
import weakref
from typing import TYPE_CHECKING

import numpy as np

from pylea.compile.cost import contraction_cost
from pylea.compile.lower import compile_program
from pylea.ir.program import discardable
from pylea.pp.batched import Batched
from pylea.sample.certify import (Certificate, WeightedParticleStream, met_floor,
                                  met_relative, ratio_interval)
from pylea.simplify import simplify
from pylea.syntax.estimate import Estimate

if TYPE_CHECKING:
    from pylea.syntax.pp import PP

# A Gauss rule of degree above 1 is given while the predicted cost of contracting a part
# stays within this factor of its cost with every such parameter sampled.  Chosen, not
# fitted: the factor the user decided on, 2026-11-30.
GAUSS_COST_FACTOR = 2.0

# The PPs prepared so far, each with its parts' preparation, so that a repeated query
# compiles once.
_PREPARED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _refuse_zero_total(batched: Batched, pp: PP, what: str) -> None:
    """Nothing, unless the total probability of `pp` is known to be 0: then
    `ZeroDivisionError`, as for a DPP, since its normalised semantics is undefined."""
    if batched.zero_total:
        raise ZeroDivisionError(f"{what}: {pp.name()!r} has total probability 0, so its "
                                "normalised semantics is undefined")


def prepared(pp: PP) -> Batched:
    """`pp`, a PP without inputs, prepared for the batched evaluation: the eligible
    parameters chosen for Gauss rules as the module docstring says, the part size by
    `pylea.pp.batched.Batched.sized`.  Made once per PP and kept.

    Raises `pylea.pp.fragment.BatchedEvaluationInfeasible` for a PP outside the fragment.
    """
    found = _PREPARED.get(pp)
    if found is None:
        program, describe = pp.program(), pp._describe
        found = _PREPARED[pp] = Batched.sized(program, describe,
                                              sampled=_sampled_for_cost(program, describe))
    return found


def _sampled_for_cost(program, describe) -> list[int]:
    """The eligible parameters of degree above 1 that are sampled, by index."""
    probe = Batched(program, describe, 4, sampled=())
    eligible = [p for p in probe.eliminator.params if not p.sampled and p.degree > 1]
    if not eligible:
        return []
    degrees = sorted({p.degree for p in eligible})

    def cost(ruled_up_to: int) -> float:
        sampled = [p.index for p in eligible if p.degree > ruled_up_to]
        batched = Batched(program, describe, 4, sampled=sampled)
        plans, _ = compile_program(simplify(batched._program.filled(
            batched._program.placeholder_matrices())))
        return contraction_cost(plans)

    baseline = cost(0)
    chosen = 0
    for d in degrees:
        if cost(d) > GAUSS_COST_FACTOR * baseline:
            break
        chosen = d
    return [p.index for p in eligible if p.degree > chosen]


def _streams(batched: Batched, confidence: float, entries: int
             ) -> tuple[Certificate, list[WeightedParticleStream],
                        WeightedParticleStream | None]:
    """The ledger, one stream per certified numerator, and the stream of the total mass,
    `None` where every sample's total is 1."""
    ledger = Certificate(confidence)
    equal = batched.equal_weights
    share = (1.0 if equal else 0.5) / entries
    numerators = [WeightedParticleStream(ledger.share(f"numerator {k}", share))
                  for k in range(entries)]
    total = None if equal else WeightedParticleStream(ledger.share("the total mass", 0.5))
    return ledger, numerators, total


def _masses(batched: Batched, rng: np.random.Generator, forbidden, what: str):
    """One part, and its tables: the masses per output pattern and sample divided by the
    bound of a sample's total mass known before sampling
    (`pylea.pp.batched.Batched.log_mass_bound`), so values in ``[0, 1]`` on one scale for
    every part; a quotient of their means is that of the masses."""
    part = batched.part(rng)
    table = np.minimum(part.table * math.exp(part.log_scale - batched.log_mass_bound), 1.0)
    if forbidden is not None and (table[np.asarray(forbidden) > 0] > 0).any():
        raise ValueError(f"{what} is undefined: probability lies on bit patterns that "
                         "encode no value of the output.")
    return part, table


def _certified_mean(pp: PP, numerator, *, rel_err: float, confidence: float,
                    floor: float | None, max_time: float | None, seed: int | None, what: str,
                    affine: tuple[float, float], forbidden) -> Estimate:
    """The certified quotient of the means of ``numerator(part, masses)`` and of the total
    mass over the samples, mapped by `affine` as ``a x + b``: parts are drawn until the
    interval meets `rel_err` on the returned scale or lies below `floor` on the sampled
    one, or `max_time` seconds have passed."""
    started = time.perf_counter()
    batched = prepared(pp)
    _refuse_zero_total(batched, pp, what)
    rng = np.random.default_rng(seed)
    _, (stream,), total = _streams(batched, confidence, 1)
    a, b = affine
    low, high = 0.0, 1.0
    met = False
    while True:
        part, masses = _masses(batched, rng, forbidden, what)
        x = numerator(part, masses)
        stream.add(x.size, float(x.sum()), float((x * x).sum()))
        if total is None:
            low, high = stream.interval()
        else:
            w = masses.sum(axis=0)
            total.add(w.size, float(w.sum()), float((w * w).sum()))
            low, high = ratio_interval(stream.interval(), total.interval())
        met = met_relative(a * low + b, a * high + b, rel_err) or met_floor(high, floor)
        if met or (max_time is not None and time.perf_counter() - started >= max_time):
            break
    point = stream.mean if total is None else (
        stream.mean / total.mean if total.mean > 0 else (low + high) / 2)
    point = min(max(point, low), high)
    return Estimate(a * point + b, low=a * low + b, high=a * high + b,
                    confidence=confidence, engine="batched", n_samples=stream.n,
                    elapsed=time.perf_counter() - started, target_met=met,
                    trace=(f"batched evaluation: parts of {1 << batched.index_bits} "
                           f"samples, {stream.n} samples",))


def batched_scalar(pp: PP, values: np.ndarray, *, rel_err: float, confidence: float,
                   floor: float | None, max_time: float | None, seed: int | None, what: str,
                   forbidden: np.ndarray | None = None,
                   affine: tuple[float, float] = (1.0, 0.0)) -> Estimate:
    """The certified answer of the batched evaluation to a scalar query of `pp`, a PP
    without inputs: ``sum_o values[o] P(o)`` over the output patterns, mapped by `affine`
    as ``a x + b``, as `pylea.sample.query.certified_scalar` takes these.  Parts of samples
    are drawn until the interval meets `rel_err` on the returned scale or lies below
    `floor`, or `max_time` seconds have passed; `seed` makes the answer reproducible where
    no deadline stops it."""
    return _certified_mean(pp, lambda part, masses: values @ masses, rel_err=rel_err,
                           confidence=confidence, floor=floor, max_time=max_time,
                           seed=seed, what=what, affine=affine, forbidden=forbidden)


def batched_mean(pp: PP, *, rel_err: float, confidence: float, floor: float | None,
                 max_time: float | None, seed: int | None, what: str) -> Estimate:
    """The certified mean of the real output of `pp`, a PP without inputs, whose range
    ``[low, high]`` is bounded: the mean of the output rescaled to ``[0, 1]``, certified
    as `batched_scalar` certifies a mean, and mapped back; `floor` is read on the output's
    scale.  Raises `ValueError` for an unbounded range, whose mean no number of samples
    bounds."""
    from pylea.syntax.continuous import Real

    (output,) = pp.output_variables()
    assert isinstance(output, Real)
    low, high = output.range
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(
            f"{what}: the output of {pp.name()!r} has the range [{low}, {high}], and the "
            "mean of a quantity of unbounded range has no bound from finitely many "
            "samples; distribution(...).cdf and .quantile describe it instead")
    span = high - low
    if span == 0:
        return Estimate.from_exact(low)

    def numerator(part, masses) -> np.ndarray:
        (y,) = part.outputs
        return masses.sum(axis=0) * np.clip((y.value - low) / span, 0.0, 1.0)

    return _certified_mean(pp, numerator, rel_err=rel_err, confidence=confidence,
                           floor=None if floor is None else (floor - low) / span,
                           max_time=max_time, seed=seed, what=what, affine=(span, low),
                           forbidden=None)


def batched_table(pp: PP, *, rel_err: float, confidence: float, floor: float | None,
                  max_time: float | None, seed: int | None, what: str):
    """The certified answer of the batched evaluation to a table query of `pp`, a PP
    without inputs, as a `pylea.sample.run.TableOutcome` of the normalised contract: the
    mass of every output pattern and the total mass, each a mean of values in ``[0, 1]``
    with its interval, the failure budget split over them, drawn until every pattern's
    share of the total meets `rel_err` or lies below `floor`, which defaults as for a DPP
    (`pylea.sample.query.resolved_floor`), or `max_time` seconds have passed."""
    from pylea.sample.query import resolved_floor
    from pylea.sample.run import TableOutcome

    started = time.perf_counter()
    batched = prepared(pp)
    _refuse_zero_total(batched, pp, what)
    rng = np.random.default_rng(seed)
    floor = resolved_floor(rel_err, floor, pp.output_types())
    entries = 1 << sum(t.nbits() for t in pp.output_types())
    _, numerators, total = _streams(batched, confidence, entries)
    met = False
    total_low = total_high = 1.0
    while True:
        _, masses = _masses(batched, rng, None, what)
        for k, stream in enumerate(numerators):
            x = masses[k]
            stream.add(x.size, float(x.sum()), float((x * x).sum()))
        if total is not None:
            w = masses.sum(axis=0)
            total.add(w.size, float(w.sum()), float((w * w).sum()))
            total_low, total_high = total.interval()
        shares = [ratio_interval(s.interval(), (total_low, total_high)) for s in numerators]
        met = all(met_relative(low, high, rel_err) or met_floor(high, floor)
                  for low, high in shares)
        if met or (max_time is not None and time.perf_counter() - started >= max_time):
            break
    lower = np.array([s.interval()[0] for s in numerators])
    upper = np.array([s.interval()[1] for s in numerators])
    point = np.clip(np.array([s.mean for s in numerators]), lower, upper)
    total_point = 1.0 if total is None else min(max(total.mean, total_low), total_high)
    return TableOutcome(point, lower, upper, total_point, total_low, total_high, floor,
                        numerators[0].n, time.perf_counter() - started, met,
                        (f"batched evaluation: parts of {1 << batched.index_bits} samples, "
                         f"{numerators[0].n} samples",), engine="batched")
