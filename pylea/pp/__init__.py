"""PPs: probabilistic programs with continuous parameters.

`pylea.pp.ir` is the intermediate representation of PPs, the DPP IR of `pylea.ir` with
continuous wires and operations; `pylea.pp.priors` holds the prior distributions of
parameters; `pylea.pp.reference` computes the semantics of a small PP at given values of
its parameters, as a test oracle.

Three engines compute PPs.  Elimination (`pylea.pp.eliminate`) replaces each parameter by its
Gauss rule (`pylea.pp.gauss`), which gives a DPP of the same semantics, after the
observations each call is analysed with (`pylea.pp.partial`) have updated the priors;
`pylea.pp.terms` computes a term whose arguments are numbers.  The batched evaluation
(`pylea.pp.batched`) samples the parameters elimination cannot remove, for the PPs of the
parameter fragment (`pylea.pp.fragment`); `pylea.pp.certified` turns its samples into
certified answers, and `pylea.pp.mean` computes the mean of a continuous output exactly
where it can.  Before either engine, `pylea.pp.selections` rewrites each step reading a
continuous value that depends on a discrete one into the steps reading each of the values
it selects among.  Particles (`pylea.pp.particles`) sample every PP, its discrete variables
included, with the sampling engine of `pylea.sample`.
"""
