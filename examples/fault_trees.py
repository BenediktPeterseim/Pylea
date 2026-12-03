# %% [markdown]
# # Fault trees
#
# [Fault tree analysis](https://en.wikipedia.org/wiki/Fault_tree_analysis) computes the
# probability that a system fails, the top-level event, from the probabilities that its
# components fail, the basic events.  Events are related by gates: AND (fails if all its
# child events fail), OR (fails if at least one child event fails) and voting gates (fail
# if at least `k` of their child events fail).
#
# In Pylea, a fault tree is a DPP that returns the top-level event as a `Bool`.  Each basic
# event is a coin flip, `flip(p)`, and each gate is `&`, `|` or `at_least`.
#
# ## A cooling system
#
# The cooling system fails if both pumps fail or the controller fails.  A pump fails if its
# motor or the power supply fails, and both pumps share one power supply.  The controller
# fails if at least two of its three sensors fail.  The probabilities are for illustration.

# %%
from pylea import DPP, Bool, at_least, flip, prob


@DPP
def cooling_fails() -> Bool:
    # basic events
    power = flip(0.001)
    motor_a, motor_b = flip(0.01), flip(0.01)
    sensors = [flip(0.02) for _ in range(3)]
    # gates
    pump_a = motor_a | power
    pump_b = motor_b | power
    controller = at_least(2, *sensors)
    return (pump_a & pump_b) | controller


prob(cooling_fails)

# %% [markdown]
# The diagram of the DPP is the fault tree.  The power supply is one basic event read by
# both pumps, so the two pumps do not fail independently.

# %%
cooling_fails.diagram()

# %% [markdown]
# `importance` gives the importance measures of every named event: Birnbaum, risk
# achievement worth (RAW), risk reduction worth (RRW) and Fussell-Vesely, each computed by
# setting the event to failed or working.

# %%
from pylea import importance

print(importance(cooling_fails))

# %% [markdown]
# Pump A out for maintenance is pump A set to failed, which `do` does by name:

# %%
prob(cooling_fails.do(pump_a=True))

# %% [markdown]
# ## Failure probabilities with uncertainty
#
# The probability of a basic event is estimated from data, so it is uncertain.  In a PP,
# written with `@PP`, it is a parameter drawn from a prior distribution, and identical
# components share one parameter.  Here the three sensors share one failure probability,
# with a prior of mean 0.02.  The result is the posterior predictive probability, larger
# than with the probability fixed at 0.02, since a high failure probability fails the
# sensors together.

# %%
from pylea import PP, Probability


@PP
def cooling_fails_uncertain() -> Bool:
    power = flip(0.001)
    motor_a, motor_b = flip(0.01), flip(0.01)
    sensor = Probability.beta(2, 98)
    sensors = [flip(sensor) for _ in range(3)]
    pump_a = motor_a | power
    pump_b = motor_b | power
    controller = at_least(2, *sensors)
    return (pump_a & pump_b) | controller


prob(cooling_fails_uncertain), prob(cooling_fails)

# %% [markdown]
# In the diagram the parameter is an open dot, read by the three sensors' coin flips.

# %%
cooling_fails_uncertain.diagram()

# %% [markdown]
# The failure probability itself is uncertain.  Inside a PP, `prob` of a PP with inputs is
# a term, the probability as a function of the inputs, and `distribution` gives the
# distribution of what a PP returns: here the failure probability, given the sensors'
# parameter.  The band holds the distribution function everywhere at once, with
# probability 0.95, and the dashed line is the failure probability with the parameter
# fixed at its mean.

# %%
import matplotlib.pyplot as plt
import numpy as np

from pylea import distribution


@PP
def cooling_fails_given(sensor: Probability) -> Bool:
    power = flip(0.001)
    motor_a, motor_b = flip(0.01), flip(0.01)
    controller = at_least(2, *[flip(sensor) for _ in range(3)])
    return ((motor_a | power) & (motor_b | power)) | controller


@PP
def failure_probability() -> Probability:
    return prob(cooling_fails_given, Probability.beta(2, 98))


d = distribution(failure_probability, seed=0)
ts = np.linspace(0, 0.012, 200)
cdfs = [d.cdf(t) for t in ts]
plt.fill_between(ts, [c.low for c in cdfs], [c.high for c in cdfs], alpha=0.3)
plt.plot(ts, [float(c) for c in cdfs])
plt.axvline(prob(cooling_fails), linestyle="--")
plt.xlabel("failure probability")
plt.ylabel("distribution function")
plt.show()
d.quantile(0.5), d.quantile(0.95), d.mean()

# %% [markdown]
# ## Earthquakes
#
# Seismic risk analysis divides earthquakes into bins of peak ground acceleration (PGA) and
# evaluates each fragility curve, the probability that a component fails at a PGA, at one
# PGA per bin.  The data are those of the generic PWR model [3, 4]: the bins' lower edges
# in g, their frequencies per year (`IE-EQ-BIN1` to `7`), and the model's probabilities per
# bin of a loss of offsite power (`LOOP-EQ1-BE` to `6`) and of a loss of the 480 V AC
# buses (`ACP-BAC-EQ1-480V` to `6`); bin 7, above 3 g, has none, and 1 stands for them.
# Binned, both are lost given an earthquake of at least 0.1 g with the probability:

# %%
from pylea import Enum

EDGES = [0.1, 0.3, 0.5, 0.75, 1.0, 1.5, 3.0]
FREQUENCY = [9.95e-5, 8.26e-6, 2.17e-6, 6.12e-7, 3.31e-7, 1.17e-7, 1.02e-8]
LOOP = [0.09723, 0.7258, 0.9536, 0.9938, 0.9995, 1.0, 1.0]
BUSES = [5.075e-5, 0.02334, 0.1817, 0.4638, 0.7663, 0.9783, 1.0]


class Bin(Enum):
    elements = tuple(range(7))


@DPP
def power_lost_binned() -> Bool:
    b = Bin.random(dict(zip(Bin, FREQUENCY)))
    return b.match({k: flip(LOOP[k]) & flip(BUSES[k]) for k in Bin})


prob(power_lost_binned)

# %% [markdown]
# Within its bin, the PGA follows the hazard curve: its frequency of being exceeded,
# interpolated linearly in log-log scale between the bins' edges, and above 3 g continued
# with the slope of the last segment.  The fragility curves are lognormal,
# ``Phi(log(a / median) / beta)``, fitted on the probit scale to the model's values at the
# PGAs the model takes for bins 1 to 6 [3].  `map` with the bin as an argument gives the
# PGA, a continuous value that depends on a discrete one.

# %%
import math

from scipy.stats import norm

from pylea import Phi, Rate, Real, log

REPRESENTATIVE = [0.17, 0.39, 0.61, 0.87, 1.22, 2.12]
EXCEEDED = [sum(FREQUENCY[k:]) for k in range(7)]
SLOPE = math.log(EXCEEDED[6] / EXCEEDED[5]) / math.log(3.0 / 1.5)


def pga(u: float, b: int) -> float:
    """The PGA at quantile `u` within bin `b`, its frequency of being exceeded uniform
    between those of the bin's edges."""
    if b == 6:
        return 3.0 * (1.0 - u) ** (1.0 / SLOPE)
    target = EXCEEDED[b] - u * (EXCEEDED[b] - EXCEEDED[b + 1])
    t = math.log(target / EXCEEDED[b]) / math.log(EXCEEDED[b + 1] / EXCEEDED[b])
    return EDGES[b] * (EDGES[b + 1] / EDGES[b]) ** t


def fitted(values: list[float]) -> tuple[float, float]:
    """The median and log standard deviation of the lognormal fragility curve."""
    kept = [k for k in range(6) if 0 < values[k] < 1]
    slope, intercept = np.polyfit(np.log([REPRESENTATIVE[k] for k in kept]),
                                  norm.ppf([values[k] for k in kept]), 1)
    return math.exp(-intercept / slope), 1 / slope


LOOP_CURVE, BUSES_CURVE = fitted(LOOP), fitted(BUSES)


@PP
def power_lost() -> Bool:
    b = Bin.random(dict(zip(Bin, FREQUENCY)))
    acceleration = Real.uniform(0, 1).map(pga, b, data_type=Rate)
    loop = flip(Phi(log(acceleration / LOOP_CURVE[0]) / LOOP_CURVE[1]))
    buses = flip(Phi(log(acceleration / BUSES_CURVE[0]) / BUSES_CURVE[1]))
    return loop & buses


p = prob(power_lost, rel_err=0.02, seed=0)
p, p.low, p.high

# %% [markdown]
# Numerical integration over the PGA gives a value within the interval:

# %%
from scipy import integrate


def both_lost(a: float) -> float:
    return float(norm.cdf(math.log(a / LOOP_CURVE[0]) / LOOP_CURVE[1])
                 * norm.cdf(math.log(a / BUSES_CURVE[0]) / BUSES_CURVE[1]))


sum(f / sum(FREQUENCY) * integrate.quad(lambda u: both_lost(pga(u, b)), 0, 1)[0]
    for b, f in enumerate(FREQUENCY))

# %% [markdown]
# With the PGA continuous within its bin, the probability is about 3 % below the binned
# value.

# %% [markdown]
# ## The Radio Block Centre
#
# The Radio Block Centre (RBC) of the European Train Control System computes the movement
# authorities of trains.  The fault tree and the failure rates are from [1], as published
# in the FFORT benchmark suite [2]; repair is left out.  A component with failure rate `λ`
# has failed after `t` hours with probability `1 - exp(-λ t)`.

# %%
import math

from pylea import observe

RATES = {  # failures per hour
    "power supply": 1.8182e-5, "WAN card": 2.5e-6, "bus": 4.4444e-6,
    "GSM-R card": 5.7078e-6, "CPU board": 7.4074e-6, "FPGA": 3.003e-9,
}
SUBSYSTEMS = ["power", "wan", "bus", "gsmr", "processing"]


def rbc_fails(hours: float) -> DPP:
    """The event that the RBC has failed after `hours` of operation."""

    def failed(component: str) -> Bool:
        return flip(1 - math.exp(-RATES[component] * hours))

    @DPP
    def fails() -> Bool:
        power = failed("power supply") & failed("power supply") & failed("power supply")
        wan = failed("WAN card") & failed("WAN card")
        bus = failed("bus") & failed("bus")
        gsmr = failed("GSM-R card") & failed("GSM-R card")
        cpus = at_least(2, failed("CPU board"), failed("CPU board"), failed("CPU board"))
        voter = failed("FPGA") & failed("FPGA")
        processing = cpus | voter
        return power | wan | bus | gsmr | processing

    return fails


YEAR = 24 * 365
prob(rbc_fails(YEAR))

# %%
years = [k / 4 for k in range(41)]
plt.plot(years, [prob(rbc_fails(y * YEAR)) for y in years])
plt.xlabel("years without repair")
plt.ylabel("P(RBC failed)")
plt.show()

# %% [markdown]
# Which subsystem has failed, given that the RBC failed within a year.  `make_output`
# returns a subsystem's event beside the top-level event, by the name it has in `fails`,
# and `observe` conditions on the top-level event:


# %%
def cause(name: str, hours: float) -> DPP:
    with_subsystem = rbc_fails(hours).make_output(name)

    @DPP
    def failed() -> Bool:
        fails, subsystem = with_subsystem()
        observe(fails)
        return subsystem

    return failed


for name in SUBSYSTEMS:
    print(f"{name:<12} {prob(cause(name, YEAR)):.4f}")

# %%
rbc_fails(YEAR).diagram()

# %% [markdown]
# ## Fault trees in the `.dft` format
#
# `dft_to_python` turns a fault tree in the Galileo `.dft` format, here the RBC as the
# file [rbc.dft](rbc.dft), into the source of a DPP of the form above.  Failure rates
# become probabilities at the mission time `lambda_t`, here one year in hours.

# %%
from pathlib import Path

from pylea.utility.dft_to_dpp import dft_to_python

print(dft_to_python(Path("rbc.dft").read_text(), lambda_t=YEAR))

# %% [markdown]
# The result is ordinary Pylea code, so it can be copied and edited like any other DPP, and
# its events have names, so `make_output`, `do` and `importance` reach them as above.
#
# ## References
#
# [1] F. Flammini, N. Mazzocca, M. Iacono, S. Marrone.  Using repairable fault trees for
# the evaluation of design choices for critical repairable systems.  *HASE*, 2005.
#
# [2] FFORT, <https://dftbenchmarks.utwente.nl/ffort>, model `rbc`.
#
# [3] OpenPRA.  Generic PWR model, version 1.2, Open-PSA format.
# <https://github.com/openpra-org/generic-pwr-model>, doi:10.5281/zenodo.14070454.
#
# [4] C. L. Smith.  Generic pressurized water reactor model for SAPHIRE.  Idaho National
# Laboratory, INL/EXT-21-62553, 2021.  doi:10.2172/1804754.
