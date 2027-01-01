# Rao-Blackwellized Particle Filter

Use a [`RaoBlackwellizedParticleFilter`](@ref) when you can track part of the
state analytically given the path of the sampled part. Each particle carries
the sampled state `s` and a conditional belief `θ`. For example, `s` could be a
robot pose and `θ` a map, or `s` a motion mode and `θ` a Gaussian position estimate.

## A binary sensor

A sensor is equally likely to be reliable or faulty. A reliable sensor reports
the correct answer 90% of the time. A faulty sensor flips a fair coin. Initially
the probability of a target being present is 0.25. Enumerate the two sensor
modes as particles and keep the probability of a target as a number in each
particle. Both hidden variables stay fixed.

```jldoctest
using ParticleFilters, POMDPTools
using ParticleFilters: RBParticle

dynamics(s, a, rng) = s
function condition(q, s, a, sp, positive)
    accuracy = sp == :reliable ? 0.9 : 0.5
    likelihood = positive ? accuracy : 1 - accuracy
    evidence = q*likelihood + (1-q)*(1-likelihood)
    return q*likelihood/evidence, log(evidence)
end

up = RaoBlackwellizedParticleFilter(dynamics, condition, 2; resample_threshold=0)
prior = WeightedParticleBelief([RBParticle(:reliable, 0.25), RBParticle(:faulty, 0.25)])
b, info = update_info(up, prior, nothing, true)
p_target = sum(w*p.θ for (p,w) in weighted_particles(b))
round.((weight(b, 1), p_target, exp(info.loglik)), digits=4)

# output

(0.375, 0.4375, 0.4)
```

A positive reading has probability 0.3 under the reliable sensor and 0.5
under the faulty one. It lowers the probability of a reliable sensor to 0.375
and raises the probability of a target to 0.4375.

For a larger model, use `initialize_belief(up, d)` with a distribution over
complete particles, for example
`d = ImplicitDistribution(rng -> RBParticle(rand(rng, Bool), 0.25))`.
An existing weighted belief with the requested particle count keeps its weights.
The standard `runfilter` interface also works.

## Conditional update and proposals

The three-argument constructor assumes `dynamics(s, a, rng)` can draw the
next sampled state from the transition given `s` and the action alone.
`condition(θ, s, a, sp, o)` has two jobs.

1. Predict the conditional belief given the sampled transition. Compute the
   marginal likelihood of `o` under this prediction.
2. Condition on `o` and return the posterior and the **log** marginal likelihood.
   Using the posterior to score the same observation would count it twice.

For a proposal that uses the observation or conditional statistics, call
`RaoBlackwellizedParticleFilter(propose, n)`. The function
`propose(p, a, o, rng)` returns a complete particle and the log increment

``\log p(s',o \mid p,a) - \log q(s' \mid p,a,o).``

Here `p` denotes the old particle and `q` the proposal distribution. Include any
proposal correction exactly once. The updater adds the log prior weight.
A custom particle can be any object that keeps the sampled state and its
conditional belief together. Use fresh values or copy-on-write updates for
mutable state because resampling can select an ancestor more than once.

The result is a [`WeightedParticleBelief`](@ref) with normalized weights.
The updater resamples **after** weighting, using [`low_variance_sample`](@ref)
when the effective sample size falls below the threshold. The new weights are
then uniform. A log increment of `-Inf` eliminates a particle. If the observation
eliminates every particle, the update raises an error.

## Gaussian conditional beliefs

With Julia 1.9 or later, importing GaussianFilters.jl enables
[`ParticleFilters.gaussian_update`](@ref). The following example samples a
direction and tracks position with a Kalman filter. The direction sets the
sign of the control. The observation is a noisy measurement of position.

```julia
using ParticleFilters, POMDPTools, Random
using ParticleFilters: RBParticle, gaussian_update
import GaussianFilters as GF

mat(x) = fill(x, 1, 1)
kf = GF.KalmanFilter(GF.LinearDynamicsModel(mat(1.0), mat(1.0), mat(0.1)),
                     GF.LinearObservationModel(mat(1.0), mat(0.2)))
direction(s, a, rng) = rand(rng) < 0.1 ? -s : s
position(θ, s, a, sp, o) = gaussian_update(kf, θ, [sp*a], [o])
up = RaoBlackwellizedParticleFilter(direction, position, 100; rng=MersenneTwister(1))
d = ImplicitDistribution(rng -> RBParticle(rand(rng, (-1, 1)),
                                         GF.GaussianBelief([0.0], mat(0.5))))
b = initialize_belief(up, d)
bp, info = update_info(up, b, 0.4, 0.1)
```

The helper uses the predicted measurement and innovation covariance returned
by `GaussianFilters.update_with_info`. It supports the linear Kalman filter and
the unscented Kalman filter. The latter gives an approximate likelihood.

## Reference

```@docs
RaoBlackwellizedParticleFilter
ParticleFilters.RBParticle
ParticleFilters.gaussian_update
```
