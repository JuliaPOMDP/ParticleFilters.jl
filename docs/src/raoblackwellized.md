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
`d = ImplicitDistribution(rng -> RBParticle(rand(rng, (:reliable, :faulty)), 0.25))`.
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

### When the sampled transition depends on the conditional state

Suppose an unknown, constant velocity ``x`` determines the next sampled position
``s' = s + x + ε``, and the sensor measures ``o = x + η``. Both noises are
independent standard Gaussians. If velocity has conditional distribution
``N(μ,P)``, draw ``s'`` from ``N(s + μ, P+1)`` in a custom `propose` function.
First update the velocity belief using the displacement `sp-s` as a measurement,
then update it using `o`. Return only the second log likelihood. The first
likelihood cancels against the proposal density. The simple `dynamics` callback
cannot perform this conditioning because it receives only the sampled state.

## Gaussian conditional beliefs

On Julia 1.9 or later you can pass a GaussianFilters.jl Kalman, extended Kalman,
or unscented Kalman filter directly. In this example the sampled direction sets
the sign of a displacement. A Kalman filter estimates position using noisy
position measurements.

```julia
using ParticleFilters, POMDPTools, Random, Statistics
using ParticleFilters: RBParticle
import GaussianFilters as GF

mat(x) = fill(x, 1, 1)
kf = GF.KalmanFilter(GF.LinearDynamicsModel(mat(1.0), mat(1.0), mat(0.1)),
                     GF.LinearObservationModel(mat(1.0), mat(0.5)))
direction(s, a, rng) = rand(rng) < 0.1 ? -s : s
up = RaoBlackwellizedParticleFilter(direction, kf, 1000;
    control=(s, a, sp)->sp*a, rng=MersenneTwister(42))
prior = ImplicitDistribution(rng -> RBParticle(rand(rng, (-1, 1)),
                                              GF.GaussianBelief([0.0], mat(0.4))))
b = initialize_belief(up, prior)
bp, info = update_info(up, b, 1.0, 0.7)
m = mean(bp)
C = cov(bp)
p_right = (1 + m[1])/2  # direction is encoded as -1 or +1
```

By default the filter receives the action and observation directly. The optional
`control(s, a, sp)` and `measurement(s, a, sp, o)` functions can return scalars
or vectors. For example, `measurement=(s,a,sp,o)->o-bias(sp)` removes a known
sensor bias. The likelihood is evaluated on the supplied measurement. Use a
custom `condition` for transformations that require an additional density
correction or for selecting a different filter at each transition.
[`ParticleFilters.gaussian_update`](@ref) is available inside these callbacks.

## Joint moments

For numeric states, `mean(bp)` returns a vector with the sampled coordinates
first, followed by the conditional coordinates. In the example, `m[1]` is the
expected direction and `m[2]` is the estimated position. The population
covariance `cov(bp)` includes direction variance, position variance and the
cross-covariance between them. `var(bp)` returns its diagonal.

For normalized weights ``w_i``, let ``m_i = [s_i; μ_i]`` and ``m = \sum_i w_i m_i``.
Each particle has a fixed sampled state and a conditional covariance ``Σ_i``.
The law of total covariance gives

```math
C = \sum_i w_i \left[
(m_i-m)(m_i-m)^\top +
\begin{pmatrix}0 & 0 \\ 0 & \Sigma_i\end{pmatrix}
\right].
```

For a custom conditional type, implement
[`ParticleFilters.conditional_moments`](@ref) to return its mean vector and
covariance matrix. For a symbolic sampled state such as `:reliable`, sum the
weights of the relevant particles to obtain a probability. Joint numeric
moments require an explicit numeric encoding.

## Reference

```@docs
RaoBlackwellizedParticleFilter
ParticleFilters.RBParticle
ParticleFilters.gaussian_update
ParticleFilters.conditional_moments
```
