# Rao-Blackwellized Particle Filter

Use a [`RaoBlackwellizedParticleFilter`](@ref) when you can track part of the
state analytically given the path of the sampled part. Each `RBParticle(s, θ)` pairs
a sampled state `s` with a conditional belief `θ`. For example, `s` could be a
robot pose and `θ` a belief over the map, as in FastSLAM.

## Conditional update

Construct a Rao-Blackwellized particle filter with `n` particles using

```julia
up = RaoBlackwellizedParticleFilter(dynamics, condition, n)
```

For each particle `RBParticle(s, θ)`, the updater calls two functions.

- `dynamics(s, a, rng)` samples the next state `sp` given only the current
  sampled state `s` and action `a`.
- `condition(θ, s, a, sp, o)` returns the updated conditional belief `θp` and
  the log marginal likelihood `loglik` of the observation `o`.

Use the following template for `condition`.

```julia
function condition(θ, s, a, sp, o)
    # Predict the conditional belief given the sampled transition.
    # Compute loglik from the predicted belief.
    # Update the predicted belief with o to obtain θp.
    return θp, loglik
end
```

Compute the marginal likelihood using the **predicted conditional belief**,
before incorporating `o`. Using the posterior would count the observation
twice. The updater uses `loglik` to update the particle weight automatically.

## Gaussian conditional beliefs

On Julia 1.9 or later, load GaussianFilters.jl and pass a Kalman, extended
Kalman, or unscented Kalman filter directly to
`RaoBlackwellizedParticleFilter(dynamics, filter, n)`. Each particle carries
its own `GaussianBelief`.

By default, the Gaussian filter receives the action `a` and observation `o`
directly. Two optional functions let you customize these inputs.

- `control(s, a, sp)` converts the action into the control input for the Gaussian filter.
- `measurement(s, a, sp, o)` converts the observation into the measurement for the Gaussian filter.

Both functions can return scalars or vectors. For each particle, the RBPF
automatically updates the conditional belief and computes the log marginal
likelihood of the supplied measurement.

## Joint moments

For numeric states, `mean(b)` returns the joint mean, `cov(b)` returns the
population covariance, and `var(b)` returns its diagonal.

Particle ``i`` carries a sampled state ``s_i`` and a conditional belief with
mean ``\mu_i`` and covariance ``\Sigma_i``. To compute `mean(b)`, stack each
sampled state above its conditional mean, then average the resulting vectors
using the normalized particle weights ``w_i``.

```math
m_i = \begin{pmatrix} s_i \\ \mu_i \end{pmatrix},
\qquad
m = \sum_i w_i m_i.
```

The law of total covariance splits `cov(b)` into two terms.

```math
C =
\underbrace{\sum_i w_i (m_i-m)(m_i-m)^\top}_{\text{between particles}}
+
\underbrace{\sum_i w_i
\begin{pmatrix}0 & 0 \\ 0 & \Sigma_i\end{pmatrix}}_{\text{within particles}}.
```

- **Between particles.** The first term measures how the joint means ``m_i``
  vary around ``m``. It also captures the cross-covariance between the sampled
  state variables and the state variables estimated by the conditional filter.
- **Within particles.** The second term averages the uncertainty remaining
  in each conditional belief. Within a particle, ``s_i`` is fixed, so it has
  zero variance and zero covariance with every other state variable.
  This leaves ``\Sigma_i`` in the lower-right block and zeros everywhere else.

## Examples

### A binary sensor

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

### Continuous localization with a unicycle

A robot moves forward for one second and gets a noisy GPS reading of its
position. How can that reading tell us which way the robot is facing?
Each particle stores a heading ``ψ`` in `p.s` and a Gaussian belief over
position ``r = (x, y)^\top`` in `p.θ`.

For speed ``v`` and turn rate ``ω``, use the discrete-time model

```math
\begin{aligned}
r_{t+1} &= r_t + v \Delta t
    \begin{bmatrix}\cos ψ_t \\ \sin ψ_t\end{bmatrix} + w_t, \\
ψ_{t+1} &= ψ_t + ω \Delta t + ε_t \pmod{2\pi}, \\
o_{t+1} &= r_{t+1} + ν_{t+1}.
\end{aligned}
```

The noises are independent, zero-mean Gaussians. Given a particle's heading
history, the displacement is a known input. Both the position dynamics and
the GPS measurement are then linear in position. With a Gaussian position
prior, the Kalman filter computes the **exact conditional position belief**.
The finite set of particles still approximates the joint belief.

This example uses GaussianFilters.jl on Julia 1.9 or later. Start with a
uniform heading and a position centered at the origin.

```julia
using ParticleFilters, POMDPTools, Random, LinearAlgebra, Statistics
using ParticleFilters: RBParticle
import GaussianFilters as GF

dt = 1.0
I2 = Matrix{Float64}(I, 2, 2)
Q = 0.1^2 * I2  # position process noise covariance
R = 0.2^2 * I2  # GPS noise covariance
kf = GF.KalmanFilter(GF.LinearDynamicsModel(I2, I2, Q),
                     GF.LinearObservationModel(I2, R))

heading(ψ, a, rng) = rem2pi(ψ + a.ω*dt + 0.05*randn(rng), RoundNearest)
displacement(ψ, a, ψp) = a.v * dt * [cos(ψ), sin(ψ)]
up = RaoBlackwellizedParticleFilter(heading, kf, 1000;
    control=displacement, resample_threshold=0, rng=MersenneTwister(42))

prior = ImplicitDistribution(rng -> RBParticle(2π*rand(rng) - π,
    GF.GaussianBelief(zeros(2), 0.5^2 * I2)))
b = initialize_belief(up, prior)
a = (v=1.0, ω=0.0)
gps = [1.0, 0.0]
bp, info = update_info(up, b, a, gps)

position = mean(bp)[2:3]
mean_heading = angle(sum(w * cis(p.s) for (p, w) in weighted_particles(bp)))
```

`displacement` uses the heading at the **start** of the step (`ψ`). The new
heading (`ψp`) determines the next step's displacement. The GPS reading
passes directly to the Kalman filter.

## Reference

```@docs
RaoBlackwellizedParticleFilter
ParticleFilters.RBParticle
ParticleFilters.gaussian_update
ParticleFilters.conditional_moments
```
