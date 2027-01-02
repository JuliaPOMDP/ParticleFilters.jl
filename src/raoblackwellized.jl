"""
    ParticleFilters.RBParticle(s, θ)

A sampled state `s` and the conditional belief `θ` given its sampled history.
A draw from a particle belief returns this entire pair. Treat both fields as
read-only because several descendants can share an ancestor after resampling.

For real scalar or vector sampled states, `Statistics.mean(b)` and
`Statistics.cov(b)` summarize the joint state in sampled-then-conditional
order. The covariance includes within-particle and between-particle uncertainty.
See [`ParticleFilters.conditional_moments`](@ref) for the conditional interface.
"""
struct RBParticle{S,T}
    s::S
    θ::T
end

"""
    RaoBlackwellizedParticleFilter(dynamics, condition, n; <keyword arguments>)
    RaoBlackwellizedParticleFilter(dynamics, filter, n; control, measurement, <keyword arguments>)
    RaoBlackwellizedParticleFilter(propose, n; <keyword arguments>)

Build a POMDPs.jl updater that samples one part of the state with `n` particles
and tracks a conditional belief over the rest. Initialize with a distribution over
[`ParticleFilters.RBParticle`](@ref) values or an existing particle belief.

For a bootstrap proposal, `dynamics(s, a, rng)` draws the next sampled state
`sp`. The function `condition(θ, s, a, sp, o)` predicts and corrects the
conditional belief and returns `(θp, loglik)`. Compute the observation log
likelihood by marginalizing over the *predicted* conditional belief.

With GaussianFilters.jl loaded on Julia 1.9+, pass a Kalman, extended Kalman
or unscented Kalman filter directly as `filter`. The optional functions
`control(s, a, sp)` and `measurement(s, a, sp, o)` return the control and
measurement supplied to the filter. They default to `a` and `o`, respectively.
Scalar inputs are wrapped as one-element vectors. For example, use
`control=(s, a, sp)->sp*a` for a signed displacement.

The Gaussian filter always needs a numeric control. If the action is `nothing`,
use `control=(s, a, sp)->zeros(nu)`, where `nu` is the length of the control.
`GaussianFilters.LinearObservationModel(C, V)` works only when the control and
measurement have the same length. Otherwise, for a measurement of length `ny`,
use `GaussianFilters.LinearObservationModel(C, zeros(ny, nu), V)`.

For other proposals, `propose(p, a, o, rng)` returns a complete updated particle
and the log importance increment, including the transition-to-proposal density
ratio. This form also supports custom particle types. Both forms must leave the
input particle unchanged. Return `-Inf` for an impossible observation.

Like [`BootstrapFilter`](@ref), the updater resamples at the start of an update.
It draws `n` whole particles when the effective sample size of the incoming
belief is below `resample_threshold*n`. It then applies the proposal,
incorporates the prior weights and normalizes in log space.

`POMDPTools.update_info` returns the new belief and a named tuple with the
effective sample size of the new weights `ess`, whether the incoming belief was
`resampled`, and the estimated predictive log likelihood `loglik`. These describe
the update before `postprocess`. If the observation is impossible under every
particle, `ess` is zero and `loglik` is `-Inf`.

# Keyword Arguments
- `resample_threshold::Real=0.5`: normalized ESS threshold for resampling. Zero disables resampling.
- `postprocess=(bp, args...)->bp`: a function to apply to the belief at the end of each update, of the form `postprocess(bp, a, o, b, bb, rng)`. See [Handling Particle Depletion](@ref).
- `rng::AbstractRNG=Random.default_rng()`: random number generator
"""
struct RaoBlackwellizedParticleFilter{F,G,R<:AbstractRNG} <: Updater
    propose::F
    n::Int
    resample_threshold::Float64
    postprocess::G
    rng::R

    function RaoBlackwellizedParticleFilter(propose::F, n::Integer; resample_threshold::Real=0.5,
            postprocess=(bp, args...)->bp, rng::AbstractRNG=Random.default_rng()) where F
        n > 0 || throw(ArgumentError("n must be positive"))
        0 <= resample_threshold <= 1 || throw(ArgumentError("resample_threshold must be in [0, 1]"))
        checked = PostprocessChain(postprocess, check_particle_belief)
        return new{F,typeof(checked),typeof(rng)}(propose, n, resample_threshold, checked, rng)
    end
end

function RaoBlackwellizedParticleFilter(dynamics, condition, n::Integer; kwargs...)
    function propose(p, a, o, rng)
        sp = dynamics(p.s, a, rng)
        θp, loglik = condition(p.θ, p.s, a, sp, o)
        return RBParticle(sp, θp), loglik
    end
    return RaoBlackwellizedParticleFilter(propose, n; kwargs...)
end

function Random.seed!(up::RaoBlackwellizedParticleFilter, seed)
    Random.seed!(up.rng, seed)
    return up
end

initialize_belief(up::RaoBlackwellizedParticleFilter, d) =
    initialize_to(WeightedParticleBelief, up.n, d, up.rng)

update(up::RaoBlackwellizedParticleFilter, b::AbstractParticleBelief, a, o) =
    first(update_info(up, b, a, o))

function update_info(up::RaoBlackwellizedParticleFilter, b::AbstractParticleBelief, a, o)
    total = weight_sum(b)
    n_particles(b) > 0 && isfinite(total) && total > 0 || throw(ArgumentError("invalid prior weight sum"))
    for i in 1:n_particles(b)
        wi = weight(b, i)
        isfinite(wi) && wi >= 0 || throw(ArgumentError("invalid prior weight at particle $i"))
    end

    # Resample before the proposal, as in BootstrapFilter, so that the belief
    # returned to a planner keeps its weights.
    preprocess = NormalizedESSConditionalResampler(low_variance_sample, up.n, up.resample_threshold)
    bb = preprocess(b, a, o, up.rng)

    n = n_particles(bb)
    w = Vector{Float64}(undef, n)
    ps = map(1:n) do i
        p = particle(bb, i)
        if iszero(weight(bb, i))
            # A previous impossible observation can leave undefined conditional statistics.
            w[i] = -Inf
            return p
        end
        pp, increment = up.propose(p, a, o, up.rng)
        w[i] = increment
        w[i] < Inf || throw(ArgumentError("invalid log increment at particle $i"))
        return pp
    end

    shift = maximum(w)
    if shift == -Inf
        # Every particle is impossible. Recovery is left to postprocess.
        bp = WeightedParticleBelief(ps, zeros(n), 0.0)
        ess, loglik = 0.0, -Inf
    else
        # Center before adding the log prior. Even an increment of -1e20 that
        # is common to all particles must preserve unequal prior odds.
        for i in eachindex(w)
            w[i] = (w[i] - shift) + log(weight(bb, i))
        end
        m = maximum(w)
        w .= exp.(w .- m)
        z = sum(w)
        loglik = shift + (m + log(z) - log(weight_sum(bb)))
        w ./= z
        bp = WeightedParticleBelief(ps, w, 1.0)
        # Roundoff must not lower the ESS of uniform weights.
        ess = all(==(w[1]), w) ? Float64(n) : min(effective_sample_size(bp), n)
    end
    bp = up.postprocess(bp, a, o, b, bb, up.rng)
    return bp, (ess=ess, resampled=bb !== b, loglik=loglik)
end

"""
    ParticleFilters.gaussian_update(filter, belief, control, observation)

Return the updated Gaussian belief and predictive log likelihood for a
GaussianFilters.jl Kalman, extended Kalman or unscented Kalman filter.
Use this inside a conditional update to select a filter or control based on
the sampled transition. Requires Julia 1.9 or newer and `import GaussianFilters`.
"""
function gaussian_update end
