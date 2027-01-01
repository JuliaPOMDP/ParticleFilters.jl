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
    RaoBlackwellizedParticleFilter(dynamics, condition, n; resample_threshold=0.5, rng=Random.default_rng())
    RaoBlackwellizedParticleFilter(dynamics, filter, n; control, measurement, resample_threshold, rng)
    RaoBlackwellizedParticleFilter(propose, n; resample_threshold=0.5, rng=Random.default_rng())

Build a POMDPs.jl updater that samples one part of the state and tracks a
conditional belief over the rest. Initialize with a distribution over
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

For other proposals, `propose(p, a, o, rng)` returns a complete updated particle
and the log importance increment, including the transition-to-proposal density
ratio. This form also supports custom particle types. Both forms must leave the
input particle unchanged. Return `-Inf` for an impossible observation.

The updater incorporates the prior weights and normalizes in log space. It
resamples whole particles when the effective sample size falls below
`resample_threshold` times the current population size. Set the threshold to
zero to disable resampling. `POMDPTools.update_info` returns the new belief and
a named tuple with pre-resampling `ess`, `resampled`, and the estimated
predictive log likelihood `loglik`.
"""
struct RaoBlackwellizedParticleFilter{F,R<:AbstractRNG} <: Updater
    propose::F
    n::Int
    resample_threshold::Float64
    rng::R

    function RaoBlackwellizedParticleFilter(propose::F, n::Integer;
            resample_threshold::Real=0.5, rng::AbstractRNG=Random.default_rng()) where F
        n > 0 || throw(ArgumentError("n must be positive"))
        0 <= resample_threshold <= 1 || throw(ArgumentError("resample_threshold must be in [0, 1]"))
        return new{F,typeof(rng)}(propose, n, resample_threshold, rng)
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
    n = n_particles(b)
    total = weight_sum(b)
    n > 0 && isfinite(total) && total > 0 || throw(ArgumentError("invalid prior weight sum"))

    w = Vector{Float64}(undef, n)
    ps = map(1:n) do i
        p = particle(b, i)
        wi = weight(b, i)
        isfinite(wi) && wi >= 0 || throw(ArgumentError("invalid prior weight at particle $i"))
        if iszero(wi)
            # A previous impossible observation can leave undefined conditional statistics.
            w[i] = -Inf
            return p
        end
        pp, increment = up.propose(p, a, o, up.rng)
        w[i] = increment
        w[i] < Inf || throw(ArgumentError("invalid log increment at particle $i"))
        return pp
    end

    # Center before adding the log prior. Even an increment of -1e20 that
    # is common to all particles must preserve unequal prior odds.
    shift = maximum(w)
    shift == -Inf && error("RBPF: observation has zero likelihood under every particle")
    for i in eachindex(w)
        w[i] = (w[i] - shift) + log(weight(b, i))
    end
    m = maximum(w)
    w .= exp.(w .- m)
    z = sum(w)
    loglik = shift + (m + log(z) - log(total))
    w ./= z
    bp = WeightedParticleBelief(ps, w, 1.0)
    # A roundoff error in ESS must not trigger resampling of uniform weights.
    ess = all(==(w[1]), w) ? Float64(n) : min(effective_sample_size(bp), n)
    resampled = ess < up.resample_threshold * n
    if resampled
        bp = WeightedParticleBelief(low_variance_sample(bp, n, up.rng), fill(1.0/n, n), 1.0)
    end
    return bp, (ess=ess, resampled=resampled, loglik=loglik)
end

"""
    ParticleFilters.gaussian_update(filter, belief, control, observation)

Return the updated Gaussian belief and predictive log likelihood for a
GaussianFilters.jl Kalman, extended Kalman or unscented Kalman filter.
Use this inside a conditional update to select a filter or control based on
the sampled transition. Requires Julia 1.9 or newer and `import GaussianFilters`.
"""
function gaussian_update end
