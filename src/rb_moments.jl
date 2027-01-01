"""
    ParticleFilters.conditional_moments(θ) -> (μ, Σ)

Return the mean vector and covariance matrix of the conditional state
represented by `θ`. Implement this for your own conditional belief type to
enable `mean(b)` and `cov(b)` for numeric RB particles. GaussianFilters.jl
beliefs support this automatically. A bare number or array of sufficient
statistics has no universal probabilistic interpretation.
"""
function conditional_moments(θ)
    throw(ArgumentError("define ParticleFilters.conditional_moments for $(typeof(θ))"))
end

_rb_coordinates(s::Real) = (s,)
_rb_coordinates(s::AbstractVector{<:Real}) = s
_rb_coordinates(s) = throw(ArgumentError("joint moments require a real scalar or vector sampled state"))

# Skip zero-weight particles before reading their possibly undefined statistics.
function _rb_mean(b)
    total = weight_sum(b)
    isfinite(total) && total > 0 || throw(ArgumentError("invalid prior weight sum"))
    i = findfirst(j -> weight(b, j) > 0, 1:n_particles(b))
    isnothing(i) && throw(ArgumentError("no positive particle weights"))
    p = particle(b, i)
    s = _rb_coordinates(p.s)
    μ, Σ = conditional_moments(p.θ)
    d, k = length(s), length(μ)
    m = zeros(promote_type(Float64, eltype(s), eltype(μ), eltype(Σ)), d+k)
    for (p, w) in weighted_particles(b)
        iszero(w) && continue
        isfinite(w) && w > 0 || throw(ArgumentError("invalid particle weight"))
        s = _rb_coordinates(p.s)
        μ, Σ = conditional_moments(p.θ)
        length(s) == d && length(μ) == k && size(Σ) == (k, k) ||
            throw(DimensionMismatch("inconsistent RB particle dimensions"))
        @views m[1:d] .+= (w/total) .* s
        @views m[d+1:end] .+= (w/total) .* μ
    end
    return m, d
end

# Separate methods keep dispatch unambiguous with mean(::ParticleCollection).
Statistics.mean(b::ParticleCollection{<:RBParticle}) = first(_rb_mean(b))
Statistics.mean(b::WeightedParticleBelief{<:RBParticle}) = first(_rb_mean(b))

function Statistics.cov(b::AbstractParticleBelief{<:RBParticle})
    m, d = _rb_mean(b)
    C = zeros(eltype(m), length(m), length(m))
    δ = similar(m)
    for (p, w) in weighted_particles(b)
        iszero(w) && continue
        μ, Σ = conditional_moments(p.θ)
        α = w / weight_sum(b)
        @views δ[1:d] .= _rb_coordinates(p.s) .- m[1:d]
        @views δ[d+1:end] .= μ .- m[d+1:end]
        # Between-particle variation includes both cross-covariance blocks.
        C .+= α .* (δ .* δ')
        # Within each particle the sampled state is fixed.
        @views C[d+1:end, d+1:end] .+= α .* Σ
    end
    return C
end

Statistics.var(b::AbstractParticleBelief{<:RBParticle}) = diag(cov(b))
