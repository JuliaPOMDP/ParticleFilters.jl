using ParticleFilters
using POMDPs
using POMDPModels
using POMDPLinter: @implemented
using Test
using POMDPTools
using Random
using Distributions
using Documenter # for doctest

doctest(ParticleFilters)

struct P <: POMDP{Nothing,Nothing,Nothing} end
ParticleFilters.obs_weight(::P, ::Nothing, ::Nothing, ::Nothing, ::Nothing) = 1.0

@testset "implemented" begin
    @test @implemented obs_weight(::P, ::Nothing, ::Nothing, ::Nothing, ::Nothing)
    @test obs_weight(P(), nothing, nothing, nothing, nothing) == 1.0
end

include("example.jl")
include("domain_specific_resampler.jl")
include("beliefs.jl")

struct ContinuousPOMDP <: POMDP{Float64,Float64,Float64} end
@testset "infer" begin
    p = TigerPOMDP()
    filter = BootstrapFilter(p, 10000)
    Random.seed!(filter, 47)
    b = @inferred initialize_belief(filter, initialstate(p))
    @testset "sir" begin
        m = @inferred mode(b)
        m = @inferred mean(b)
        it = @inferred support(b)
        @inferred weighted_particles(b)
    end
    @testset "lowvar" begin
        @inferred low_variance_sample(b, 100, Random.default_rng())
        @test all(s in support(b) for s in low_variance_sample(b, 100, Random.default_rng()))

        ps = particles(b)
        ws = ones(length(ps))
        @inferred low_variance_sample(WeightedParticleBelief(ps, ws, sum(ws)), 100, MersenneTwister(3))
        @inferred low_variance_sample(WeightedParticleBelief{Bool}(ps, ws, sum(ws), nothing, nothing), 100, MersenneTwister(3))
    end
    # test that the special method for ParticleCollections works
    @testset "collection" begin
        b = ParticleCollection(1:100)
        rb1 = @inferred low_variance_sample(b, 100, MersenneTwister(3))
        rb2 = @inferred low_variance_sample(WeightedParticleBelief(particles(b), ones(n_particles(b))), 100, MersenneTwister(3))
        @test all(rb1 .== rb2)
    end

    @testset "unweighted" begin
        rng = MersenneTwister(47)
        uf = UnweightedParticleFilter(p, 1000, rng)
        ps = @inferred initialize_belief(uf, initialstate(p))
        a = @inferred rand(rng, actions(p))
        sp, o = @inferred @gen(:sp, :o)(p, rand(rng, ps), a, rng)
        bp = @inferred update(uf, ps, a, o)

        wp1 = @inferred collect(weighted_particles(ParticleCollection([1, 2])))
        wp2 = @inferred collect(weighted_particles(WeightedParticleBelief([1, 2], [1.0, 1.0])))
        @test wp1 == wp2
    end

    @testset "normal" begin
        pf = BootstrapFilter(ContinuousPOMDP(), 100)
        ps = @inferred initialize_belief(pf, Normal())
    end
end

struct TerminalPOMDP <: POMDP{Int,Int,Float64} end
POMDPs.isterminal(::TerminalPOMDP, s) = s == 1
POMDPs.observation(::TerminalPOMDP, a, sp) = Normal(sp)
POMDPs.transition(::TerminalPOMDP, s, a) = Deterministic(s + a)
@testset "pomdp terminal" begin
    pomdp = TerminalPOMDP()
    pf = BootstrapFilter(pomdp, 100)
    bp = update(pf, initialize_belief(pf, Categorical([0.5, 0.5])), -1, 1.0)
    @test all(particles(bp) .== 1)
end

@testset "bootstrap weights with conditional resampling" begin
    pomdp = TerminalPOMDP()
    dynamics(s, a, rng) = s + a
    likelihood(s, a, sp, o) = pdf(Normal(sp), o)
    for pf in (BootstrapFilter(dynamics, likelihood, 2), BootstrapFilter(pomdp, 2))
        # Both states are nonterminal. With action 0 they stay put, and ESS/N ≈ 0.96.
        b = WeightedParticleBelief([2, 4], [3.0, 2.0])
        bp = update(pf, b, 0, 3.0)
        @test pdf(bp, 2) ≈ 0.6 # equal likelihoods preserve the prior

        # The next observation favors state 2 by a likelihood ratio of exp(2).
        bpp = update(pf, bp, 0, 2.0)
        @test weight(bpp, 1) / weight(bpp, 2) ≈ (3/2) * exp(2)

        # Resampling copies the only positive-weight particle and resets both weights.
        depleted = WeightedParticleBelief([2, 4], [1.0, 0.0])
        resampled = update(pf, depleted, 0, 3.0)
        @test particles(resampled) == [2, 2]
        @test weights(resampled) ≈ fill(pdf(Normal(2), 3.0), 2)
    end
end

@testset "alpha" begin
    # test specific method for alpha vector policies and particle beliefs
    pomdp = BabyPOMDP()
    # the first two alphas were gotten from FIB.jl; the third is from always feeding (see #46)
    alphas = [[-16.0629, -36.5093], [-19.4557, -29.4557], [-50.0, -60.0]]
    amap = collect(ordered_actions(pomdp))
    push!(amap, true)
    policy = AlphaVectorPolicy(pomdp, alphas, amap)

    # initial belief is 100% confidence in baby being hungry
    b = ParticleCollection([true for i = 1:100])

    # because baby is hungry, policy should feed (return true)
    @test action(policy, b) == true
    @test isapprox(value(policy, b), -29.4557)
end
