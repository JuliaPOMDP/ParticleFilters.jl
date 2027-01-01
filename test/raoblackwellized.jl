module RBPFTests

using Test, Random, ParticleFilters, POMDPTools, Distributions
using ParticleFilters: RBParticle
using Statistics

struct TargetBelief
    q::Float64
end
ParticleFilters.conditional_moments(θ::TargetBelief) = ([θ.q], fill(θ.q*(1-θ.q), 1, 1))

@testset "Rao-Blackwellized particle filter" begin
    @testset "exact joint posterior over two hidden bits" begin
        # Each particle represents a static bit s. The other bit flips with
        # probability a. Observe equality of the bits through a noisy sensor.
        function condition(q, s, a, sp, o)
            qp = (1-a)*q + a*(1-q)
            l1 = (sp == o) ? 0.9 : 0.1
            evidence = qp*l1 + (1-qp)*(1-l1)
            return qp*l1/evidence, log(evidence)
        end
        up = RaoBlackwellizedParticleFilter((s,a,rng)->s, condition, 2; resample_threshold=0)
        b = WeightedParticleBelief([RBParticle(false, 0.25), RBParticle(true, 0.75)], [6.0, 4.0])
        @test initialize_belief(up, b) === b
        # Compare with Bayes' rule on the full four-state space, independently
        # of the conditional recursion and without Monte Carlo tolerances.
        joint = [0.45 0.15; 0.10 0.30]
        for (a, o) in zip([0.1, 0.5, 0.2, 0.0], [true, false, false, true])
            predicted = joint * [1-a a; a 1-a]
            joint = predicted .* (o ? [0.9 0.1; 0.1 0.9] : [0.1 0.9; 0.9 0.1])
            z = sum(joint)
            joint ./= z
            b, info = @inferred update_info(up, b, a, o)
            @test info.loglik ≈ log(z)
            @test !info.resampled
            @test info.ess ≈ effective_sample_size(b)
            @test sum(weights(b)) ≈ 1
            for (p, w) in weighted_particles(b)
                @test w .* [1-p.θ, p.θ] ≈ joint[1+Int(p.s), :]
            end
        end
    end

    @testset "prior weights, extreme log likelihoods and depletion" begin
        up = RaoBlackwellizedParticleFilter((p,a,o,rng)->(p, o[p.s]), 2)
        b = WeightedParticleBelief([RBParticle(1, :a), RBParticle(2, :b)], [6.0, 4.0])
        bp, info = update_info(up, b, nothing, [-1200.0, -1200.0])
        @test weights(bp) ≈ [0.6, 0.4]
        @test info.loglik ≈ -1200
        @test !info.resampled
        @test weights(update(up, bp, nothing, log.([0.5, 0.25]))) ≈ [0.75, 0.25]
        @test weights(update(up, b, nothing, fill(-1e20, 2))) ≈ [0.6, 0.4]
        dead = update(up, b, nothing, [0.0, -Inf])
        @test weights(update(up, dead, nothing, [0.0, NaN])) == [1.0, 0.0]
        @test weights(b) == [6.0, 4.0]
        @test_throws ErrorException update(up, b, nothing, [-Inf, -Inf])
        @test_throws ArgumentError update(up, b, nothing, [NaN, 0.0])
        @test_throws ArgumentError update(up, b, nothing, [0.0, Inf])
        @test_throws ArgumentError update(up, WeightedParticleBelief([1, 2], [0.0, 0.0]), nothing, nothing)
        @test_throws ArgumentError update(up, WeightedParticleBelief([1, 2], [-1.0, 2.0]), nothing, nothing)
        @test_throws ArgumentError RaoBlackwellizedParticleFilter(identity, 0)
        for t in (-0.1, 1.1, NaN)
            @test_throws ArgumentError RaoBlackwellizedParticleFilter(identity, 5; resample_threshold=t)
        end
    end

    @testset "observation-dependent proposal and resampling whole particles" begin
        # Custom particles. The second component identifies the sampled history.
        proposal(p, a, o, rng) = ((p[1]+a, p[2]+a), p[1] == o ? 0.0 : -Inf)
        up = RaoBlackwellizedParticleFilter(proposal, 4; rng=MersenneTwister(45))
        b = ParticleCollection([(i, 100+i) for i in 1:4])
        bp, info = update_info(up, b, 10, 3)
        @test info.resampled
        @test info.ess ≈ 1
        @test info.loglik ≈ log(0.25)
        @test all(==((13, 113)), particles(bp))
        @test weights(bp) == fill(0.25, 4)
        @test particle(b, 3) == (3, 103)
        @test rand(MersenneTwister(42), bp) == (13, 113)

        # Strict threshold comparison, even when 1/n has no exact binary representation.
        uniform = RaoBlackwellizedParticleFilter((p,a,o,rng)->(p, 0.0), 5; resample_threshold=1)
        _, info = update_info(uniform, ParticleCollection(1:5), nothing, nothing)
        @test info.ess == 5
        @test !info.resampled
    end

    @testset "initial distribution, seeding and runfilter" begin
        d = ImplicitDistribution(rng -> RBParticle(rand(rng, 1:10), 0))
        dynamics(s, a, rng) = s + rand(rng, 1:10)
        condition(θ, s, a, sp, o) = (θ + sp - s, 0.0)
        up = RaoBlackwellizedParticleFilter(dynamics, condition, 20; rng=MersenneTwister(9))
        b = initialize_belief(up, d)
        @test n_particles(b) == 20
        expected = update(up, b, nothing, nothing)
        @test Random.seed!(up, 9) === up
        bs = runfilter(up, d, [nothing, nothing], [nothing, nothing])
        @test particles(bs[1]) == particles(expected)
        @test all(p -> p.θ > 0, particles(bs[2]))
        @test all(p -> p.θ == 0, particles(b))
    end

    @testset "conditional moments without GaussianFilters" begin
        ps = [RBParticle(-1, TargetBelief(0.25)), RBParticle(1, TargetBelief(0.75))]
        for b in (ParticleCollection(ps), WeightedParticleBelief(ps, [2.0, 2.0]))
            @test mean(b) ≈ [0.0, 0.5]
            @test cov(b) ≈ [1.0 0.25; 0.25 0.25]
            @test var(b) ≈ [1.0, 0.25]
        end
        @test_throws ArgumentError mean(WeightedParticleBelief(ps, [0.0, 0.0]))
        @test_throws ArgumentError cov(WeightedParticleBelief(ps, [-1.0, 2.0]))
        @test_throws ArgumentError mean(ParticleCollection([RBParticle(:left, TargetBelief(0.2))]))
        @test_throws ArgumentError mean(ParticleCollection([RBParticle(1, 0.2)]))
    end
end

end
