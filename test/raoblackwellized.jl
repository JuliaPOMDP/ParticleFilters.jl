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
        # Total depletion warns and returns zero weights, which the next update rejects.
        depleted, info = @test_logs (:warn,) update_info(up, b, nothing, [-Inf, -Inf])
        @test weights(depleted) == [0.0, 0.0]
        @test info.ess == 0
        @test info.loglik == -Inf
        @test_throws ArgumentError update(up, depleted, nothing, [0.0, 0.0])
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
        # The returned belief keeps its weights however low the ESS is.
        @test !info.resampled
        @test info.ess ≈ 1
        @test info.loglik ≈ log(0.25)
        @test particles(bp) == [(10+i, 110+i) for i in 1:4]
        @test weights(bp) == [0.0, 0.0, 1.0, 0.0]
        @test particle(b, 3) == (3, 103)
        @test rand(MersenneTwister(42), bp) == (13, 113)

        # The next update resamples it before the proposal.
        bpp, info = update_info(up, bp, 10, 13)
        @test info.resampled
        @test info.ess == 4
        @test info.loglik == 0
        @test all(==((23, 123)), particles(bpp))
        @test weights(bpp) == fill(0.25, 4)
        @test weights(bp) == [0.0, 0.0, 1.0, 0.0]

        # Resampling restores the requested particle count.
        @test n_particles(update(up, ParticleCollection([(3, 103)]), 10, 3)) == 4

        # Uniform weights have full ESS, even when 1/n has no exact binary representation.
        uniform = RaoBlackwellizedParticleFilter((p,a,o,rng)->(p, 0.0), 5; resample_threshold=1)
        _, info = update_info(uniform, ParticleCollection(1:5), nothing, nothing)
        @test info.ess == 5
        @test !info.resampled
    end

    @testset "agreement with BootstrapFilter" begin
        # With no conditional state the two filters should make the same draws.
        # A threshold of one resamples before every update except the first.
        n = 50
        dynamics(s, a, rng) = s + a + randn(rng)
        bootstrap = BootstrapFilter(dynamics, (s,a,sp,o)->exp(-(o-sp)^2/2), n;
            resample_threshold=1.0, rng=MersenneTwister(7))
        up = RaoBlackwellizedParticleFilter(dynamics, (θ,s,a,sp,o)->(θ, -(o-sp)^2/2), n;
            resample_threshold=1, rng=MersenneTwister(7))
        b = ParticleCollection(zeros(n))
        rb = ParticleCollection(fill(RBParticle(0.0, nothing), n))
        for (a, o) in zip([1.0, 0.5, -0.3], [0.8, 1.9, 1.0])
            b = update(bootstrap, b, a, o)
            rb = update(up, rb, a, o)
            @test [p.s for p in particles(rb)] == particles(b)
            @test weights(rb) ≈ weights(b) ./ weight_sum(b)
        end
    end

    @testset "postprocessing" begin
        # Replace a depleted belief, and keep the arguments to check them.
        calls = []
        function restart(bp, args...)
            push!(calls, (bp, args...))
            return weight_sum(bp) > 0 ? bp : ParticleCollection(fill(RBParticle(9, :new), 2))
        end
        propose(p, a, o, rng) = (RBParticle(p.s+a, p.θ), p.s+a == o ? 0.0 : -Inf)
        rng = MersenneTwister(3)
        up = RaoBlackwellizedParticleFilter(propose, 2; resample_threshold=1, postprocess=restart, rng=rng)
        b = WeightedParticleBelief([RBParticle(1, :a), RBParticle(2, :b)], [0.1, 0.9])
        bp, info = @test_logs update_info(up, b, 1, 9) # no depletion warning
        @test particles(bp) == fill(RBParticle(9, :new), 2)
        @test info.resampled
        @test info.ess == 0
        @test info.loglik == -Inf
        @test update(up, bp, 1, 10) isa WeightedParticleBelief

        depleted, a, o, prior, bb, r = calls[1]
        @test weight_sum(depleted) == 0
        @test particles(depleted) == [RBParticle(p.s+1, p.θ) for p in particles(bb)]
        @test (a, o) == (1, 9)
        @test prior === b
        @test weights(bb) == [1.0, 1.0]
        @test r === rng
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
