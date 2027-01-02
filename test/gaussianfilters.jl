module GaussianRBPFTests

using Test, Random, ParticleFilters, POMDPTools, Distributions, LinearAlgebra, Statistics
using ParticleFilters: RBParticle, gaussian_update
import GaussianFilters
const GF = GaussianFilters

@testset "GaussianFilters conditional beliefs" begin
    @testset "predictive likelihood with correlated observations" begin
        A = [0.9 0.1; 0.0 1.0]
        B = ones(2, 1)
        C = [1.0 0.5; 0.0 1.0]
        Q = [0.2 0.1; 0.1 0.3]
        R = [0.4 -0.1; -0.1 0.5]
        d = GF.LinearDynamicsModel(A, B, Q)
        h = GF.LinearObservationModel(C, zeros(2, 1), R)
        prior = GF.GaussianBelief([1.0, -1.0], [0.5 0.1; 0.1 0.5])
        u, o = [0.5], [2.0, 0.0]
        μ = A*prior.μ + B*u
        Σ = A*prior.Σ*A' + Q
        S = C*Σ*C' + R
        for f in (GF.KalmanFilter(d, h), GF.UnscentedKalmanFilter(d, h))
            bp, ll = gaussian_update(f, prior, u, o)
            @test ll ≈ logpdf(MvNormal(C*μ, Symmetric(S)), o)
            @test bp.μ ≈ μ + Σ*C'*(S \ (o-C*μ))
            @test bp.Σ ≈ Σ - Σ*C'*(S \ (C*Σ))
        end
    end

    @testset "conditional Kalman filter against batch conditioning" begin
        # A sampled mode sets the signed velocity of a scalar random walk.
        mat(x) = fill(x, 1, 1)
        kf = GF.KalmanFilter(GF.LinearDynamicsModel(mat(1.0), mat(1.0), mat(0.1)),
                             GF.LinearObservationModel(mat(1.0), mat(0.2)))
        condition(θ, s, a, sp, o) = gaussian_update(kf, θ, [sp*a], [o])
        up = RaoBlackwellizedParticleFilter((s,a,rng)->s, condition, 2; resample_threshold=0)
        prior = GF.GaussianBelief([0.0], mat(0.5))
        b = WeightedParticleBelief([RBParticle(s, prior) for s in (-1, 1)], [3.0, 2.0])
        actions = [0.4, -0.2, 0.1]
        obs = [0.1, -0.3, 0.2]
        ll = 0.0
        for (a, o) in zip(actions, obs)
            b, info = update_info(up, b, a, o)
            ll += info.loglik
        end
        K = [0.5 + 0.1*min(i,j) for i in 1:3, j in 1:3]
        S = K + 0.2I
        evidence = Float64[]
        for (p, w) in zip(particles(b), (0.6, 0.4))
            μ = p.s .* cumsum(actions)
            push!(evidence, w * pdf(MvNormal(μ, S), obs))
            @test only(p.θ.μ) ≈ μ[end] + dot(K[end,:], S \ (obs - μ))
            @test only(p.θ.Σ) ≈ K[end,end] - dot(K[end,:], S \ K[:,end])
        end
        @test weights(b) ≈ evidence ./ sum(evidence)
        @test ll ≈ log(sum(evidence))
    end

    @testset "direct Gaussian construction and joint moments" begin
        mat(x) = fill(x, 1, 1)
        d = GF.LinearDynamicsModel(mat(1.0), mat(1.0), mat(0.1))
        h = GF.LinearObservationModel(mat(1.0), mat(0.5))
        dynamics(s, a, rng) = -s
        prior = GF.GaussianBelief([0.0], mat(0.4))
        b = WeightedParticleBelief([RBParticle(1, prior), RBParticle(-1, prior)])
        for filter in (GF.KalmanFilter(d, h), GF.UnscentedKalmanFilter(d, h))
            # Check the new constructor against the existing callback for signed control.
            direct = RaoBlackwellizedParticleFilter(dynamics, filter, 2;
                control=(s,a,sp)->sp*a, resample_threshold=0, rng=MersenneTwister(42))
            callback = RaoBlackwellizedParticleFilter(dynamics,
                (θ,s,a,sp,o)->gaussian_update(filter, θ, [sp*a], [o]), 2)
            bp, info = update_info(direct, b, 1.0, 0.7)
            ref, ri = update_info(callback, b, 1.0, 0.7)
            @test weights(bp) ≈ weights(ref)
            @test info.loglik ≈ ri.loglik
            @test mean(bp) ≈ mean(ref)
            @test cov(bp) ≈ cov(ref)
            # Exact posterior right-mode probability and mixture moments.
            r = 1/(1+exp(-1.4))
            v = r*(1-r)
            @test mean(bp) ≈ [2r-1, r-0.15]
            @test cov(bp) ≈ [4v 2v; 2v 0.25+v]
            @test !info.resampled

            # Defaults pass vector inputs straight through. A measurement offset
            # can instead be removed for each sampled state.
            plain = RaoBlackwellizedParticleFilter(dynamics, filter, 2)
            shifted = RaoBlackwellizedParticleFilter(dynamics, filter, 2;
                measurement=(s,a,sp,o)->o-sp)
            @test mean(update(plain, b, [1.0], [0.7])) ≈ [0.0, 0.85]
            corrected = update(shifted, b, 0.0, 0.7)
            @test weights(corrected) ≈ weights(bp)
            @test mean(corrected) ≈ [2r-1, 0.85-r]
        end
    end

    @testset "nonlinear EKF prediction and observation" begin
        mat(x) = fill(x, 1, 1)
        f = GF.NonlinearDynamicsModel((x,u)->[x[1]^2+u[1]], mat(0.1))
        h = GF.NonlinearObservationModel((x,u)->[x[1]^2+2u[1]], mat(0.3))
        ekf = GF.ExtendedKalmanFilter(f, h)
        up = RaoBlackwellizedParticleFilter((s,a,rng)->s, ekf, 1)
        prior = GF.GaussianBelief([0.5], mat(0.2))
        b = ParticleCollection([RBParticle(1, prior)])
        bp, info = update_info(up, b, 0.25, 1.0)
        # Predicted x=0.5, P=0.3, H=1, predicted y=0.75, S=0.6.
        @test info.loglik ≈ logpdf(Normal(0.75, sqrt(0.6)), 1.0)
        @test mean(bp) ≈ [1.0, 0.625]
        @test cov(bp) ≈ [0.0 0.0; 0.0 0.15]
    end

    @testset "sampled transition depends on the conditional state" begin
        # Static x ~ N(0,1), sp = s + x + ε, o = x + η, with independent
        # unit-variance noise. Drawing sp also gives information about x.
        mat(x) = fill(x, 1, 1)
        kf = GF.KalmanFilter(GF.LinearDynamicsModel(mat(1.0), mat(0.0), mat(0.0)),
                             GF.LinearObservationModel(mat(1.0), mat(1.0)))
        function propose(p, a, o, rng)
            sp = p.s + p.θ.μ[1] + sqrt(p.θ.Σ[1,1]+1)*randn(rng)
            # The proposal is the marginal transition, so its density cancels.
            predicted, _ = gaussian_update(kf, p.θ, [0.0], [sp-p.s])
            θ, ll = gaussian_update(kf, predicted, [0.0], [o])
            return RBParticle(sp, θ), ll
        end
        up = RaoBlackwellizedParticleFilter(propose, 2; rng=MersenneTwister(24), resample_threshold=0)
        prior = GF.GaussianBelief([0.0], mat(1.0))
        b = ParticleCollection([RBParticle(s, prior) for s in (-1.0, 1.0)])
        o = 0.8
        bp, info = update_info(up, b, nothing, o)
        joint = MvNormal(zeros(2), [2.0 1.0; 1.0 2.0])
        likelihoods = Float64[]
        for (p, pp) in zip(particles(b), particles(bp))
            z = pp.s - p.s
            @test pp.θ.μ[1] ≈ (z+o)/3
            @test pp.θ.Σ[1,1] ≈ 1/3
            push!(likelihoods, pdf(joint, [z,o])/pdf(Normal(0,sqrt(2)), z))
        end
        @test weights(bp) ≈ likelihoods ./ sum(likelihoods)
        @test info.loglik ≈ log(mean(likelihoods))
    end

    @testset "vector states, correlated uncertainty and zero weights" begin
        θ1 = GF.GaussianBelief([-2.0, 1.0], [1.0 0.5; 0.5 2.0])
        θ2 = GF.GaussianBelief([2.0, 3.0], [3.0 -0.5; -0.5 1.0])
        invalid = GF.GaussianBelief(fill(NaN, 2), fill(NaN, 2, 2))
        b = WeightedParticleBelief([RBParticle([NaN, NaN], invalid),
            RBParticle([-1.0, 1.0], θ1), RBParticle([1.0, 1.0], θ2)], [0.0, 1.0, 3.0])
        @test mean(b) ≈ [0.5, 1.0, 1.0, 2.5]
        @test cov(b) ≈ [0.75 0 1.5 0.75; 0 0 0 0; 1.5 0 5.5 1.25; 0.75 0 1.25 2.0]
        @test var(b) ≈ [0.75, 0.0, 5.5, 2.0]
        @test_throws DimensionMismatch cov(ParticleCollection(
            [RBParticle([1.0], θ1), RBParticle([1.0, 2.0], θ2)]))
    end
end

end
