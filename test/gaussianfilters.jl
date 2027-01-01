module GaussianRBPFTests

using Test, Random, ParticleFilters, POMDPTools, Distributions, LinearAlgebra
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
end

end
