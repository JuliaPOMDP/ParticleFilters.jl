module ParticleFiltersGaussianFiltersExt

using LinearAlgebra
import ParticleFilters
import GaussianFilters as GF

const SupportedFilter = Union{GF.KalmanFilter, GF.ExtendedKalmanFilter, GF.UnscentedKalmanFilter}

_asvector(x::Real) = [x]
_asvector(x::AbstractVector) = x

function ParticleFilters.RaoBlackwellizedParticleFilter(dynamics, filter::SupportedFilter, n::Integer;
        control=(s, a, sp)->a, measurement=(s, a, sp, o)->o, kwargs...)
    function condition(θ, s, a, sp, o)
        u = _asvector(control(s, a, sp))
        y = _asvector(measurement(s, a, sp, o))
        return ParticleFilters.gaussian_update(filter, θ, u, y)
    end
    return ParticleFilters.RaoBlackwellizedParticleFilter(dynamics, condition, n; kwargs...)
end

ParticleFilters.conditional_moments(θ::GF.GaussianBelief) = (θ.μ, θ.Σ)

_update(filter, belief, u, y) = GF.update_with_info(filter, belief, u, y)

# GaussianFilters 0.1.3 references an undefined ΣY in the EKF's measure_info.
# Use its prediction and correction, evaluating the innovation at the predicted mean.
function _update(filter::GF.ExtendedKalmanFilter, belief, u, y)
    predicted = GF.predict(filter, belief, u)
    yp = GF.measure(filter.o, predicted.μ, u)
    H = GF.jacobian(filter.o, predicted.μ, u)
    S = H * predicted.Σ * H' + filter.o.V
    posterior = GF.measure(filter, predicted, y; u=u)
    return posterior, (predicted_measurement=yp, innovation_cov=S)
end

function ParticleFilters.gaussian_update(filter::SupportedFilter, belief::GF.GaussianBelief,
                                         control::AbstractVector, observation::AbstractVector)
    posterior, info = _update(filter, belief, control, observation)
    residual = observation - info.predicted_measurement
    factor = cholesky(Symmetric(info.innovation_cov))
    loglik = -0.5 * (length(residual)*log(2π) + logdet(factor) + sum(abs2, factor.L \ residual))
    return posterior, loglik
end

end
