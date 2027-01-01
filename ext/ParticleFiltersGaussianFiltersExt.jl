module ParticleFiltersGaussianFiltersExt

using LinearAlgebra
import ParticleFilters
import GaussianFilters

function ParticleFilters.gaussian_update(
        filter::Union{GaussianFilters.KalmanFilter,GaussianFilters.UnscentedKalmanFilter},
        belief::GaussianFilters.GaussianBelief, control::AbstractVector, observation::AbstractVector)
    posterior, info = GaussianFilters.update_with_info(filter, belief, control, observation)
    residual = observation - info.predicted_measurement
    factor = cholesky(Symmetric(info.innovation_cov))
    loglik = -0.5 * (length(residual)*log(2π) + logdet(factor) + sum(abs2, factor.L \ residual))
    return posterior, loglik
end

end
