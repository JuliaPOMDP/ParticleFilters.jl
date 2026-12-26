struct BasicPredictor{F<:Function} <: Function
    dynamics::F
end

(p::BasicPredictor)(b, u, y, rng) = map(x -> p.dynamics(x, u, rng), particles(b))

struct BasicReweighter{G<:Function} <: Function
    reweight::G
end

# Scale prior weights to mean one. This keeps the likelihood scale after
# resampling and avoids accumulating a common factor across updates.
function _prior_weight(b, i)
    w = weight(b, i)
    return iszero(w) ? 0.0 : (w / weight_sum(b)) * n_particles(b)
end

function (r::BasicReweighter)(b, u, ps, y)
    map(1:length(ps)) do i
        x1 = particle(b, i)
        x2 = ps[i]
        _prior_weight(b, i) * r.reweight(x1, u, x2, y)
    end
end
