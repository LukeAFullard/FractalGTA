# E7 of study C01 (NEW_METHODS_PROTOCOL.md, amendment 17): Pioran 1.2.0 (Lefkir et al. 2025), the model and sampler
# of the authors' example script examples/turing_distributed/single_pl.jl: a single bending power law approximated
# by 20 SHO basis functions, white noise through nu, NUTS with target acceptance 0.8, 500 adaptation steps and
# 1,000 draws. The series are standardised and have no measurement errors, so sigma = 1 for every sample (nu is
# then the white-noise variance in units of the series' variance) and the script's log transform of fluxes is
# left out. The prior of alpha_1 is Uniform(0, 2) instead of the script's Uniform(0, 1.25), so that it contains
# every beta of the design (0.25 to 1.5); all other priors are the script's. beta = the posterior median of alpha_1.
#
# Server: reads lines "CSV_PATH SEED" from stdin (CSV columns t, y; t in days, sorted), writes one JSON line each.
using Turing, AdvancedHMC, MCMCChains, Pioran, Random, Statistics, DelimitedFiles, JSON

@model function inference_model(y, t, σ, f_min, f_max, min_f_b, max_f_b)
    α₁ ~ Uniform(0.0, 2.0)
    f₁ ~ LogUniform(min_f_b, max_f_b)
    α₂ ~ Uniform(1, 4)
    variance ~ LogNormal(log(0.5), 1.25)
    ν ~ Gamma(2, 0.5)
    μ ~ Normal(0, 2)
    σ² = ν .* σ .^ 2
    𝓟 = SingleBendingPowerLaw(α₁, f₁, α₂)
    𝓡 = approx(𝓟, f_min, f_max, 20, variance, basis_function = "SHO")
    f = ScalableGP(μ, 𝓡)
    return y ~ f(t, σ²)
end

function fit(path, seed)
    d = readdlm(path, ',', Float64; skipstart = 1)
    t, y = d[:, 1], d[:, 2]
    y = (y .- mean(y)) ./ std(y)
    σ = ones(length(y))
    f_min, f_max = 1 / (t[end] - t[1]), 1 / minimum(diff(t)) / 2
    f0, fM = f_min / 20.0, f_max * 20.0
    min_f_b, max_f_b = f0 * 4.0, fM / 4.0
    m = inference_model(y, t, σ, f_min, f_max, min_f_b, max_f_b)
    ch = sample(Xoshiro(seed), m, externalsampler(AdvancedHMC.NUTS(0.8)), 1000; n_adapts = 500, progress = false,
                chain_type = MCMCChains.Chains)
    a = vec(Array(ch[:α₁]))
    q(x, p) = quantile(vec(Array(x)), p)
    nd = :numerical_error in names(ch) ? sum(Array(ch[:numerical_error])) : -1
    return Dict("beta" => median(a), "beta_q05" => quantile(a, 0.05), "beta_q95" => quantile(a, 0.95),
                "f1" => q(ch[:f₁], 0.5), "alpha2" => q(ch[:α₂], 0.5), "nu" => q(ch[:ν], 0.5),
                "variance" => q(ch[:variance], 0.5), "numerical_errors" => nd, "n" => length(y))
end

println(JSON.json(Dict("ready" => true, "pioran" => string(pkgversion(Pioran)),
                       "turing" => string(pkgversion(Turing)))))
flush(stdout)
for line in eachline(stdin)
    parts = split(strip(line))
    length(parts) == 2 || continue
    out = try
        fit(parts[1], parse(Int, parts[2]))
    catch e
        Dict("error" => sprint(showerror, e)[1:min(end, 300)])
    end
    println(JSON.json(out))
    flush(stdout)
end
