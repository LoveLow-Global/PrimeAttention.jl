using PrimeAttention
using Lux
using CUDA, cuDNN
using Enzyme
using Optimisers
using Zygote
using Random
using Test

CUDA.functional() || error("CUDA is not functional on this machine")

@testset "PrimeAttention.jl on CUDA" begin
    rng = Random.default_rng()
    Random.seed!(rng, 0)
    loss(ps, layer, x, st) = sum(abs2, first(layer(x, ps, st))) / length(x)

    @testset "GPU vs CPU (Float64)" begin
        dev = gpu_device(nothing, nothing) # keeps Float64
        configs = [
            (PrimeSelfAttention, 16, 1, 64, 3, 2),
            (SquareSelfAttention, 16, 2, 64, 3, 2),
            (MianChowlaSelfAttention, 16, 4, 64, 3, 2),
            (PrimeSelfAttention, 16, 2, 64, 7, 12),
            (PrimeSelfAttention, 16, 2, 600, 3, 3),
            (SquareSelfAttention, 96, 2, 64, 3, 2), # heads larger than `MAX_REGISTER_HEAD`
            (MianChowlaSelfAttention, 64, 1, 600, 3, 3),
        ]
        @testset "$factory, dims = $dims, heads = $heads, n = $n, W = $W, G = $G" for (factory, dims, heads, n, W, G) in configs
            layer = factory(dims; heads, window = W, global_tokens = G, seq_len_max = n)
            ps, st = Lux.setup(rng, layer)
            ps = f64(ps)
            x = randn(rng, Float64, dims, n, 2)
            y, _ = layer(x, ps, st)
            dps, _, dx, _ = Enzyme.gradient(Enzyme.Reverse, loss, ps, Const(layer), x, Const(st))

            ps_g, st_g, x_g = dev(ps), dev(st), dev(x)
            y_g, _ = layer(x_g, ps_g, st_g)
            dps_g, dx_g = Zygote.gradient((p, x) -> loss(p, layer, x, st_g), ps_g, x_g)

            @test y_g isa CuArray{Float64}
            @test Array(y_g) ≈ y
            @test Array(dx_g) ≈ dx
            for k in (:Wi, :Wo), f in (:weight, :bias)
                @test Array(dps_g[k][f]) ≈ dps[k][f]
            end
        end
    end

    @testset "Training (Float32)" begin
        dev = gpu_device()
        model = Chain(Dense(16 => 32), PrimeSelfAttention(32; heads = 4), LayerNorm((32,)), Dense(32 => 16))
        ps, st = Lux.setup(rng, model) |> dev
        x, y = (randn(rng, Float32, 16, 128, 2) |> dev for _ in 1:2)
        train_state = Training.TrainState(model, ps, st, Adam(0.01f0))
        losses = Float32[]
        for _ in 1:20
            _, l, _, train_state = Training.single_train_step!(AutoZygote(), MSELoss(), (x, y), train_state)
            push!(losses, l)
        end
        @test all(isfinite, losses)
        @test last(losses) < first(losses)
    end
end
