# GPU tests (NVIDIA, CUDA). Run them from the repository root with
#   GROUP=GPU julia --project -e 'using Pkg; Pkg.test()'
# (GROUP=All runs the CPU tests too), or directly with:
#   julia --project=test/cuda -e 'using Pkg; Pkg.instantiate()'
#   julia --project=test/cuda test/cuda/runtests.jl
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
    batch = 2

    loss(ps, layer, x, st) = sum(abs2, first(layer(x, ps, st))) / length(x)

    @testset "GPU vs CPU (Float64)" begin
        # On the CPU the layer runs `sparse_index_kernel!`, differentiated by Enzyme; on the GPU
        # it runs the KernelAbstractions kernels, differentiated by Zygote through the `rrule`
        dev = gpu_device(nothing, nothing) # default device, keeping Float64
        configs = [
            (PrimeSelfAttention, 16, 1, 64, 3, 2),
            (SquareSelfAttention, 16, 2, 64, 3, 2),
            (MianChowlaSelfAttention, 16, 4, 64, 3, 2),
            (PrimeSelfAttention, 16, 2, 64, 7, 12), # every key is global or in the window
            (PrimeSelfAttention, 16, 2, 600, 3, 3), # a longer sequence
            # Heads larger than `MAX_REGISTER_HEAD` use the other forward kernel
            (SquareSelfAttention, 96, 2, 64, 3, 2),
            (MianChowlaSelfAttention, 64, 1, 600, 3, 3),
        ]
        @testset "$factory, dims = $dims, heads = $heads, n = $n, W = $W, G = $G" for (factory, dims, heads, n, W, G) in configs
            layer = factory(dims; heads, window = W, global_tokens = G, seq_len_max = n)
            ps, st = Lux.setup(rng, layer)
            ps = f64(ps)
            x = randn(rng, Float64, dims, n, batch)

            y, _ = layer(x, ps, st)
            dps = Enzyme.make_zero(ps)
            dx = zero(x)
            Enzyme.autodiff(
                Enzyme.Reverse,
                loss,
                Active,
                Duplicated(ps, dps),
                Const(layer),
                Duplicated(copy(x), dx),
                Const(st),
            )

            ps_g, st_g, x_g = dev(ps), dev(st), dev(x)
            y_g, _ = layer(x_g, ps_g, st_g)
            dps_g, dx_g = Zygote.gradient((p, xx) -> loss(p, layer, xx, st_g), ps_g, x_g)

            @test y_g isa CuArray{Float64}
            @test Array(y_g) ≈ y
            @test Array(dps_g.Wi.weight) ≈ dps.Wi.weight
            @test Array(dps_g.Wi.bias) ≈ dps.Wi.bias
            @test Array(dps_g.Wo.weight) ≈ dps.Wo.weight
            @test Array(dps_g.Wo.bias) ≈ dps.Wo.bias
            @test Array(dx_g) ≈ dx
        end
    end

    @testset "Training (Float32)" begin
        # A Lux training loop on the GPU, with gradients from Zygote
        dev = gpu_device()
        dims = 16
        model = Chain(
            Dense(dims => 32),
            PrimeSelfAttention(32; heads = 4, global_tokens = 2, window = 3),
            LayerNorm((32,)),
            Dense(32 => dims),
        )
        ps, st = Lux.setup(rng, model) |> dev
        x = randn(rng, Float32, dims, 128, batch) |> dev
        y = randn(rng, Float32, dims, 128, batch) |> dev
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
