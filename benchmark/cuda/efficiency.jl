# GPU benchmark (NVIDIA, CUDA). Run from the repository root with:
#   julia --project=benchmark/cuda -e 'using Pkg; Pkg.instantiate()'
#   julia --project=benchmark/cuda benchmark/cuda/efficiency.jl [heads]
using PrimeAttention
using Lux
using CUDA, cuDNN
using Zygote
using Printf
using Random

include(joinpath(@__DIR__, "..", "full_attention.jl"))

# Configuration
const DIMS = 64      # Embedding dimension
const BATCH_SIZE = 4 # Batch size
const GLOBAL = 3     # Global tokens
const WINDOW = 3     # Local window size
const HEADS = isempty(ARGS) ? 1 : parse(Int, ARGS[1]) # Attention heads
const SEQ_LENS = [1024, 2048, 4096, 8192, 16384, 32768] # Sequence lengths (N)
const CPU_MAX_SEQ_LEN = 4096 # Also time the CPU forward pass up to this length

CUDA.functional() || error("CUDA is not functional on this machine")
dev = gpu_device()
@printf("GPU: %s, Batch=%d, Dims=%d, Heads=%d\n", CUDA.name(CUDA.device()), BATCH_SIZE, DIMS, HEADS)

# Bring the GPU out of its idle clock state before timing anything
let a = CUDA.rand(Float32, 4096, 4096)
    t_end = time() + 3
    while time() < t_end
        CUDA.@sync a * a
    end
end

median_of(x) = sort(x)[cld(length(x), 2)]

# Median time of `f()` in milliseconds, measured on the GPU
function gpu_time(f; samples = 20)
    CUDA.@sync f() # compile
    t = @elapsed CUDA.@sync f()
    if t > 1 # very slow runs, e.g. when close to running out of memory
        samples = 3
    else # keep the GPU busy for a moment, as its clocks drop while the CPU works alone
        t_end = time() + 0.5
        while time() < t_end
            CUDA.@sync f()
        end
    end
    return 1000 * median_of([CUDA.@elapsed(f()) for _ in 1:samples])
end

function cpu_time(f; samples = 3)
    f() # compile and warm up
    return median_of([@elapsed(f()) for _ in 1:samples]) * 1000
end

function free_gpu_memory()
    GC.gc(true)
    CUDA.reclaim()
    return nothing
end

# Runs `f()`, returning `nothing` if the GPU runs out of memory
function or_oom(f)
    try
        return f()
    catch err
        err isa CUDA.OutOfGPUMemoryError || rethrow()
        free_gpu_memory()
        return nothing
    end
end

fmt(t) = t === nothing ? "OOM" : @sprintf("%.3f", t)

function run_benchmark(name, model, seq_len, rng)
    ps, st = Lux.setup(rng, model)
    x = randn(rng, Float32, DIMS, seq_len, BATCH_SIZE)
    ps_g, st_g, x_g = dev(ps), dev(st), dev(x)
    loss(p) = sum(abs2, first(model(x_g, p, st_g)))

    t_fwd = or_oom(() -> gpu_time(() -> model(x_g, ps_g, st_g)))
    mem = or_oom(() -> CUDA.@allocated(model(x_g, ps_g, st_g)) / 1024^2)
    t_bwd = or_oom(() -> gpu_time(() -> Zygote.gradient(loss, ps_g)))
    t_cpu = seq_len <= CPU_MAX_SEQ_LEN ? cpu_time(() -> model(x, ps, st)) : nothing
    free_gpu_memory()
    return (; name, t_fwd, t_bwd, mem, t_cpu)
end

rng = Random.default_rng()
Random.seed!(rng, 0)

for seq_len in SEQ_LENS
    models = [
        "Full Attention" => StandardFullAttention(DIMS; heads = HEADS),
        "Prime Attention" => PrimeSelfAttention(
            DIMS; heads = HEADS, window = WINDOW, global_tokens = GLOBAL, seq_len_max = seq_len,
        ),
        "Square Attention" => SquareSelfAttention(
            DIMS; heads = HEADS, window = WINDOW, global_tokens = GLOBAL, seq_len_max = seq_len,
        ),
        "Mian-Chowla Attention" => MianChowlaSelfAttention(
            DIMS; heads = HEADS, window = WINDOW, global_tokens = GLOBAL, seq_len_max = seq_len,
        ),
    ]
    results = [run_benchmark(name, model, seq_len, rng) for (name, model) in models]
    t_full = results[1].t_fwd

    @printf("\nSequence Length=%d\n", seq_len)
    @printf(
        "%-22s | %-12s | %-13s | %-16s | %-14s | %s\n",
        "Model", "GPU fwd (ms)", "Speedup (fwd)", "GPU fwd+bwd (ms)", "GPU mem (MiB)", "CPU fwd (ms)",
    )
    for r in results
        speedup = (t_full === nothing || r.t_fwd === nothing) ? "-" : @sprintf("%.2fx", t_full / r.t_fwd)
        @printf(
            "%-22s | %-12s | %-13s | %-16s | %-14s | %s\n",
            r.name, fmt(r.t_fwd), speedup, fmt(r.t_bwd), fmt(r.mem), r.t_cpu === nothing ? "-" : fmt(r.t_cpu),
        )
    end
end
