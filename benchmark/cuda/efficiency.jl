# GPU benchmark (NVIDIA, CUDA)
using PrimeAttention
using Lux
using CUDA, cuDNN
using Zygote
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
println("GPU: $(CUDA.name(CUDA.device())), Batch=$BATCH_SIZE, Dims=$DIMS, Heads=$HEADS")

# Bring the GPU out of its idle clock state
a = CUDA.rand(Float32, 4096, 4096)
t_end = time() + 3
while time() < t_end
    CUDA.@sync a * a
end

median_of(x) = sort(x)[cld(length(x), 2)]

# Median time of `f()` in ms, after keeping the GPU busy (its clocks drop while the CPU works)
function gpu_time(f)
    CUDA.@sync f()
    slow = @elapsed(CUDA.@sync f()) > 1 # e.g. close to running out of memory
    t_end = time() + 0.5
    while !slow && time() < t_end
        CUDA.@sync f()
    end
    return 1000 * median_of([CUDA.@elapsed(f()) for _ in 1:(slow ? 3 : 20)])
end

function cpu_time(f)
    f()
    return 1000 * median_of([@elapsed(f()) for _ in 1:3])
end

function free_gpu_memory()
    GC.gc(true)
    CUDA.reclaim()
    return nothing
end

# `f()`, or `nothing` if the GPU runs out of memory
function or_oom(f)
    try
        return f()
    catch err
        err isa CUDA.OutOfGPUMemoryError || rethrow()
        free_gpu_memory()
        return nothing
    end
end

function run_benchmark(model, seq_len, rng)
    ps, st = Lux.setup(rng, model)
    x = randn(rng, Float32, DIMS, seq_len, BATCH_SIZE)
    ps_g, st_g, x_g = dev(ps), dev(st), dev(x)
    t_fwd = or_oom(() -> gpu_time(() -> model(x_g, ps_g, st_g)))
    t_bwd = or_oom(() -> gpu_time(() -> Zygote.gradient(p -> sum(abs2, first(model(x_g, p, st_g))), ps_g)))
    mem = or_oom(() -> CUDA.@allocated(model(x_g, ps_g, st_g)) / 1024^2)
    t_cpu = seq_len <= CPU_MAX_SEQ_LEN ? cpu_time(() -> model(x, ps, st)) : nothing
    free_gpu_memory()
    return t_fwd, t_bwd, mem, t_cpu
end

fmt(t, none = "OOM") = isnothing(t) ? none : string(round(t; digits = 3))
row(cols...) = println(join(rpad.(cols, (22, 12, 13, 16, 13, 0)), " | "))

rng = Random.default_rng()
Random.seed!(rng, 0)

for seq_len in SEQ_LENS
    kw = (; heads = HEADS, window = WINDOW, global_tokens = GLOBAL, seq_len_max = seq_len)
    models = [
        "Full Attention" => StandardFullAttention(DIMS; heads = HEADS),
        "Prime Attention" => PrimeSelfAttention(DIMS; kw...),
        "Square Attention" => SquareSelfAttention(DIMS; kw...),
        "Mian-Chowla Attention" => MianChowlaSelfAttention(DIMS; kw...),
    ]
    results = [(name, run_benchmark(model, seq_len, rng)...) for (name, model) in models]
    t_full = results[1][2]

    println()
    println("Sequence Length=$seq_len")
    row("Model", "GPU fwd (ms)", "Speedup (fwd)", "GPU fwd+bwd (ms)", "GPU mem (MiB)", "CPU fwd (ms)")
    for (name, t_fwd, t_bwd, mem, t_cpu) in results
        speedup = isnothing(t_full) || isnothing(t_fwd) ? "-" : "$(round(t_full / t_fwd; digits = 2))x"
        row(name, fmt(t_fwd), speedup, fmt(t_bwd), fmt(mem), fmt(t_cpu, "-"))
    end
end
