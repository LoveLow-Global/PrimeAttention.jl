# PrimeAttention.jl

![Prime Attention Heatmap](images/prime_attention_heatmap.png)

A sparse, number-theoretic attention mechanism library for [Lux](https://github.com/LuxDL/Lux.jl), running on CPUs and GPUs.

Julia 1.11 required, 1.12 or higher recommended.

## Overview

**PrimeAttention.jl** provides sparse attention layers that leverage number-theoretic sequences to define connectivity patterns. By using mathematical sequences instead of dense matrices or random sparsity, these layers achieve long-range dependencies with significantly lower computational complexity than standard $O(N^2)$ Transformers.

Inspired by architectures like [BigBird](https://arxiv.org/abs/2007.14062), this package implements a hybrid mechanism that combines three strategies:
1.  **Global Tokens:** For sequence-wide context summaries.
2.  **Sliding Window:** For local syntax and immediate context.
3. **Theoretic Intervals:** Sparse long-range connections based on Primes, Squares, or the Mian-Chowla sequence.


## Usage

The package provides factory functions that return a `SparseIndexAttention` layer. Because this library is built on **Lux.jl**, it utilizes explicit parameter and state management.

The embedding is split into `heads` attention heads of equal size, so the embedding dimension must be divisible by `heads`.

Here is a simple example:

```julia
using Lux
using PrimeAttention
using Random

# Parameters
embed_dim = 64
n_heads = 4
global_tokens = 2
window_size = 3

# Initialize layer
attention_layer = PrimeSelfAttention(embed_dim; heads=n_heads, global_tokens=global_tokens, window=window_size)

rng = Random.default_rng()
Random.seed!(rng, 0)
ps, st = Lux.setup(rng, attention_layer)

# Dummy input
x = rand(Float32, embed_dim, 128, 8)

# Forward pass
y, st = attention_layer(x, ps, st)

println("Input:  ", size(x))
println("Output: ", size(y))

# Lux Chain
model = Chain(
    Dense(32 => 64),
    PrimeSelfAttention(64; heads=4, global_tokens=2, window=3), 
    LayerNorm((64,)),
    Dense(64 => 10)
)

ps_model, st_model = Lux.setup(rng, model)
```

### GPU

On GPU the layers run [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) kernels. They are only tested on a single NVIDIA GPU (5080) with [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl). Load `CUDA` and `cuDNN` (or `LuxCUDA`) and move the parameters and data with Lux's `gpu_device()`:

```julia
using Lux, PrimeAttention, Random
using CUDA, cuDNN

dev = gpu_device()
layer = PrimeSelfAttention(64; heads=4, global_tokens=2, window=3)
ps, st = Lux.setup(Random.default_rng(), layer) |> dev
x = rand(Float32, 64, 1024, 8) |> dev

y, st = layer(x, ps, st)  # y is a CuArray
```

For gradients on the GPU, use [Zygote.jl](https://github.com/FluxML/Zygote.jl), for example `AutoZygote()` in Lux's training API.

## Layer

While not linear, this offers a significant speedup over standard $O(N^2)$ attention.

| Layer | Sequence | Density ($i$-th token) | Complexity | Best For |
| :--- | :--- | :--- | :--- | :--- |
| `PrimeSelfAttention` | Primes $\{2, 3, 5, \dots\}$ | $\approx 1/\ln i$ | $O(N^2 / \ln N)$ | Balanced long-range skip |
| `SquareSelfAttention` | Squares $\{1, 4, 9, \dots\}$ | $\approx 1/\sqrt{i}$ | $O(N \sqrt{N})$ | Extremely sparse / Efficiency |
| `MianChowlaSelfAttention` | Mian-Chowla $\{1, 2, 4, 8, 13, \dots\}$ | $< 1/\sqrt{i}$ | $O(N \sqrt{N})$ | Non-redundant "Sidon" patterns | 


## Number-Theoretic Background

### 1. Prime Intervals

Based on the Prime Number Theorem, the density of connections follows $\pi(x) \approx x/\ln x$. This provides a fading resolution where recent history is dense and distant history is sparse.

### 2. Square Intervals

Connections are restricted to $j = i - n^2$. This is significantly sparser than Primes. Because the number of squares up to $N$ is exactly $\lfloor\sqrt{N}\rfloor$, the total complexity reduces from quadratic to sub-quadratic $O(N\sqrt{N})$.

### 3. Mian-Chowla (Greedy Sidon Set)

The Mian-Chowla sequence is also known as the greedy Sidon set. In an attention context, this ensures that the "relative distances" between attended tokens are unique, theoretically reducing redundant information capture across sparse heads.

## Architecture

For a query token at index $i$ and a key token at index $j$, the causal mask is defined as

$$A_{i,j} = 
\begin{cases} 
1 & \text{if } j \leq G & \text{(Global)} \\
1 & \text{if } i - j \leq W & \text{(Window)} \\
1 & \text{if } (i - j) \in \mathcal{S} & \text{(Sequence } \mathcal{S}\text{)} \\
0 & \text{otherwise}
\end{cases}$$

Where $G$ is the number of global tokens and $W$ is the window size.


## Implementation Notes

- Architecture: Now using [Lux.jl](https://luxdl.github.io/Lux.jl/stable/) to leverage explicit parameter (`ps`) and state (`st`) management, making it highly modular.

- Refactored Kernel: All layers share a universal, in-place `sparse_index_kernel!`. Memory is strictly pre-allocated to guarantee type stability and prevent garbage collection bottlenecks during forward pass.

- GPU Kernels: On GPUs, KernelAbstractions kernels compute the same attention pattern with one thread per token, head and sequence, and a single-pass ("online") softmax. The backward pass has its own kernels, provided as a ChainRulesCore `rrule`. The GPU tests in [`test/cuda`](test/cuda/runtests.jl) check the results and gradients against the CPU implementation; run them with `GROUP=GPU julia --project -e 'using Pkg; Pkg.test()'` (`GROUP=All` runs the CPU tests too).

- Differentiation: Fully compatible with [Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl) for fast, LLVM-level reverse-mode automatic differentiation. Pass the input as `Duplicated` rather than `Const`: for a `Const` 3-D input, Lux's `Dense` needs runtime activity (`set_runtime_activity`), which then overwrites the input with its gradient. See [`test/runtests.jl`](test/runtests.jl) for an example. Zygote also works, on the CPU and on GPUs, through the `rrule`. Enzyme does not yet differentiate Lux's `Dense` layers on GPUs, so use Zygote there.

- Performance: While the asymptotic complexity is reduced mathematically, the CPU speedup is limited by scalar iteration. On GPUs, the sparse layers need far less memory than standard attention, and Square and Mian-Chowla attention are much faster for long sequences (see the table below). Prime attention keeps many more connections (about $N / \ln N$ per token), so it is only faster than standard attention for long sequences or small heads. To compare against standard causal full attention, run `julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'` and then `julia --project=benchmark benchmark/efficiency.jl` from the repository root; for an NVIDIA GPU, use `benchmark/cuda` and `benchmark/cuda/efficiency.jl [heads]` instead.

- Future Work: Faster GPU backward kernels (the forward kernel already keeps each query in registers for heads of up to 32 dimensions), and testing on AMD, Intel and Apple GPUs, which KernelAbstractions also supports.

Forward pass on an NVIDIA GeForce RTX 5080 (batch 4, 64 embedding dimensions), in milliseconds:

| Tokens | Standard | Prime | Square | Mian-Chowla |
| :--- | ---: | ---: | ---: | ---: |
| 4,096 (1 head) | 2.6 | 9.0 | 1.1 | 0.9 |
| 16,384 (1 head) | 40.0 | 32.3 | 2.5 | 1.8 |
| 32,768 (1 head) | out of memory | 91.9 | 8.5 | 6.4 |
| 4,096 (4 heads) | 8.7 | 0.75 | 0.24 | 0.20 |
| 16,384 (4 heads) | out of memory | 4.5 | 1.0 | 0.75 |

At 16,384 tokens with 1 head, the forward pass of standard attention allocates 13 GB of GPU memory and the sparse layers 144 MB.