"""
    sparse_attention(qkv, heads, indices_list, window, global_tokens)

Sparse multi-head attention for stacked queries, keys and values `qkv` of size
`(3 * dims, seq_len, batch)`; returns the attention output of size `(dims, seq_len, batch)`.

CPU arrays use [`sparse_index_kernel!`](@ref), which Enzyme differentiates directly. Other
arrays, such as `CuArray`s, use KernelAbstractions kernels. A ChainRulesCore `rrule` provides
gradients on every backend, for example for Zygote.
"""
function sparse_attention(
        qkv::AbstractArray{T, 3},
        heads::Int,
        indices_list::Vector{Int},
        window::Int,
        global_tokens::Int,
    ) where {T}
    if get_backend(qkv) isa KernelAbstractions.CPU
        return sparse_attention_cpu(qkv, heads, indices_list, window, global_tokens)
    end
    y, _ = sparse_attention_ka(qkv, heads, indices_list, window, global_tokens)
    return y
end

# Run `sparse_index_kernel!` on each head of each sequence
function sparse_attention_cpu(
        qkv::AbstractArray{T, 3},
        heads,
        indices_list,
        window,
        global_tokens,
    ) where {T}
    dims_qkv, seq_len, batch_size = size(qkv)
    chunk = div(dims_qkv, 3)
    d_head = div(chunk, heads)

    # Pre-allocate for type stability
    out_concat = similar(qkv, chunk, seq_len, batch_size)

    # Each head attends independently within its own rows of q, k and v
    for b in 1:batch_size, h in 1:heads
        rows = ((h - 1) * d_head + 1):(h * d_head)
        q_slice = view(qkv, rows, :, b)
        k_slice = view(qkv, rows .+ chunk, :, b)
        v_slice = view(qkv, rows .+ 2 * chunk, :, b)
        y_slice = view(out_concat, rows, :, b) # View into the pre-allocated output

        sparse_index_kernel!(
            y_slice,
            q_slice,
            k_slice,
            v_slice,
            indices_list,
            window,
            global_tokens,
        )
    end
    return out_concat
end

function ChainRulesCore.rrule(
        ::typeof(sparse_attention),
        qkv,
        heads,
        indices_list,
        window,
        global_tokens,
    )
    y, cache = sparse_attention_ka(qkv, heads, indices_list, window, global_tokens)
    function sparse_attention_pullback(ȳ)
        dy = unthunk(ȳ)
        dqkv = if dy isa AbstractZero
            ZeroTangent()
        else
            sparse_attention_ka_backward(dy, cache, heads, window, global_tokens)
        end
        return NoTangent(), dqkv, NoTangent(), NoTangent(), NoTangent(), NoTangent()
    end
    return y, sparse_attention_pullback
end
