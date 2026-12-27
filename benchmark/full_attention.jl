using Lux
using NNlib: scaled_dot_product_attention_with_weights

"""
    StandardFullAttention(dims::Int; heads = 1)

Baseline causal multi-head self-attention over all previous tokens: standard O(N^2)
attention with the full attention matrix, computed by NNlib's
`scaled_dot_product_attention_with_weights` on the CPU or a GPU. It has the same parameter
layout as `SparseIndexAttention`, so both can share parameters.
"""
struct StandardFullAttention{W1, W2} <: Lux.AbstractLuxContainerLayer{(:Wi, :Wo)}
    heads::Int
    Wi::W1
    Wo::W2
end

function StandardFullAttention(dims::Int; heads = 1)
    return StandardFullAttention(heads, Dense(dims => dims * 3), Dense(dims => dims))
end

function (m::StandardFullAttention)(x::AbstractArray{T, 3}, ps, st) where {T}
    qkv, st_Wi = m.Wi(x, ps.Wi, st.Wi)
    dims, seq_len, batch_size = size(x)
    q, k, v = (reshape(qkv[(i * dims + 1):((i + 1) * dims), :, :], :, m.heads, seq_len, batch_size) for i in 0:2)

    # Each token attends to itself and all earlier tokens
    y, _ = scaled_dot_product_attention_with_weights(q, k, v; is_causal = true)

    out, st_Wo = m.Wo(reshape(y, dims, seq_len, batch_size), ps.Wo, st.Wo)
    return out, (Wi = st_Wi, Wo = st_Wo)
end
