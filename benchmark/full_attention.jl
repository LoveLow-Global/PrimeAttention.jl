using Lux
using NNlib: dot_product_attention, make_causal_mask

"""
    StandardFullAttention(dims::Int; heads = 1)

Baseline causal multi-head self-attention over all previous tokens: standard O(N^2)
attention, computed by NNlib's `dot_product_attention` (batched matrix multiplication) on
the CPU or a GPU. It has the same parameter layout as `SparseIndexAttention`, so both can
share parameters.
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
    chunk = div(size(qkv, 1), 3)
    q = qkv[1:chunk, :, :]
    k = qkv[(chunk + 1):(2 * chunk), :, :]
    v = qkv[(2 * chunk + 1):end, :, :]

    # Each token attends to itself and all earlier tokens
    out_concat, _ = dot_product_attention(q, k, v; nheads = m.heads, mask = make_causal_mask(q))

    out, st_Wo = m.Wo(out_concat, ps.Wo, st.Wo)
    return out, (Wi = st_Wi, Wo = st_Wo)
end
