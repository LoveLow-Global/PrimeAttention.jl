"""
    MAX_REGISTER_HEAD

Largest head size for which the forward pass keeps each query and its output in registers.
"""
const MAX_REGISTER_HEAD = 32

@inline _val(::Val{N}) where {N} = N

"""
    _fold_keys(f, state, i, indices, window, global_tokens)

Fold `state = f(state, j)` over the keys `j` that query `i` attends to, in the order of
[`sparse_index_kernel!`](@ref): global tokens before the window, the window, then the sparse
indices outside both. Each call of `f` is inlined, without which the kernels run several
times slower on GPUs.
"""
@inline function _fold_keys(f, state, i, indices, window, global_tokens)
    start_win = max(1, i - window)
    for g in 1:min(global_tokens, start_win - 1)
        state = @inline f(state, g)
    end
    for j in start_win:i
        state = @inline f(state, j)
    end
    for s in indices
        j = i - s
        j < 1 && break
        (j <= global_tokens || j >= start_win) && continue
        state = @inline f(state, j)
    end
    return state
end

"""
    _score(qkv, i, j, b, q0, k0, d_head, scale)

Scaled dot product of query `i` and key `j` in sequence `b`, for the head whose queries and
keys are the `d_head` columns after `q0` and `k0`.
"""
@inline function _score(qkv, i, j, b, q0, k0, d_head, scale)
    s = zero(scale)
    @inbounds for d in 1:d_head
        s += qkv[i, q0 + d, b] * qkv[j, k0 + d, b]
    end
    return s * scale
end

"""
    _attend!(y, qkv, i, j, b, q0, k0, v0, d_head, scale, (m, Z))

Online softmax step: add key `j` to the unnormalised output of query `i` in `y`, and return
the new running maximum `m` and normaliser `Z`. It does not branch, so the work-items of a
warp stay in step.
"""
@inline function _attend!(y, qkv, i, j, b, q0, k0, v0, d_head, scale, (m, Z))
    s = _score(qkv, i, j, b, q0, k0, d_head, scale)
    m_new = max(m, s)
    r, w = exp(m - m_new), exp(s - m_new)
    @inbounds for d in 1:d_head
        y[i, q0 + d, b] = y[i, q0 + d, b] * r + w * qkv[j, v0 + d, b]
    end
    return m_new, Z * r + w
end

"""
    _attend(q, qkv, j, b, k0, v0, dval, scale, (m, Z, acc))

[`_attend!`](@ref) with the query `q` and its unnormalised output `acc` held in tuples.
"""
@inline function _attend(q, qkv, j, b, k0, v0, dval, scale, (m, Z, acc))
    s = sum(ntuple(d -> q[d] * @inbounds(qkv[j, k0 + d, b]), dval)) * scale
    m_new = max(m, s)
    r, w = exp(m - m_new), exp(s - m_new)
    return m_new, Z * r + w, ntuple(d -> acc[d] * r + w * @inbounds(qkv[j, v0 + d, b]), dval)
end

"""
    _dscore(dy, qkv, i, j, b, q0, k0, v0, d_head, scale, lse_i, D_i)

Attention probability `p` of query `i` on key `j`, and the gradient `ds` of its scaled score,
given the log-sum-exp `lse_i` of query `i` and `D_i = dy_i ⋅ y_i`.
"""
@inline function _dscore(dy, qkv, i, j, b, q0, k0, v0, d_head, scale, lse_i, D_i)
    p = exp(_score(qkv, i, j, b, q0, k0, d_head, scale) - lse_i)
    dp = zero(p)
    @inbounds for d in 1:d_head
        dp += dy[i, q0 + d, b] * qkv[j, v0 + d, b]
    end
    return p, p * (dp - D_i) * scale
end

"""
    sparse_attention_forward_registers_kernel!(y, lse, qkv, indices, window, global_tokens, dval, chunk, scale)

Forward pass for heads of size `_val(dval) ≤ MAX_REGISTER_HEAD`: work-item `(i, h, b)` writes
the output `y` and log-sum-exp `lse` of query `i`, keeping the query and its output in
registers.
"""
@kernel function sparse_attention_forward_registers_kernel!(
        y, lse, @Const(qkv), @Const(indices), window, global_tokens, dval, chunk, scale,
    )
    i, h, b = @index(Global, NTuple)
    q0 = (h - 1) * _val(dval)
    k0, v0 = q0 + chunk, q0 + 2 * chunk
    q = ntuple(d -> @inbounds(qkv[i, q0 + d, b]), dval)
    init = (oftype(scale, -Inf), zero(scale), ntuple(_ -> zero(scale), dval))
    m, Z, acc = _fold_keys(init, i, indices, window, global_tokens) do state, j
        _attend(q, qkv, j, b, k0, v0, dval, scale, state)
    end
    c = inv(Z)
    ntuple(d -> (@inbounds y[i, q0 + d, b] = acc[d] * c), dval)
    @inbounds lse[i, h, b] = m + log(Z)
end

"""
    sparse_attention_forward_kernel!(y, lse, qkv, indices, window, global_tokens, d_head, chunk, scale)

Forward pass for heads of any size, as [`sparse_attention_forward_registers_kernel!`](@ref),
but accumulating the output in `y`, which must start at zero.
"""
@kernel function sparse_attention_forward_kernel!(
        y, lse, @Const(qkv), @Const(indices), window, global_tokens, d_head, chunk, scale,
    )
    i, h, b = @index(Global, NTuple)
    q0 = (h - 1) * d_head
    k0, v0 = q0 + chunk, q0 + 2 * chunk
    m, Z = _fold_keys((oftype(scale, -Inf), zero(scale)), i, indices, window, global_tokens) do state, j
        _attend!(y, qkv, i, j, b, q0, k0, v0, d_head, scale, state)
    end
    c = inv(Z)
    @inbounds for d in 1:d_head
        y[i, q0 + d, b] *= c
    end
    @inbounds lse[i, h, b] = m + log(Z)
end

"""
    sparse_attention_dq_kernel!(dqkv, dy, qkv, lse, D, indices, window, global_tokens, d_head, chunk, scale)

Query gradients: work-item `(i, h, b)` sums over the keys that query `i` attends to.
"""
@kernel function sparse_attention_dq_kernel!(
        dqkv, @Const(dy), @Const(qkv), @Const(lse), @Const(D), @Const(indices),
        window, global_tokens, d_head, chunk, scale,
    )
    i, h, b = @index(Global, NTuple)
    q0 = (h - 1) * d_head
    k0, v0 = q0 + chunk, q0 + 2 * chunk
    lse_i, D_i = @inbounds lse[i, h, b], D[i, h, b]
    _fold_keys(nothing, i, indices, window, global_tokens) do _, j
        _, ds = _dscore(dy, qkv, i, j, b, q0, k0, v0, d_head, scale, lse_i, D_i)
        @inbounds for d in 1:d_head
            dqkv[i, q0 + d, b] += ds * qkv[j, k0 + d, b]
        end
    end
end

"""
    sparse_attention_dkv_kernel!(dqkv, dy, qkv, lse, D, indices, seq_len, window, global_tokens, d_head, chunk, scale)

Key and value gradients of the non-global tokens: work-item `(j, h, b)` sums over the queries
that attend to key `j`, so that no two work-items write to the same memory.
"""
@kernel function sparse_attention_dkv_kernel!(
        dqkv, @Const(dy), @Const(qkv), @Const(lse), @Const(D), @Const(indices),
        seq_len, window, global_tokens, d_head, chunk, scale,
    )
    j, h, b = @index(Global, NTuple)
    if j > global_tokens
        q0 = (h - 1) * d_head
        k0, v0 = q0 + chunk, q0 + 2 * chunk
        for i in j:min(seq_len, j + window)
            _dkv!(dqkv, dy, qkv, lse, D, i, j, h, b, q0, k0, v0, d_head, scale)
        end
        for s in indices
            i = j + s
            i > seq_len && break
            s > window && _dkv!(dqkv, dy, qkv, lse, D, i, j, h, b, q0, k0, v0, d_head, scale)
        end
    end
end

"""
    _dkv!(dqkv, dy, qkv, lse, D, i, j, h, b, q0, k0, v0, d_head, scale)

Add the contribution of query `i` to the gradients of key and value `j`.
"""
@inline function _dkv!(dqkv, dy, qkv, lse, D, i, j, h, b, q0, k0, v0, d_head, scale)
    lse_i, D_i = @inbounds lse[i, h, b], D[i, h, b]
    p, ds = _dscore(dy, qkv, i, j, b, q0, k0, v0, d_head, scale, lse_i, D_i)
    @inbounds for d in 1:d_head
        dqkv[j, k0 + d, b] += ds * qkv[i, q0 + d, b]
        dqkv[j, v0 + d, b] += p * dy[i, q0 + d, b]
    end
    return nothing
end

"""
    sparse_attention_global_scores_kernel!(P, DS, dy, qkv, lse, D, d_head, chunk, scale)

Attention probability `P` and score gradient `DS` of each query `i` on each global token `g`
(zero for `i < g`), from which [`sparse_attention_ka_backward`](@ref) gets the key and value
gradients of the global tokens by matrix multiplication.
"""
@kernel function sparse_attention_global_scores_kernel!(
        P, DS, @Const(dy), @Const(qkv), @Const(lse), @Const(D), d_head, chunk, scale,
    )
    i, g, h, b = @index(Global, NTuple)
    p, ds = zero(scale), zero(scale)
    if i >= g
        q0 = (h - 1) * d_head
        lse_i, D_i = @inbounds lse[i, h, b], D[i, h, b]
        p, ds = _dscore(dy, qkv, i, g, b, q0, q0 + chunk, q0 + 2 * chunk, d_head, scale, lse_i, D_i)
    end
    @inbounds P[i, g, h, b], DS[i, g, h, b] = p, ds
end

"""
    _launch!(kernel!, backend, ndrange, args...)

Run `kernel!` over `ndrange`. The CPU (POCL) backend runs kernels asynchronously, so wait for
it before the host reads the results.
"""
function _launch!(kernel!, backend, ndrange, args...)
    kernel!(backend)(args...; ndrange)
    backend isa KernelAbstractions.CPU && KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    sparse_attention_ka(qkv, heads, indices_list, window, global_tokens)

KernelAbstractions version of [`sparse_attention`](@ref) for any backend. Returns the output
and the cache that [`sparse_attention_ka_backward`](@ref) needs.

The kernels use token-major copies of the arrays, such as `qkv_t` of size
`(seq_len, 3 * dims, batch)`, with one work-item per token, head and sequence, so that
neighbouring work-items read neighbouring memory.
"""
function sparse_attention_ka(qkv::AbstractArray{T, 3}, heads, indices_list, window, global_tokens) where {T}
    backend = get_backend(qkv)
    dims_qkv, seq_len, batch_size = size(qkv)
    chunk = div(dims_qkv, 3)
    d_head = div(chunk, heads)
    scale = T(1.0 / sqrt(d_head))

    qkv_t = permutedims(qkv, (2, 1, 3))
    indices = copyto!(KernelAbstractions.allocate(backend, Int, length(indices_list)), indices_list)
    y_t = KernelAbstractions.zeros(backend, T, seq_len, chunk, batch_size)
    lse = KernelAbstractions.allocate(backend, T, seq_len, heads, batch_size)
    kernel!, head = if d_head <= MAX_REGISTER_HEAD
        sparse_attention_forward_registers_kernel!, Val(d_head)
    else
        sparse_attention_forward_kernel!, d_head
    end
    _launch!(
        kernel!, backend, (seq_len, heads, batch_size),
        y_t, lse, qkv_t, indices, window, global_tokens, head, chunk, scale,
    )
    return permutedims(y_t, (2, 1, 3)), (; qkv_t, y_t, lse, indices)
end

"""
    sparse_attention_ka_backward(dy, cache, heads, window, global_tokens)

Gradient of [`sparse_attention`](@ref) with respect to `qkv`, given the output cotangent `dy`
and the `cache` from [`sparse_attention_ka`](@ref).
"""
function sparse_attention_ka_backward(dy, cache, heads, window, global_tokens)
    (; qkv_t, y_t, lse, indices) = cache
    backend = get_backend(qkv_t)
    T = eltype(qkv_t)
    seq_len, dims_qkv, batch_size = size(qkv_t)
    chunk = div(dims_qkv, 3)
    d_head = div(chunk, heads)
    scale = T(1.0 / sqrt(d_head))

    # `dy` may be lazy, such as a `Fill`, so copy it to the backend
    dy_t = permutedims(similar(y_t, size(dy)) .= dy, (2, 1, 3))
    D = dropdims(sum(reshape(dy_t .* y_t, seq_len, d_head, heads, batch_size); dims = 2); dims = 2)
    dqkv_t = KernelAbstractions.zeros(backend, T, seq_len, dims_qkv, batch_size)
    ndrange = (seq_len, heads, batch_size)
    _launch!(
        sparse_attention_dq_kernel!, backend, ndrange,
        dqkv_t, dy_t, qkv_t, lse, D, indices, window, global_tokens, d_head, chunk, scale,
    )
    _launch!(
        sparse_attention_dkv_kernel!, backend, ndrange,
        dqkv_t, dy_t, qkv_t, lse, D, indices, seq_len, window, global_tokens, d_head, chunk, scale,
    )

    G = min(global_tokens, seq_len)
    if G > 0
        P = KernelAbstractions.allocate(backend, T, seq_len, G, heads, batch_size)
        DS = similar(P)
        _launch!(
            sparse_attention_global_scores_kernel!, backend, size(P),
            P, DS, dy_t, qkv_t, lse, D, d_head, chunk, scale,
        )
        for b in 1:batch_size, h in 1:heads
            cols = ((h - 1) * d_head + 1):(h * d_head)
            mul!(view(dqkv_t, 1:G, cols .+ chunk, b), transpose(view(DS, :, :, h, b)), view(qkv_t, :, cols, b))
            mul!(view(dqkv_t, 1:G, cols .+ 2 * chunk, b), transpose(view(P, :, :, h, b)), view(dy_t, :, cols, b))
        end
    end
    return permutedims(dqkv_t, (2, 1, 3))
end
