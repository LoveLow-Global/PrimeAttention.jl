# KernelAbstractions kernels for `sparse_attention` on GPUs, also used by its `rrule`.
#
# The arrays are token-major: `qkv` is `(seq_len, 3 * dims, batch)` and the output is
# `(seq_len, dims, batch)`. One work-item handles one (token, head, batch) triple. The attention
# pattern only depends on the distance between tokens, so neighbouring work-items read
# neighbouring memory. Head `h` uses columns `q0 .+ (1:d_head)` for queries, `k0 .+ (1:d_head)`
# for keys and `v0 .+ (1:d_head)` for values.

# Scaled dot product of query `i` and key `j`
@inline function _score(qkv, i, j, b, q0, k0, d_head, scale)
    s = zero(scale)
    @inbounds for d in 1:d_head
        s += qkv[i, q0 + d, b] * qkv[j, k0 + d, b]
    end
    return s * scale
end

# Online softmax: fold key `j` into query `i`'s running maximum `m`, normaliser `Z` and
# unnormalised output, without branching so that the work-items of a warp stay in step
@inline function _attend!(y, qkv, i, j, b, q0, k0, v0, d_head, scale, m, Z)
    s = _score(qkv, i, j, b, q0, k0, d_head, scale)
    m_new = max(m, s)
    r = exp(m - m_new) # rescales the earlier keys; zero for the first key, where m = -Inf
    w = exp(s - m_new)
    @inbounds for d in 1:d_head
        y[i, q0 + d, b] = y[i, q0 + d, b] * r + w * qkv[j, v0 + d, b]
    end
    return m_new, Z * r + w
end

# Attention probability `p` of query `i` on key `j`, and the gradient `ds` of its scaled score
@inline function _dscore(dy, qkv, i, j, b, q0, k0, v0, d_head, scale, lse_i, D_i)
    p = exp(_score(qkv, i, j, b, q0, k0, d_head, scale) - lse_i)
    dp = zero(p)
    @inbounds for d in 1:d_head
        dp += dy[i, q0 + d, b] * qkv[j, v0 + d, b]
    end
    return p, p * (dp - D_i) * scale
end

# Heads of up to this size use `sparse_attention_forward_registers_kernel!`, which keeps the
# query and its output in registers; larger heads would need too many registers per work-item
const MAX_REGISTER_HEAD = 32

@inline _val(::Val{N}) where {N} = N

# As `_attend!`, with the query `q` and the unnormalised output `acc` held in tuples
@inline function _attend(q, acc, qkv, j, b, k0, v0, dval, scale, m, Z)
    s = sum(ntuple(d -> q[d] * @inbounds(qkv[j, k0 + d, b]), dval)) * scale
    m_new = max(m, s)
    r = exp(m - m_new)
    w = exp(s - m_new)
    new_acc = ntuple(d -> acc[d] * r + w * @inbounds(qkv[j, v0 + d, b]), dval)
    return m_new, Z * r + w, new_acc
end

@inline function _store!(y, acc, i, q0, b, c, dval)
    ntuple(d -> (@inbounds y[i, q0 + d, b] = acc[d] * c; nothing), dval)
    return nothing
end

# Forward pass for heads of size `d_head = _val(dval)` up to `MAX_REGISTER_HEAD`
@kernel function sparse_attention_forward_registers_kernel!(
        y,
        lse,
        @Const(qkv),
        @Const(indices),
        window,
        global_tokens,
        dval,
        chunk,
        scale,
    )
    i, h, b = @index(Global, NTuple)
    q0 = (h - 1) * _val(dval)
    k0 = q0 + chunk
    v0 = q0 + 2 * chunk
    q = ntuple(d -> @inbounds(qkv[i, q0 + d, b]), dval)
    acc = ntuple(_ -> zero(scale), dval)
    m = oftype(scale, -Inf)
    Z = zero(scale)
    start_win = max(1, i - window)

    for g in 1:min(global_tokens, start_win - 1)
        m, Z, acc = _attend(q, acc, qkv, g, b, k0, v0, dval, scale, m, Z)
    end
    for j in start_win:i
        m, Z, acc = _attend(q, acc, qkv, j, b, k0, v0, dval, scale, m, Z)
    end
    for s in indices
        j = i - s
        j < 1 && break
        (j <= global_tokens || j >= i - window) && continue
        m, Z, acc = _attend(q, acc, qkv, j, b, k0, v0, dval, scale, m, Z)
    end

    _store!(y, acc, i, q0, b, one(Z) / Z, dval)
    @inbounds lse[i, h, b] = m + log(Z)
end

# Forward pass: writes the output `y` (zero-initialised) and the log-sum-exp `lse` of each query
@kernel function sparse_attention_forward_kernel!(
        y,
        lse,
        @Const(qkv),
        @Const(indices),
        window,
        global_tokens,
        d_head,
        chunk,
        scale,
    )
    i, h, b = @index(Global, NTuple)
    q0 = (h - 1) * d_head
    k0 = q0 + chunk
    v0 = q0 + 2 * chunk
    m = oftype(scale, -Inf)
    Z = zero(scale)
    start_win = max(1, i - window)

    # The same keys as `sparse_index_kernel!`: global tokens before the window, the window,
    # then the sparse indices outside both
    for g in 1:min(global_tokens, start_win - 1)
        m, Z = _attend!(y, qkv, i, g, b, q0, k0, v0, d_head, scale, m, Z)
    end
    for j in start_win:i
        m, Z = _attend!(y, qkv, i, j, b, q0, k0, v0, d_head, scale, m, Z)
    end
    for s in indices
        j = i - s
        j < 1 && break
        (j <= global_tokens || j >= i - window) && continue
        m, Z = _attend!(y, qkv, i, j, b, q0, k0, v0, d_head, scale, m, Z)
    end

    inv_Z = one(Z) / Z
    @inbounds for d in 1:d_head
        y[i, q0 + d, b] *= inv_Z
    end
    @inbounds lse[i, h, b] = m + log(Z)
end

# Backward pass for the queries: work-item `i` sums over the keys that query `i` attends to
@kernel function sparse_attention_dq_kernel!(
        dqkv,
        @Const(dy),
        @Const(qkv),
        @Const(lse),
        @Const(D),
        @Const(indices),
        window,
        global_tokens,
        d_head,
        chunk,
        scale,
    )
    i, h, b = @index(Global, NTuple)
    q0 = (h - 1) * d_head
    k0 = q0 + chunk
    v0 = q0 + 2 * chunk
    lse_i = @inbounds lse[i, h, b]
    D_i = @inbounds D[i, h, b]
    start_win = max(1, i - window)

    for g in 1:min(global_tokens, start_win - 1)
        _dq!(dqkv, dy, qkv, i, g, b, q0, k0, v0, d_head, scale, lse_i, D_i)
    end
    for j in start_win:i
        _dq!(dqkv, dy, qkv, i, j, b, q0, k0, v0, d_head, scale, lse_i, D_i)
    end
    for s in indices
        j = i - s
        j < 1 && break
        (j <= global_tokens || j >= i - window) && continue
        _dq!(dqkv, dy, qkv, i, j, b, q0, k0, v0, d_head, scale, lse_i, D_i)
    end
end

@inline function _dq!(dqkv, dy, qkv, i, j, b, q0, k0, v0, d_head, scale, lse_i, D_i)
    _, ds = _dscore(dy, qkv, i, j, b, q0, k0, v0, d_head, scale, lse_i, D_i)
    @inbounds for d in 1:d_head
        dqkv[i, q0 + d, b] += ds * qkv[j, k0 + d, b]
    end
    return nothing
end

# Backward pass for the keys and values of non-global tokens: work-item `j` sums over the
# queries that attend to key `j`, so no two work-items write to the same memory. The global
# tokens are handled by `sparse_attention_global_scores_kernel!` and matrix products
@kernel function sparse_attention_dkv_kernel!(
        dqkv,
        @Const(dy),
        @Const(qkv),
        @Const(lse),
        @Const(D),
        @Const(indices),
        seq_len,
        window,
        global_tokens,
        d_head,
        chunk,
        scale,
    )
    j, h, b = @index(Global, NTuple)
    if j > global_tokens
        q0 = (h - 1) * d_head
        k0 = q0 + chunk
        v0 = q0 + 2 * chunk
        # Queries with key `j` in their window, then those reaching it through a sparse index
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

@inline function _dkv!(dqkv, dy, qkv, lse, D, i, j, h, b, q0, k0, v0, d_head, scale)
    lse_i, D_i = @inbounds lse[i, h, b], D[i, h, b]
    p, ds = _dscore(dy, qkv, i, j, b, q0, k0, v0, d_head, scale, lse_i, D_i)
    @inbounds for d in 1:d_head
        dqkv[j, k0 + d, b] += ds * qkv[i, q0 + d, b]
        dqkv[j, v0 + d, b] += p * dy[i, q0 + d, b]
    end
    return nothing
end

# Probability `P` and score gradient `DS` of every query on each global token `g`, which every
# query from `g` on attends to; the key and value gradients of the global tokens follow from
# matrix products of these with the queries and output cotangents
@kernel function sparse_attention_global_scores_kernel!(
        P,
        DS,
        @Const(dy),
        @Const(qkv),
        @Const(lse),
        @Const(D),
        d_head,
        chunk,
        scale,
    )
    i, g, h, b = @index(Global, NTuple)
    p, ds = zero(scale), zero(scale)
    if i >= g
        q0 = (h - 1) * d_head
        lse_i, D_i = @inbounds lse[i, h, b], D[i, h, b]
        p, ds = _dscore(dy, qkv, i, g, b, q0, q0 + chunk, q0 + 2 * chunk, d_head, scale, lse_i, D_i)
    end
    @inbounds P[i, g, h, b] = p
    @inbounds DS[i, g, h, b] = ds
end

# Launch `kernel!` over `ndrange`; the CPU (POCL) backend runs asynchronously, so wait for it
# before the host reads the results
function _launch!(kernel!, backend, ndrange, args...)
    kernel!(backend)(args...; ndrange)
    backend isa KernelAbstractions.CPU && KernelAbstractions.synchronize(backend)
    return nothing
end

function _on_backend(backend, x::Vector)
    y = KernelAbstractions.allocate(backend, eltype(x), length(x))
    copyto!(y, x)
    return y
end

# Copy a cotangent, which may be lazy (e.g. a `Fill`), into a dense array on the backend of `like`
function _materialize(like, x)
    y = similar(like, eltype(like), size(x))
    y .= x
    return y
end

"""
    sparse_attention_ka(qkv, heads, indices_list, window, global_tokens)

KernelAbstractions version of [`sparse_attention`](@ref) for any backend. Returns the output and
the arrays that [`sparse_attention_ka_backward`](@ref) needs.
"""
function sparse_attention_ka(
        qkv::AbstractArray{T, 3},
        heads,
        indices_list,
        window,
        global_tokens,
    ) where {T}
    backend = get_backend(qkv)
    dims_qkv, seq_len, batch_size = size(qkv)
    chunk = div(dims_qkv, 3)
    d_head = div(chunk, heads)
    scale = T(1.0 / sqrt(d_head))

    qkv_t = permutedims(qkv, (2, 1, 3))
    indices = _on_backend(backend, indices_list)
    y_t = KernelAbstractions.zeros(backend, T, seq_len, chunk, batch_size)
    lse = KernelAbstractions.allocate(backend, T, seq_len, heads, batch_size)
    kernel!, head = if d_head <= MAX_REGISTER_HEAD
        sparse_attention_forward_registers_kernel!, Val(d_head)
    else
        sparse_attention_forward_kernel!, d_head
    end
    _launch!(
        kernel!,
        backend,
        (seq_len, heads, batch_size),
        y_t,
        lse,
        qkv_t,
        indices,
        window,
        global_tokens,
        head,
        chunk,
        scale,
    )
    return permutedims(y_t, (2, 1, 3)), (; qkv_t, y_t, lse, indices)
end

"""
    sparse_attention_ka_backward(dy, cache, heads, window, global_tokens)

Gradient of [`sparse_attention`](@ref) with respect to `qkv`, given the output cotangent `dy`
and the `cache` returned by [`sparse_attention_ka`](@ref).
"""
function sparse_attention_ka_backward(dy, cache, heads, window, global_tokens)
    (; qkv_t, y_t, lse, indices) = cache
    backend = get_backend(qkv_t)
    T = eltype(qkv_t)
    seq_len, dims_qkv, batch_size = size(qkv_t)
    chunk = div(dims_qkv, 3)
    d_head = div(chunk, heads)
    scale = T(1.0 / sqrt(d_head))

    dy_t = permutedims(_materialize(y_t, dy), (2, 1, 3))
    # D_i = dy_i ⋅ y_i, for each query and head
    D = dropdims(sum(reshape(dy_t .* y_t, seq_len, d_head, heads, batch_size); dims = 2); dims = 2)
    dqkv_t = KernelAbstractions.zeros(backend, T, seq_len, dims_qkv, batch_size)

    ndrange = (seq_len, heads, batch_size)
    _launch!(
        sparse_attention_dq_kernel!,
        backend,
        ndrange,
        dqkv_t,
        dy_t,
        qkv_t,
        lse,
        D,
        indices,
        window,
        global_tokens,
        d_head,
        chunk,
        scale,
    )
    _launch!(
        sparse_attention_dkv_kernel!,
        backend,
        ndrange,
        dqkv_t,
        dy_t,
        qkv_t,
        lse,
        D,
        indices,
        seq_len,
        window,
        global_tokens,
        d_head,
        chunk,
        scale,
    )

    n_global = min(global_tokens, seq_len)
    if n_global > 0
        P = KernelAbstractions.allocate(backend, T, seq_len, n_global, heads, batch_size)
        DS = similar(P)
        _launch!(
            sparse_attention_global_scores_kernel!,
            backend,
            size(P),
            P,
            DS,
            dy_t,
            qkv_t,
            lse,
            D,
            d_head,
            chunk,
            scale,
        )
        # dk_g = Σ_i ds_ig q_i and dv_g = Σ_i p_ig dy_i, for each head and sequence
        for b in 1:batch_size, h in 1:heads
            cols = ((h - 1) * d_head + 1):(h * d_head)
            dk = view(dqkv_t, 1:n_global, cols .+ chunk, b)
            dv = view(dqkv_t, 1:n_global, cols .+ 2 * chunk, b)
            mul!(dk, transpose(view(DS, :, :, h, b)), view(qkv_t, :, cols, b))
            mul!(dv, transpose(view(P, :, :, h, b)), view(dy_t, :, cols, b))
        end
    end
    return permutedims(dqkv_t, (2, 1, 3))
end
