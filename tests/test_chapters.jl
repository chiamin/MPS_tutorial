# test_chapters.jl
#
# Standalone correctness tests for the core operations taught in each chapter.
# These are independent of the notebooks: they re-implement / re-verify the key
# claims so a broken result FAILS (via @test), rather than just printing.
#
# Run via tests/run_all.jl, or directly:
#     julia --project=. tests/test_chapters.jl
#
# Pure Julia + LinearAlgebra + TensorOperations.

using Test
using LinearAlgebra
using TensorOperations
using Random

Random.seed!(0)

# ===========================================================================
# Helpers copied from the chapters (kept in sync with the notebooks)
# ===========================================================================

# Chapter 3 — svd_split: SVD-split a tensor across its first n_row_legs legs.
function svd_split(A::AbstractArray, n_row_legs::Int;
                   maxdim::Int = typemax(Int), cutoff::Real = 0.0, absorb = "right")
    row_dims = size(A)[1:n_row_legs]; col_dims = size(A)[n_row_legs+1:end]
    F = svd(reshape(A, prod(row_dims), prod(col_dims))); s = F.S
    lambda = abs2.(s) ./ sum(abs2, s)
    D = min(length(s), maxdim)
    while D > 1 && lambda[D] < cutoff; D -= 1; end
    discarded = max(0.0, 1.0 - sum(lambda[1:D]))
    U = reshape(F.U[:, 1:D], row_dims..., D); Vt = reshape(F.Vt[1:D, :], D, col_dims...)
    sk = s[1:D]
    if absorb == "right"
        return U, Vt .* reshape(sk, D, ntuple(_ -> 1, length(col_dims))...), discarded
    elseif absorb == "left"
        return U .* reshape(sk, ntuple(_ -> 1, length(row_dims))..., D), Vt, discarded
    else
        return U, sk, Vt, discarded
    end
end

# Chapter 4 — MPS as a list of (l,i,r) tensors, plus canonical-form helpers.
function random_mps(::Type{T}, N::Int, d::Int, D::Int) where {T}
    bd = N == 1 ? [1, 1] : [1; fill(D, N - 1); 1]
    return [randn(T, bd[k], d, bd[k+1]) for k in 1:N]
end
bond_dims(mps) = [size(mps[1], 1); [size(A, 3) for A in mps]]
function inner(bra, ket)
    T = promote_type(eltype(bra[1]), eltype(ket[1]))
    env = ones(T, 1, 1)
    for k in 1:length(ket)
        K = ket[k]; B = bra[k]
        @tensor env2[dn, up] := env[x, y] * K[x, i, dn] * conj(B)[y, i, up]
        env = env2
    end
    return only(env)
end
mps_norm(mps) = sqrt(real(inner(mps, mps)))
function orthogonalize_MPS!(mps)
    for s in length(mps):-1:2
        US, Vt, _ = svd_split(mps[s], 1; absorb="left")
        @tensor left_new[l, i, x] := mps[s-1][l, i, y] * US[y, x]
        mps[s] = Vt; mps[s-1] = left_new
    end
    return 1
end
function move_center!(mps, oc, oc_new)
    while oc < oc_new
        U, Vt, _ = svd_split(mps[oc], 2; absorb="right")
        @tensor right_new[x, i, r] := Vt[x, y] * mps[oc+1][y, i, r]
        mps[oc] = U; mps[oc+1] = right_new; oc += 1
    end
    while oc > oc_new
        US, Vt, _ = svd_split(mps[oc], 1; absorb="left")
        @tensor left_new[l, i, x] := mps[oc-1][l, i, y] * US[y, x]
        mps[oc] = Vt; mps[oc-1] = left_new; oc -= 1
    end
    return oc
end
normalize_center!(mps, oc) = (mps[oc] ./= mps_norm(mps); oc)
function check_canonical(mps, oc)
    for i in 1:oc-1
        A = mps[i]; M = reshape(A, size(A,1)*size(A,2), size(A,3))
        @assert isapprox(M'M, I; atol=1e-10) "site $i not left-orthogonal"
    end
    for i in length(mps):-1:oc+1
        A = mps[i]; M = reshape(A, size(A,1), size(A,2)*size(A,3))
        @assert isapprox(M*M', I; atol=1e-10) "site $i not right-orthogonal"
    end
    return true
end

# Chapter 2 — truncated SVD helper
function SVD_truncate(M; maxdim::Int = typemax(Int), cutoff::Real = 0.0,
                      normalize::Bool = false)
    F = svd(M)
    U, S, Vt = F.U, F.S, F.Vt
    lambda = S .^ 2
    total  = sum(lambda)
    p = lambda ./ total
    D = min(length(S), maxdim)
    while D > 1 && p[D] < cutoff
        D -= 1
    end
    terr = sum(@view lambda[D+1:end])
    Ut, St, Vtt = U[:, 1:D], S[1:D], Vt[1:D, :]
    if normalize
        St = St .* sqrt(total / sum(@view lambda[1:D]))
    end
    return Ut, St, Vtt, terr
end

# Chapter 3 — tensor -> MPS (via svd_split), and MPS -> tensor
function tensor_to_MPS(T; maxdim::Int = typemax(Int), cutoff::Real = 0.0)
    d = size(T, 1)
    @assert all(==(d), size(T))
    N = ndims(T)
    M = reshape(T, 1, size(T)..., 1)              # dummy bonds at BOTH ends
    Ds = ones(Int, N + 1)
    mps = Array{eltype(T),3}[]
    discarded_tot = 0.0
    for i in 1:N-1
        A, M, disc = svd_split(M, 2; maxdim = maxdim, cutoff = cutoff, absorb = "right")
        push!(mps, A)
        Ds[i + 1] = size(A, 3)
        discarded_tot += disc
    end
    push!(mps, M)                                 # remainder is already (D, d, 1)
    return mps, Ds, discarded_tot
end

function MPS_to_tensor(mps)
    res = mps[1]
    for k in 2:length(mps)
        A = mps[k]
        sz_res = size(res); sz_A = size(A)
        rmat = reshape(res, :, sz_res[end])
        amat = reshape(A, sz_A[1], :)
        res = reshape(rmat * amat, sz_res[1:end-1]..., sz_A[2], sz_A[3])
    end
    return res
end

# ===========================================================================
# Chapter 1 — tensors, contraction, reshape, permute
# ===========================================================================
@testset "ch1" begin
    # An N-site state vector has dimension d^N.
    let d = 2
        for N in (1, 2, 3, 10)
            @test d^N == 2^N
        end
    end

    # @tensor contracting one shared index reproduces matrix multiplication.
    let A = [1 2; 3 4], B = [5 6; 7 8]
        @tensor C[i, k] := A[i, j] * B[j, k]
        @test C == A * B
    end

    # Triangle contraction T_{ikn} = sum_{jqm} A_{ijm} B_{jkq} C_{mqn}.
    let A = rand(2, 2, 2), B = rand(2, 2, 2), C = rand(2, 2, 2)
        @tensor T[i, k, n] := A[i, j, m] * B[j, k, q] * C[m, q, n]
        # brute-force reference
        ref = zeros(2, 2, 2)
        for i in 1:2, k in 1:2, n in 1:2, j in 1:2, q in 1:2, m in 1:2
            ref[i, k, n] += A[i, j, m] * B[j, k, q] * C[m, q, n]
        end
        @test size(T) == (2, 2, 2)
        @test T ≈ ref
    end

    # Reshape combines/splits indices without changing data (column-major).
    let A = [1 2; 3 4]
        V = reshape(A, 4)
        @test V == [1, 3, 2, 4]                 # column-major flatten
        @test reshape(V, 2, 2) == A
        T = rand(2, 2, 2, 2)
        M = reshape(T, 4, 4)
        @test size(M) == (4, 4)
        @test reshape(M, 2, 2, 2, 2) == T
    end

    # permutedims reorders indices; matches adjoint for a real matrix.
    let A = [1 3; 2 4]
        @test permutedims(A, (2, 1)) == transpose(A)
        X = rand(2, 3, 4)
        @test size(permutedims(X, (2, 1, 3))) == (3, 2, 4)
    end
end

# ===========================================================================
# Chapter 2 — eigendecomposition, SVD, truncation
# ===========================================================================
@testset "ch2" begin
    # Hermitian conjugate = conjugate transpose; A + A' is Hermitian.
    let M = rand(3, 3) + im * rand(3, 3)
        A = M + M'
        @test A ≈ A'
    end

    # eigh: A = U Lambda U', real eigenvalues, U unitary.
    let M = rand(3, 3) + im * rand(3, 3)
        A = M + M'
        F = eigen(Hermitian(A))
        evals, U = F.values, F.vectors
        @test all(iszero, imag.(complex(evals)))
        @test U * Diagonal(evals) * U' ≈ A
        @test U' * U ≈ I
        @test U * U' ≈ I
    end

    # SVD of a tall 3x2 matrix: A = U S Vt; U'U = I but U U' != I.
    let A = [1.0 6.0; 6.0 2.0; 5.0 4.0]
        F = svd(A); U, S, Vt = F.U, F.S, F.Vt
        @test size(U) == (3, 2) && size(Vt) == (2, 2)
        @test all(S .>= 0)
        @test U * Diagonal(S) * Vt ≈ A
        @test U' * U ≈ I                          # isometry
        @test !(U * U' ≈ I)                       # but NOT unitary
    end

    # sum of squared singular values = squared Frobenius norm.
    let A = rand(5, 7)
        S = svd(A).S
        @test sum(S .^ 2) ≈ norm(A)^2
    end

    # The truncation error equals ||A - A_trun||^2 for every maxdim.
    let A0 = rand(100, 100)
        A = A0 ./ norm(A0)
        for maxdim in 20:10:90
            U, S, Vt, terr = SVD_truncate(A; maxdim = maxdim)
            A_trun = U * Diagonal(S) * Vt
            @test norm(A - A_trun)^2 ≈ terr
        end
    end

    # Truncation keeps exactly `maxdim` states.
    let A = rand(50, 40)
        U, S, Vt, terr = SVD_truncate(A; maxdim = 10)
        @test size(U) == (50, 10) && size(S) == (10,) && size(Vt) == (10, 40)
        @test terr >= 0
    end
end

# ===========================================================================
# Chapter 3 — tensor -> MPS
# ===========================================================================
@testset "ch3" begin
    # Every MPS tensor is (left, physical, right); dummy bonds are 1 at the ends.
    let T = rand(2, 2, 2, 2)
        mps, Ds, terr = tensor_to_MPS(T)
        @test size(mps[1], 1) == 1 && size(mps[end], 3) == 1
        for A in mps
            @test ndims(A) == 3 && size(A, 2) == 2
        end
    end

    # Without truncation, contracting the MPS returns the original tensor.
    let T = rand(2, 2, 2, 2, 2)
        mps, Ds, terr = tensor_to_MPS(T)
        T_re = reshape(MPS_to_tensor(mps), size(T))
        @test T ≈ T_re
    end

    # Untruncated bond dimensions double from each edge toward the center.
    let T = rand(fill(2, 8)...)
        mps, Ds, terr = tensor_to_MPS(T)
        @test Ds == [1, 2, 4, 8, 16, 8, 4, 2, 1]
    end

    # Total truncation error ~ squared reconstruction error (within a small factor).
    let T0 = rand(fill(2, 10)...)
        T = T0 ./ norm(T0)
        mps, Ds, terr = tensor_to_MPS(T; maxdim = 16)
        T_re = reshape(MPS_to_tensor(mps), size(T))
        sq_err = norm(T - T_re)^2
        @test abs(sq_err - terr) < 0.2 * max(sq_err, terr)
    end
end

# ===========================================================================
# Chapter 4 — canonical form (self-contained, list-of-tensors MPS)
# ===========================================================================
@testset "ch4" begin
    # Gauge freedom: inserting G G^{-1} on a bond leaves the overall tensor unchanged.
    let d = 2, D = 3
        A  = randn(2, d, D); Ap = randn(D, d, 2)
        G  = randn(D, D); Ginv = inv(G)
        @tensor At[l, i, r]  := A[l, i, x] * G[x, r]
        @tensor Apt[l, i, r] := Ginv[l, x] * Ap[x, i, r]
        @tensor before[l, i, j, r] := A[l, i, x]  * Ap[x, j, r]
        @tensor after[l, i, j, r]  := At[l, i, x] * Apt[x, j, r]
        @test before ≈ after
    end

    # A left-orthogonal tensor (from QR) satisfies U^dag U = I.
    let l = 2, i = 2, r = 3
        Q = Matrix(qr(randn(l * i, r)).Q)
        A = reshape(Q, l, i, size(Q, 2))
        @tensor LtL[a, b] := conj(A)[l, i, a] * A[l, i, b]
        @test LtL ≈ I
    end

    # orthogonalize -> canonical, center at site 1; move_center keeps it canonical
    # and preserves the norm (no truncation).
    let psi = random_mps(Float64, 8, 2, 4)
        oc = orthogonalize_MPS!(psi)
        @test oc == 1
        @test check_canonical(psi, oc)               # asserts on failure
        n1 = mps_norm(psi)
        oc = move_center!(psi, oc, 5)
        @test oc == 5
        @test check_canonical(psi, oc)
        @test mps_norm(psi) ≈ n1                      # center move preserves the norm
    end

    # In canonical form, <psi|psi> equals the squared norm of the center tensor.
    let psi = random_mps(Float64, 6, 2, 4)
        oc = orthogonalize_MPS!(psi)
        @test real(inner(psi, psi)) ≈ sum(abs2, psi[oc])
        normalize_center!(psi, oc)
        @test mps_norm(psi) ≈ 1
    end

    # Moving the center is a gauge change: the state (hence <psi|psi2>) is unchanged.
    let psi = random_mps(Float64, 10, 2, 2)
        oc = orthogonalize_MPS!(psi); normalize_center!(psi, oc)
        psi2 = deepcopy(psi); oc2 = move_center!(psi2, oc, 5)
        @test mps_norm(psi2) ≈ 1
        @test inner(psi, psi2) ≈ 1
    end
end
