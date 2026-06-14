# precompile_workload.jl
#
# Exercises the operations the tutorial notebooks and tests use, so PackageCompiler traces
# and bakes them into the sysimage. Uses only the public numeric packages the tutorial needs.
#
# It is just a script: any error here aborts the build, which is what we want.

using LinearAlgebra
using TensorOperations
using Random

Random.seed!(0)

# --- tensor contractions (@tensor), reshape, permute (Chapters 1, 3, 4) ---
let
    A = rand(2, 2); B = rand(2, 2)
    @tensor C[i, k] := A[i, j] * B[j, k]
    A3 = rand(2, 2, 2); B3 = rand(2, 2, 2); D3 = rand(2, 2, 2)
    @tensor T[i, k, n] := A3[i, j, m] * B3[j, k, q] * D3[m, q, n]
    reshape(A3, 4, 2); permutedims(A3, (2, 1, 3))

    # an MPS-style contraction (env update) over rank-3 tensors
    env = ones(1, 1); K = rand(1, 2, 3)
    @tensor e2[dn, up] := env[x, y] * K[x, i, dn] * conj(K)[y, i, up]

    # The exact @tensor index patterns the canonical-form / MPS code uses (Chapters 4, 5):
    # each distinct pattern + eltype is JIT-compiled on first use, so trace them all here.
    R = rand(2, 2, 3); G = rand(3, 3); Gi = rand(3, 3)
    L = rand(3, 2, 2); X = rand(3, 3)
    @tensor left_new[l, i, x]  := R[l, i, y] * X[y, x]          # absorb matrix on the right bond
    @tensor right_new[x, i, r] := X[x, y] * L[y, i, r]          # absorb matrix on the left bond
    @tensor At[l, i, r]        := R[l, i, x] * G[x, r]          # gauge on the right
    @tensor Apt[l, i, r]       := Gi[l, x] * L[x, i, r]         # gauge on the left
    @tensor before[l, i, j, r] := R[l, i, x] * L[x, j, r]       # two rank-3 -> rank-4
    @tensor LtL[a, b]          := conj(R)[l, i, a] * R[l, i, b]  # left-orthonormality check
end

# --- SVD / QR / eigen, real and complex (Chapters 2, 3, 4) ---
let
    M = rand(6, 4)
    svd(M); qr(M)
    H = M * M'; eigen(Hermitian(H))
    Mc = rand(ComplexF64, 4, 4)
    svd(Mc); qr(Mc); eigen(Hermitian(Mc + Mc'))
end

# --- KrylovKit: eigsolve / exponentiate, used in the later DMRG / TDVP chapters ---
try
    @eval using KrylovKit
    A = rand(20, 20); A = A + A'                       # symmetric
    eigsolve(x -> A * x, rand(20), 1, :SR; ishermitian = true)
    exponentiate(x -> A * x, -0.1, rand(20); ishermitian = true)
catch err
    @info "KrylovKit not in this build; skipping eigsolve workload" err
end

# --- Plots: the truncation-error curves (Chapters 2, 3), if Plots is being baked ---
try
    @eval using Plots
    p = plot(1:10, rand(10); yscale = :log10, label = "demo", marker = :circle, ms = 3)
    plot!(p, 1:10, rand(10); ls = :dash, label = "demo2")
catch err
    @info "Plots not in this build; skipping plot workload" err
end

@info "precompile workload finished"
