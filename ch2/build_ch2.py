"""Builds ch2_TensorDecompositions.ipynb (Julia version).

Run:  python build_ch2.py
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s):  cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ---------------------------------------------------------------------------
md(r"""
# Chapter 2 — Tensor decompositions

Matrix decompositions are the **engine** of everything that follows: the singular value
decomposition (SVD) is what builds an MPS, compresses it, and keeps it in canonical form.
This chapter introduces the two decompositions we will use — eigendecomposition and SVD —
as plain operations on matrices.

**Learning goals**

- Know the basic matrix operations: transpose, complex conjugate, Hermitian conjugate.
- Use the eigendecomposition of a Hermitian matrix ($A=U\Lambda U^\dagger$).
- Use the SVD of a general matrix ($A=USV^\dagger$) and understand **isometries**.
- See how the SVD gives the best low-rank **approximation** of a matrix, and quantify the
  **truncation error**.
""")

md(r"""
# 1. Basic matrix operations

A few operations we will use constantly.

- **Transpose**: $(A^T)_{ij} = A_{ji}$.
- **Complex conjugate**: $(A^*)_{ij} = A_{ij}^*$ — conjugate every element.
- **Hermitian conjugate (dagger)**: $A^\dagger \equiv (A^*)^T$.

A matrix satisfying $A^\dagger = A$ is called **Hermitian**. (A Hermitian matrix must be
square.) In Julia, `transpose(A)` is the (plain) transpose, `conj(A)` the complex
conjugate, and `A'` (adjoint) is the Hermitian conjugate $A^\dagger$.

> **Careful:** for a complex matrix `A'` is the *conjugate* transpose, not just the
> transpose. Use `transpose(A)` if you want the plain transpose without conjugation.
""")

code(r"""
using LinearAlgebra

A = [1+1im  2+0im;
     0-3im  4+2im]

println("A =\n", A)
println("\ntranspose(A) =\n", transpose(A))
println("\nconj(A) =\n", conj(A))
println("\nHermitian conjugate A' =\n", A')
""")

md(r"""
# 2. Eigenvalue decomposition

We focus on the eigendecomposition of a **Hermitian** matrix.

- It factorizes a Hermitian matrix as a product of three matrices,
  $$A = U\Lambda U^\dagger.$$
- $\Lambda$ is **diagonal**; its entries are the **eigenvalues**. For a Hermitian matrix
  the eigenvalues are always **real**.
- $U$ is **unitary**: $U^\dagger U = U U^\dagger = I$. Each column of $U$ is an
  **eigenvector**.

In Julia, wrap the matrix in `Hermitian(A)` and call `eigen`. This guarantees real
eigenvalues (sorted ascending) and a unitary eigenvector matrix.
""")

md(r"""
## <span style="color:green">Example</span>: eigendecomposition of a Hermitian matrix

Build a Hermitian matrix as $A = M + M^\dagger$ from a random $M$, decompose it, and
verify the defining properties.
""")

code(r"""
# Build a Hermitian matrix from a random complex matrix
M = rand(3, 3) + im * rand(3, 3)
A = M + M'                       # A = M + M^dagger is Hermitian

# Eigendecomposition (Hermitian: real eigenvalues, unitary U)
F = eigen(Hermitian(A))
evals = F.values                 # real, ascending
U     = F.vectors
Lambda = Diagonal(evals)

# 1. Check that U Lambda U^dagger = A
println("reconstruction matches A : ", isapprox(U * Lambda * U', A))

# 2. Eigenvalues are real
println("eigenvalues are real     : ", all(iszero, imag.(evals)))
println("eigenvalues = ", evals)

# 3. U is unitary: U^dagger U = U U^dagger = I
println("U^dagger U = I           : ", isapprox(U' * U, I))
println("U U^dagger = I           : ", isapprox(U * U', I))
""")

md(r"""
> **Note.** $U^\dagger U = I$ means the eigenvectors (the columns of $U$) are mutually
> **orthogonal** and **normalized**: two vectors $\vec v, \vec w$ are orthogonal if
> $\vec v \cdot \vec w = 0$, and a vector is normalized if $\vec v \cdot \vec v = 1$.
>
> (Above, `I` is Julia's built-in identity operator from `LinearAlgebra`; `isapprox(X, I)`
> checks that `X` equals the identity matrix of the right size.)
""")

md(r"""
# 3. Singular Value Decomposition (SVD)

The SVD applies to a **general** $m\times n$ matrix (it need not be square or Hermitian).

- It factorizes $$A = U S V^\dagger.$$
- $S$ is diagonal; its entries are the **singular values** $\xi_i$, which are
  **non-negative real** numbers. It is $k\times k$ with $k=\min\{m,n\}$, so there are at
  most $k$ non-zero singular values.
- $\sum_i \xi_i^2 = \lVert A\rVert^2$ (the squared Frobenius norm).
- $U$ is $m\times k$ and $V^\dagger$ is $k\times n$. Both $U$ and $V$ are **isometries**:
  $U^\dagger U = V^\dagger V = I$. In general, though, $U U^\dagger \neq I$ and
  $V V^\dagger \neq I$.
- Each column of $U$ ($V$) is a left (right) **singular vector**.

> **Isometry vs unitary.** An isometry preserves norms but need not be square. If $U$ (or
> $V$) happens to be square, then it is also **unitary**.

In Julia, `svd(A)` returns an object `F` with `F.U`, `F.S` (a **vector** of singular
values, in **descending** order), and `F.Vt` (which is already $V^\dagger$). By default it
returns the thin SVD ($k=\min\{m,n\}$), which is what we want.
""")

md(r"""
## <span style="color:green">Example</span>: SVD of a rectangular matrix

Decompose a $3\times 2$ (tall) matrix and verify the SVD properties. Because the matrix is
tall, $U$ is $3\times 2$ — **not square** — so it lets us see directly that an isometry is
generally *not* unitary: $U^\dagger U = I$ holds, but $U U^\dagger \neq I$.
""")

code(r"""
A = [1.0  6.0;
     6.0  2.0;
     5.0  4.0]            # a 3x2 (tall) matrix

F = svd(A)
U, S, Vt = F.U, F.S, F.Vt
println("sizes:  U ", size(U), "  S ", size(S), "  Vt ", size(Vt))
println("singular values S = ", S)

# 1. Check that U S V^dagger = A   (S is a vector -> Diagonal)
println("reconstruction matches A      : ", isapprox(U * Diagonal(S) * Vt, A))

# 2. Singular values are real and non-negative
println("singular values >= 0          : ", all(S .>= 0))

# 3. U and V are isometries: U^dagger U = V^dagger V = I
k = length(S)
println("U^dagger U = I  (2x2)         : ", isapprox(U' * U, I))
println("V^dagger V = I  (2x2)         : ", isapprox(Vt * Vt', I))

# 4. But U is 3x2 (not square), so U U^dagger != I: an isometry is not unitary
println("U U^dagger = I  (3x3)         : ", isapprox(U * U', I))
""")

md(r"""
# 4. Approximating a matrix by SVD

Because the singular values are non-negative and ordered, the SVD gives a natural way to
**compress** a matrix: keep the largest singular values and discard the small ones. This
throws away the subspace spanned by the least important singular vectors.

In fact, keeping the largest $r$ singular values gives the **best** rank-$r$ approximation
of $A$ in the Frobenius norm — no other rank-$r$ matrix is closer to $A$. The magnitude of
a singular value measures how much that component contributes, so discarding the small ones
is a controlled, lossy approximation. We measure the cost by the **truncation error** — the
sum of the discarded $\lambda_i \equiv \xi_i^2$:
$$\varepsilon = \sum_{i\,\text{discarded}} \lambda_i .$$

This idea — truncate the small singular values, track the truncation error — is exactly
how we will control the bond dimension of an MPS in later chapters.
""")

md(r"""
## <span style="color:green">Example</span>: a truncated-SVD helper

We package SVD + truncation into a reusable function `SVD_truncate(M, maxdim, cutoff)`
that:

1. performs the SVD $M = USV^\dagger$,
2. computes $\lambda_i = \xi_i^2$ and **normalizes** them, $\lambda_i \to \lambda_i / \sum_j \lambda_j$,
3. keeps the states whose normalized $\lambda_i > $ `cutoff`, and at most `maxdim` of them
   (always keeping at least one),
4. defines the **truncation error** as the sum of the discarded (un-normalized) $\lambda_i$,
5. returns the truncated $\tilde U, \tilde S, \tilde V^\dagger$ and that error.

We will reuse this exact function in later chapters. (Using the *normalized* weights for the
cutoff makes the threshold scale-independent: a `cutoff` of `1e-10` means "drop anything
carrying less than $10^{-10}$ of the total weight", regardless of how `M` is scaled.)
""")

code(r"""
function SVD_truncate(M; maxdim::Int = typemax(Int), cutoff::Real = 0.0,
                      normalize::Bool = false)
    F = svd(M)                       # F.S is descending
    U, S, Vt = F.U, F.S, F.Vt

    lambda = S .^ 2                  # lambda_i = xi_i^2
    total  = sum(lambda)
    p = lambda ./ total             # normalized weights, sum to 1

    # Keep at most maxdim, then drop the tail whose normalized weight < cutoff
    # (always keep at least one singular value). D is the kept bond dimension.
    D = min(length(S), maxdim)
    while D > 1 && p[D] < cutoff
        D -= 1
    end

    terr = sum(@view lambda[D+1:end])            # truncation error = discarded lambda

    Ut, St, Vtt = U[:, 1:D], S[1:D], Vt[1:D, :]

    if normalize                                  # rescale kept S to preserve total weight
        St = St .* sqrt(total / sum(@view lambda[1:D]))
    end
    return Ut, St, Vtt, terr
end

# quick smoke test
U, S, Vt, terr = SVD_truncate(rand(6, 4); maxdim = 2)
println("kept ", length(S), " singular values, truncation error = ", round(terr; sigdigits=4))
""")

md(r"""
## <span style="color:green">Example</span>: truncation error matches the reconstruction error

For a random matrix, truncate to a range of `maxdim` values and compare two quantities:

- the actual reconstruction error $\lVert A - \tilde A\rVert^2$, and
- the truncation error $\varepsilon$ returned by `SVD_truncate`.

They should coincide — confirming that the discarded squared singular values *are* exactly
the squared error introduced by the truncation.
""")

code(r"""
using Plots

A = rand(100, 100)
A ./= norm(A)                    # normalize so the errors are O(1)

maxdims = 20:99
errs   = Float64[]
terrs  = Float64[]
for md in maxdims
    U, S, Vt, terr = SVD_truncate(A; maxdim = md)
    push!(terrs, terr)
    A_trun = U * Diagonal(S) * Vt            # reconstruct the truncated matrix
    push!(errs, norm(A - A_trun)^2)          # the true squared error
end

plot(maxdims, errs;  label = "reconstruction error  ||A - A_trun||^2",
     xlabel = "maxdim (max kept dimension)", ylabel = "error", lw = 2)
plot!(maxdims, terrs; label = "truncation error  (sum of discarded lambda)",
      ls = :dash, lw = 2)
""")

md(r"""
The two curves lie on top of each other: the truncation error we compute from the
discarded singular values *is* the squared reconstruction error. This is why tracking the
truncation error is enough to control the accuracy of an MPS approximation.
""")

# ---------------------------------------------------------------------------
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"name": "julia-1.12-mps-tutorial",
                   "display_name": "Julia 1.12 (MPS Tutorial)", "language": "julia"},
    "language_info": {"name": "julia", "file_extension": ".jl", "mimetype": "application/julia"},
}
with open("ch2_TensorDecompositions.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote ch2_TensorDecompositions.ipynb with", len(cells), "cells")
