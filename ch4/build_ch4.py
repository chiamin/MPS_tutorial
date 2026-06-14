"""Builds ch4_CanonicalForm.ipynb (Julia version).

Run:  python build_ch4.py
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s):  cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ---------------------------------------------------------------------------
md(r"""
# Chapter 4 — Canonical form

In Chapter 3 we built an MPS by sweeping SVDs across a tensor. The MPS tensors we got are
**not unique** — the same state can be written with many different sets of tensors. This
chapter is about choosing a *good* set: the **canonical form**, which makes norms,
expectation values, and truncation both cheap and numerically stable. Almost every MPS
algorithm (DMRG, TEBD, …) keeps the state in canonical form.

**Learning goals**

- Understand the **gauge freedom** of an MPS: inserting $G G^{-1}$ on a bond changes the
  tensors but not the state.
- Know **left- and right-orthogonal** tensors and the **canonical form**.
- Bring an arbitrary MPS to canonical form and **move the orthogonality center**.
- Compute the **norm** and **inner product**, and see why in canonical form the norm is just
  the norm of the center tensor.
""")

md(r"""
We represent an MPS the same way as in Chapter 3: a plain list of rank-3 tensors
`Vector{Array{T,3}}`, each with legs `(left_bond, physical, right_bond)`. We carry over
`svd_split` from Chapter 3 and add a few small helpers — a random MPS, the inner product and
norm, and the canonical-form routines — which we build up over this chapter.
""")

code(r"""
using LinearAlgebra
using TensorOperations     # @tensor

# --- svd_split (from Chapter 3): SVD-split a tensor across its first n_row_legs legs ---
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

# --- a random MPS as a list of (l, i, r) tensors, with dummy end bonds = 1 ---
function random_mps(::Type{T}, N::Int, d::Int, D::Int) where {T}
    bd = N == 1 ? [1, 1] : [1; fill(D, N - 1); 1]
    return [randn(T, bd[k], d, bd[k+1]) for k in 1:N]
end

bond_dims(mps) = [size(mps[1], 1); [size(A, 3) for A in mps]]

# --- inner product <bra|ket> (bra is conjugated), and the norm ---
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
""")

# ---------------------------------------------------------------------------
md(r"""
# 1. Gauge degree of freedom

The tensors of an MPS are not uniquely defined. On any bond we can insert an invertible
matrix $G$ together with its inverse $G^{-1}$, and absorb $G$ into the tensor on the left and
$G^{-1}$ into the tensor on the right:
$$\tilde A \equiv A\,G, \qquad \tilde A' \equiv G^{-1} A'.$$
Because $G G^{-1} = I$, contracting the bond gives back exactly the same overall tensor — the
state is unchanged. This redundancy is the **gauge degree of freedom** of an MPS.

<img src="./imag/gauge.png" width="620" style="display:block; margin-left:0;">

> The term *gauge degree of freedom* is borrowed from physics, where it means any
> **redundant** description of the same physical system.
""")

md(r"""
Let us check the gauge freedom directly: insert $G G^{-1}$ on the bond between two tensors
and confirm the contracted result is unchanged.
""")

code(r"""
d, D = 2, 3
A  = randn(2, d, D)        # (left, physical, right)
Ap = randn(D, d, 2)        # (left, physical, right)

# A random invertible gauge on the shared bond (dimension D)
G    = randn(D, D)
Ginv = inv(G)

# Absorb G into A (right bond) and G^{-1} into A' (left bond)
@tensor At[l, i, r]  := A[l, i, x]  * G[x, r]
@tensor Apt[l, i, r] := Ginv[l, x] * Ap[x, i, r]

# Contract the bond, both before and after the gauge insertion
@tensor before[l, i, j, r] := A[l, i, x]  * Ap[x, j, r]
@tensor after[l, i, j, r]  := At[l, i, x] * Apt[x, j, r]

println("gauge leaves the overall tensor unchanged: ", isapprox(before, after))
""")

# ---------------------------------------------------------------------------
md(r"""
# 2. Left- and right-orthogonal tensors

Among all gauges, some are special. Recall (Chapter 2) that the SVD produces **isometries**:
if we merge two MPS tensors and split them again with an SVD, the factors $U$ and $V^\dagger$
satisfy

$$U^\dagger U = I, \qquad V V^\dagger = I.$$

A tensor that satisfies $U^\dagger U = I$ (contracting its left bond and physical index
against its own conjugate gives the identity) is called **left-orthogonal**. A tensor with
$V V^\dagger = I$ (contracting the right bond and physical index) is **right-orthogonal**.

<img src="./imag/ortho.png" width="440" style="display:block; margin-left:0;">

We draw a left-orthogonal tensor as a **left-pointing triangle** $\triangleleft$ and a
right-orthogonal tensor as a **right-pointing triangle** $\triangleright$.
""")

md(r"""
For a 3-leg MPS tensor `A` of shape `(l, i, r)`:

- **left-orthogonal** means `sum over (l, i) of conj(A) * A = I` on the right bond — i.e.
  reshaping `A` to a matrix `(l*i, r)` gives a matrix `M` with $M^\dagger M = I$;
- **right-orthogonal** means reshaping to `(l, i*r)` gives `M` with $M M^\dagger = I$.
""")

code(r"""
# Build a left-orthogonal tensor from a QR factorization, then verify M^dag M = I.
l, i, r = 2, 2, 3
B = randn(l * i, r)
Q = Matrix(qr(B).Q)               # Q has orthonormal columns: Q^dag Q = I
A = reshape(Q, l, i, size(Q, 2))  # back to (l, i, r)

@tensor LtL[a, b] := conj(A)[l, i, a] * A[l, i, b]   # contract left bond + physical
println("left-orthogonal (U^dag U = I): ", isapprox(LtL, I))
""")

# ---------------------------------------------------------------------------
md(r"""
# 3. Getting orthogonal tensors: QR and SVD

Where do orthogonal tensors come from? Two standard matrix factorizations construct them as
a structural property of their output — and both are exactly the tools we already met:

- **QR** factorizes a matrix as $A = Q R$, where $Q$ has **orthonormal columns** by
  construction ($Q^\dagger Q = I$) and $R$ is upper-triangular. Treating an MPS tensor as a
  matrix `(l*i, r)`, its $Q$ part is a **left-orthogonal** tensor. QR does no truncation — it
  re-gauges the tensor exactly.
- **SVD** factorizes $A = U S V^\dagger$ (Chapter 2), where $U$ and $V^\dagger$ are
  isometries: $U^\dagger U = I$ (so $U$ is **left-orthogonal**) and $V V^\dagger = I$ (so
  $V^\dagger$ is **right-orthogonal**). Beyond orthogonality, the SVD also yields the
  singular values $S$, which quantify each bond's weight and so let us **truncate** in a
  controlled way.

<img src="./imag/qr_svd.png" width="600" style="display:block; margin-left:0;">

To make a tensor left-orthogonal we keep its $Q$ (or $U$) and push the remainder ($R$, or
$S V^\dagger$) into the neighbour — exactly the `svd_split` move from Chapter 3. Sweeping
this across the whole MPS is how we reach the canonical form below.

> **On cost.** These factorizations are not cheap afterthoughts — they are the **dominant
> computational cost** of MPS algorithms. For a tensor of bond dimension $D$ and physical
> dimension $d$, one QR or SVD of the $(D d \times D)$ matrix costs
> $O(D^3 d)$ operations, and methods like DMRG and TEBD perform one such factorization at
> every bond of every sweep. The $D^3$ scaling is precisely why controlling the bond
> dimension $D$ by truncation (Chapter 3) is so important.
""")

md(r"""
Let us confirm both factorizations give orthogonal tensors. Take a single MPS tensor `A` of
shape `(l, i, r)`, reshape to a matrix with row index `(l, i)`, and factorize.
""")

code(r"""
A = randn(2, 2, 3)                 # an MPS tensor (l, i, r)
l, i, r = size(A)
M = reshape(A, l * i, r)           # row = (l, i), column = r

# QR: Q is left-orthogonal
Q = Matrix(qr(M).Q)
println("QR:  Q^dag Q = I            : ", isapprox(Q' * Q, I))

# SVD: U is left-orthogonal, V^dagger is right-orthogonal
F = svd(M)
println("SVD: U^dag U = I            : ", isapprox(F.U' * F.U, I))
println("SVD: V V^dag = I            : ", isapprox(F.Vt * F.Vt', I))
""")

# ---------------------------------------------------------------------------
md(r"""
# 4. Canonical form

An MPS is in **mixed canonical form** when every tensor except one is left- or
right-orthogonal: everything to the **left** of a chosen site is left-orthogonal, everything
to the **right** is right-orthogonal. The one special tensor is the **orthogonality
center**.

<img src="./imag/canonical.png" width="560" style="display:block; margin-left:0;">

- center at the **first** site → all others right-orthogonal → **right canonical form**;
- center at the **last** site → all others left-orthogonal → **left canonical form**.

**How to canonicalize.** Apply the QR/SVD step from the previous section site by site:
replace each tensor by its orthogonal part ($Q$ or $U$) and push the remainder into the
neighbour. After a full left-to-right sweep, every tensor but the last is left-orthogonal —
the MPS is in left canonical form. (Sweeping the other way gives right canonical form.)

<img src="./imag/qr_sweep.png" width="560" style="display:block; margin-left:0;">
""")

md(r"""
Let us implement this. Since our MPS is just a list of tensors, we track the orthogonality
center as an integer (the site index). `orthogonalize_MPS!` brings the MPS to right canonical
form (center at site 1) by a right-to-left sweep, and `move_center!` shifts the center one
site at a time. Both use `svd_split` with no truncation, so the represented state is
preserved exactly. `check_canonical` verifies the orthogonality of every non-center tensor.
""")

code(r"""
# Bring an MPS to canonical form with the center at site 1 (right canonical form).
# Returns the center index. Modifies `mps` in place.
function orthogonalize_MPS!(mps)
    N = length(mps)
    for s in N:-1:2
        # make site s right-orthogonal: SVD with row=(left), absorb S into U on the left,
        # push that remainder into the left neighbour.
        US, Vt, _ = svd_split(mps[s], 1; absorb="left")   # US:(l,D)  Vt:(D,i,r)
        @tensor left_new[l, i, x] := mps[s-1][l, i, y] * US[y, x]
        mps[s] = Vt
        mps[s-1] = left_new
    end
    return 1
end

# Move the orthogonality center from `oc` to `oc_new`, one site at a time.
function move_center!(mps, oc, oc_new)
    while oc < oc_new                                      # move right
        U, Vt, _ = svd_split(mps[oc], 2; absorb="right")  # U:(l,i,D)  Vt:(D,r)
        @tensor right_new[x, i, r] := Vt[x, y] * mps[oc+1][y, i, r]
        mps[oc] = U; mps[oc+1] = right_new; oc += 1
    end
    while oc > oc_new                                      # move left
        US, Vt, _ = svd_split(mps[oc], 1; absorb="left")
        @tensor left_new[l, i, x] := mps[oc-1][l, i, y] * US[y, x]
        mps[oc] = Vt; mps[oc-1] = left_new; oc -= 1
    end
    return oc
end

# Verify orthogonality: sites left of oc are left-orthogonal, right of oc right-orthogonal.
function check_canonical(mps, oc)
    for i in 1:oc-1
        A = mps[i]; M = reshape(A, size(A,1)*size(A,2), size(A,3))
        @assert isapprox(M'M, I; atol=1e-10) "site $i is not left-orthogonal"
    end
    for i in length(mps):-1:oc+1
        A = mps[i]; M = reshape(A, size(A,1), size(A,2)*size(A,3))
        @assert isapprox(M*M', I; atol=1e-10) "site $i is not right-orthogonal"
    end
    return true
end
""")

code(r"""
# A random (non-canonical) MPS, then canonicalize and inspect.
psi = random_mps(Float64, 6, 2, 4)

oc = orthogonalize_MPS!(psi)                   # -> right canonical form, center at site 1
println("center after orthogonalize: ", oc)
check_canonical(psi, oc)                        # asserts if any tensor is not orthogonal
println("all non-center tensors are orthogonal ✓")

oc = move_center!(psi, oc, 4)
println("center after move to site 4: ", oc)
check_canonical(psi, oc)
println("still canonical after moving the center ✓")
""")

# ---------------------------------------------------------------------------
md(r"""
# 5. Normalization

The **inner product** $\langle\psi|\phi\rangle$ contracts the bra (the conjugated MPS) with
the ket, site by site. Setting $\phi = \psi$ gives $\langle\psi|\psi\rangle$ — the sum of the
squared amplitudes. The **norm** is $\sqrt{\langle\psi|\psi\rangle}$, and an MPS is
**normalized** when its norm is 1.

<img src="./imag/norm.png" width="420" style="display:block; margin-left:0;">

To normalize, multiply the MPS by $1/\sqrt{\langle\psi|\psi\rangle}$. A constant can be
absorbed into *any* one tensor, but to **preserve the canonical form** we put it on the
orthogonality center.

**The payoff of canonical form.** If every other tensor is orthogonal, contracting the inner
product collapses the whole left part to the identity up to the center — so
$$\langle\psi|\psi\rangle = \lVert A_{\text{center}}\rVert^2,$$
the squared Frobenius norm of just the center tensor. Normalizing is then a one-tensor
rescale: divide the center tensor by the norm.
""")

code(r"""
# Normalize by rescaling the center tensor only (preserves the canonical form).
function normalize_center!(mps, oc)
    mps[oc] ./= mps_norm(mps)
    return oc
end

psi = random_mps(Float64, 6, 2, 4)
oc  = orthogonalize_MPS!(psi)       # canonical, center at site 1

# In canonical form, <psi|psi> equals the squared norm of the center tensor.
println("⟨ψ|ψ⟩                = ", round(real(inner(psi, psi)); digits=8))
println("‖A_center‖²          = ", round(sum(abs2, psi[oc]); digits=8))

normalize_center!(psi, oc)          # rescales the center tensor only
println("norm after normalize = ", round(mps_norm(psi); digits=12))
""")

# ---------------------------------------------------------------------------
md(r"""
## <span style="color:green">Example</span>: canonicalize, normalize, and move the center

Putting it together, following the standard recipe:

1. build a random 10-site MPS with bond dimension 2,
2. orthogonalize and normalize it (right canonical form, norm 1),
3. move the orthogonality center to site 5 in a copy `psi2`,
4. check that `psi2` is still normalized and that $\langle\psi|\psi_2\rangle = 1$ (moving the
   center does not change the state).
""")

code(r"""
psi = random_mps(Float64, 10, 2, 2)
oc  = orthogonalize_MPS!(psi)
normalize_center!(psi, oc)
println("psi:  center = ", oc, ", norm = ", round(mps_norm(psi); digits=12))
println("bond dimensions: ", bond_dims(psi))

psi2 = deepcopy(psi)
oc2  = move_center!(psi2, oc, 5)
println("psi2: center = ", oc2, ", norm = ", round(mps_norm(psi2); digits=12))

# Moving the center is a gauge change: the state is identical, so <psi|psi2> = 1.
println("⟨ψ|ψ₂⟩ = ", round(inner(psi, psi2); digits=12))
""")

md(r"""
Both norms are 1 and $\langle\psi|\psi_2\rangle = 1$: the two MPS have *different tensors*
(the center sits at a different site) but represent the **same normalized state**. That is
the gauge freedom of the canonical form at work — and exactly the property algorithms like
DMRG rely on to sweep back and forth efficiently.
""")

# ---------------------------------------------------------------------------
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"name": "julia-1.12-mps-tutorial",
                   "display_name": "Julia 1.12 (MPS Tutorial)", "language": "julia"},
    "language_info": {"name": "julia", "file_extension": ".jl", "mimetype": "application/julia"},
}
with open("ch4_CanonicalForm.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote ch4_CanonicalForm.ipynb with", len(cells), "cells")
