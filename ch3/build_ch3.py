"""Builds ch3_TensorToMPS.ipynb (Julia version).

Run:  python build_ch3.py
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s):  cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ---------------------------------------------------------------------------
md(r"""
# Chapter 3 — Decomposing a tensor into an MPS

We now build our first MPS. Given the giant $N$-index tensor $C_{s_1\cdots s_N}$ of a
quantum state, we factorize it into a chain of small tensors — one per site — by applying
the SVD site by site.

> In practice we **never** start from the full tensor (it is exponentially large — that was
> the whole point of Chapter 1). This chapter is for understanding: seeing exactly how the
> MPS structure arises makes everything later concrete.

**Learning goals**

- Decompose an $N$-index tensor into an MPS.
- Understand the bond dimensions for an exact representation.
- Understand how to control the bond dimension by **truncation**, and how the **truncation
  error** relates to the accuracy of the MPS.
""")

md(r"""
# 1. Matrix product state (MPS)

An MPS represents a tensor as a product of 3-index tensors:

<img src="./imag/mps_4site.png" width="420" style="display:block; margin-left:0;">

- each original index is a **physical index** (or **site index**); its dimension is the
  **physical dimension** $d$ (here $d=2$).
- the indices connecting the tensors are called **bond indices** (or virtual indices);
  their dimensions are the **bond dimensions** $D$.

**Leg-order convention.** Every MPS tensor is a 3-leg tensor stored in the order
$$(\text{left bond},\ \text{physical},\ \text{right bond}).$$
The first site has a dummy left bond of dimension 1, and the last site a dummy right bond
of dimension 1, so every tensor has the same 3-leg shape. We keep this convention
throughout the whole tutorial.
""")

md(r"""
## The `svd_split` tool

In Chapter 2 we wrote `SVD_truncate` to SVD-and-truncate a **matrix**. Building an MPS,
though, means SVD-ing a **tensor**: we have to pick which legs form the row and which form
the column, reshape to a matrix, do the SVD, truncate, and reshape the pieces back into
tensors. We package that bookkeeping into a function `svd_split`:

```
svd_split(A, n_row_legs; maxdim, cutoff, absorb)  ->  (U, Vt, discarded)
```

The diagram shows what one call does, left to right. `svd_split` cuts the legs into a
**row** group (the first `n_row_legs` legs) and a **column** group (the rest), then SVDs
across a new bond $D$ into $U$, $S$, $V^\dagger$: the row legs attach to $U$, the column
legs to $V^\dagger$. Finally, with `absorb = "right"`, the singular values $S$ are folded
into $V^\dagger$ — leaving $U$ as an isometry and a single block $S V^\dagger$ that carries
the remaining legs onward. (Following the MPS convention, the physical legs point up and the
new virtual bond is horizontal.)

<img src="./imag/svd_split.png" width="760" style="display:block; margin-left:0;">

- it treats the **first `n_row_legs`** dimensions of `A` as the row and the rest as the
  column, reshapes, runs the SVD, and reshapes `U` and `Vt` back into tensors;
- `maxdim` / `cutoff` truncate exactly like Chapter 2 (the `cutoff` is on the **normalized**
  weights $\lambda_i/\sum_j\lambda_j$, and at least one singular value is always kept);
- `absorb = "right"` multiplies the singular values into `Vt` (so `U` is left as an
  isometry); `"left"` puts them into `U`; `nothing` returns them separately;
- the last return value, `discarded`, is the **normalized** truncation error
  $1 - \sum_{\text{kept}}\lambda_i$ — the fraction of the weight thrown away.
""")

code(r"""
using LinearAlgebra
using TensorOperations     # @tensor

function svd_split(A::AbstractArray, n_row_legs::Int;
                   maxdim::Int = typemax(Int), cutoff::Real = 0.0,
                   absorb = "right")
    row_dims = size(A)[1:n_row_legs]            # legs forming the row
    col_dims = size(A)[n_row_legs+1:end]        # legs forming the column
    M = reshape(A, prod(row_dims), prod(col_dims))
    F = svd(M)
    s = F.S                                     # singular values, descending

    lambda = abs2.(s) ./ sum(abs2, s)           # normalized weights
    D = min(length(s), maxdim)
    while D > 1 && lambda[D] < cutoff           # drop the small tail (keep >= 1)
        D -= 1
    end
    discarded = max(0.0, 1.0 - sum(lambda[1:D]))

    U  = reshape(F.U[:, 1:D],  row_dims..., D)  # back to tensor shape
    Vt = reshape(F.Vt[1:D, :], D, col_dims...)
    sk = s[1:D]

    if absorb == "right"                        # fold S into Vt
        Vt = Vt .* reshape(sk, D, ntuple(_ -> 1, length(col_dims))...)
        return U, Vt, discarded
    elseif absorb == "left"                     # fold S into U
        U = U .* reshape(sk, ntuple(_ -> 1, length(row_dims))..., D)
        return U, Vt, discarded
    else                                        # return S separately
        return U, sk, Vt, discarded
    end
end
""")

md(r"""
# 2. Step by step: a 4-index tensor

We decompose a 4-index tensor (so 4 sites) into an MPS, one site at a time, by a
**sequence of SVDs** — one per site. The figure below shows one step, read top to bottom:

1. Start from the tensor $T$ with its physical legs (we give it a dummy left bond of
   dimension 1, so it is `(left, phys_1, phys_2, …)`).
2. **`svd_split`** with `n_row_legs = 2`: the (left bond) and the first physical index are
   the row, all remaining indices the column.
3. It returns the next MPS tensor $A = U$ (shape `(left, phys, D)`, a left isometry) and the
   remaining block $S V^\dagger$ (shape `(D, rest…)`), with $S$ already absorbed on the
   right (`absorb="right"`).
4. The remaining block carries the rest of the state to the right, where the same step
   repeats.

<img src="./imag/tensor_to_mps.png" width="300" style="display:block; margin-left:0;">

> **Why the left bond and physical index lead.** `svd_split` treats the *first*
> `n_row_legs` legs as the row. By always keeping $(\text{left bond},\ \text{physical})$ as
> the leading legs, `n_row_legs = 2` groups exactly those into the row — which is what each
> SVD step needs.
""")

code(r"""
d = 2                          # physical dimension
T = rand(d, d, d, d)           # a 4-index tensor = 4 sites
mps = Array{Float64,3}[]       # we will push one 3-leg tensor per site

# Give T dummy bonds of dimension 1 at BOTH ends: shape becomes (1, d, d, d, d, 1).
# Carrying the right dummy along makes every site -- including the last one -- come
# out as a clean (left, physical, right) tensor with no special case at the end.
M = reshape(T, 1, d, d, d, d, 1)
""")

md(r"""
**Site 1.** `svd_split` with `n_row_legs = 2` treats the (dummy) left bond and the first
physical index as the row, and all remaining physical indices as the column. `A` is the
first MPS tensor; `M` becomes the remaining block $S V^\dagger$ for the next step.

<img src="./imag/step1.png" width="540" style="display:block; margin-left:0;">""")

code(r"""
A, M, terr = svd_split(M, 2; absorb="right")
# A: (left, physical, D)  — the first MPS tensor
# M: (D, rest...)          — carries S V^dagger to the right
push!(mps, A)
println("site 1 tensor shape (left, physical, right): ", size(A))
""")

md(r"""
**Site 2.** Same step on the remaining block. Its leading legs are again
$(\text{left bond},\ \text{physical})$, so `n_row_legs = 2` does the right thing.

<img src="./imag/step2.png" width="600" style="display:block; margin-left:0;">""")

code(r"""
A, M, terr = svd_split(M, 2; absorb="right")
push!(mps, A)
println("site 2 tensor shape: ", size(A))
""")

md(r"""
**Site 3.** Same step again.

<img src="./imag/step3.png" width="640" style="display:block; margin-left:0;">""")

code(r"""
A, M, terr = svd_split(M, 2; absorb="right")
push!(mps, A)
println("site 3 tensor shape: ", size(A))
""")

md(r"""
**Site 4 (last).** After three splits, what remains is `M` with shape `(D, d, 1)` — the
right dummy bond we attached at the start is still there, so `M` is *already* a valid last
site tensor `(left, physical, right)`. We just push it; there is no special case. The chain
is now a complete 4-site MPS. Listing every bond from left to right (including the dummy
bonds of dimension 1 at the two ends) gives $1, 2, 4, 2, 1$; the three **internal** bonds
are therefore $(2, 4, 2)$:

<img src="./imag/step4.png" width="640" style="display:block; margin-left:0;">""")

code(r"""
push!(mps, M)
println("site 4 tensor shape: ", size(M))
# the three internal bonds are the right-bond of sites 1, 2, 3
println("bond dimensions (D1, D2, D3): ",
        (size(mps[1], 3), size(mps[2], 3), size(mps[3], 3)))
""")

md(r"""
Without truncation, the internal bond dimensions grow as $d, d^2, d^3, \dots$ from the edges
and then shrink back — they are largest in the middle. For 4 sites with $d=2$ that gives
$(2, 4, 2)$, exactly as printed.
""")

md(r"""
## Confirm: contract the MPS back to the original tensor

Contracting all four tensors along their bonds must return the original $T$. We contract
left to right: at each step we merge the running result with the next site tensor along
their shared bond.
""")

code(r"""
# Contract the chain one bond at a time (left to right).
T_re = mps[1]                                  # (l, i0, r)
for k in 2:length(mps)
    A = mps[k]                                 # (bond, i, r)
    sz_res = size(T_re)
    sz_A   = size(A)
    rmat = reshape(T_re, :, sz_res[end])       # (all open legs, bond)
    amat = reshape(A, sz_A[1], :)              # (bond, i*r)
    global T_re = reshape(rmat * amat, sz_res[1:end-1]..., sz_A[2], sz_A[3])
end
T_re = reshape(T_re, size(T))                  # drop the two dummy bonds of dimension 1

println("reconstruction error: ", norm(T - T_re))
""")

md(r"""
# 3. A general function

The same loop works for any number of indices. With `svd_split` doing the reshape / SVD /
truncate / reshape in one call, the loop is short: at each site, split off the next tensor
and keep the remainder. We package it into `tensor_to_MPS(T; maxdim, cutoff)`.

> We do **not** renormalize after truncation here. Each truncation throws away a little
> weight, so a truncated MPS has norm slightly below 1. Keeping a state properly normalized
> is the job of the **canonical form**, which we introduce in the next chapter; for now we
> just track how much weight we discard.
""")

code(r"""
function tensor_to_MPS(T; maxdim::Int = typemax(Int), cutoff::Real = 0.0)
    d = size(T, 1)
    @assert all(==(d), size(T)) "all indices must share the physical dim d"
    N = ndims(T)

    # Dummy bonds of dimension 1 at BOTH ends: shape (1, d, d, ..., d, 1).
    M = reshape(T, 1, size(T)..., 1)
    Ds = ones(Int, N + 1)              # bond dims, incl. dummy bonds Ds[1] = Ds[N+1] = 1
    mps = Array{eltype(T),3}[]
    discarded_tot = 0.0
    for i in 1:N-1
        # row legs = (left bond, physical_i) = the first 2 legs of M
        A, M, disc = svd_split(M, 2; maxdim = maxdim, cutoff = cutoff, absorb = "right")
        push!(mps, A)                  # A: (left, physical, D)
        Ds[i + 1] = size(A, 3)
        discarded_tot += disc
    end
    # After N-1 splits the remainder M is already (D, d, 1) -- a clean last site.
    push!(mps, M)
    return mps, Ds, discarded_tot
end
""")

md(r"""
We also need a helper to contract a whole MPS back into the full tensor (handy for
checking).
""")

code(r"""
function MPS_to_tensor(mps)
    # Contract left to right; `res` accumulates (left_dummy, phys_0, ..., phys_k, bond).
    res = mps[1]
    for k in 2:length(mps)
        A = mps[k]
        sz_res = size(res)
        sz_A   = size(A)
        rmat = reshape(res, :, sz_res[end])          # (all open legs, bond)
        amat = reshape(A, sz_A[1], :)                # (bond, i*r)
        res = reshape(rmat * amat, sz_res[1:end-1]..., sz_A[2], sz_A[3])
    end
    return res
end
""")

md(r"""
## Bond dimensions grow exponentially toward the center

Decompose a 10-index tensor without truncation. Listing every bond (the two dummy bonds of
dimension 1 at the ends, plus the nine internal bonds), the dimensions should be
$1, 2, 4, 8, 16, 32, 16, 8, 4, 2, 1$ — doubling from each edge until they meet in the
middle.
""")

code(r"""
T = rand(fill(2, 10)...)
mps, Ds, terr = tensor_to_MPS(T)
println("bond dimensions: ", Ds)

# check the reconstruction
T_re = reshape(MPS_to_tensor(mps), size(T))
println("reconstruction error: ", norm(T - T_re))
""")

md(r"""
# 4. Truncation: trading accuracy for a smaller bond dimension

The exact MPS above has a huge central bond ($D=32$ for 10 sites). The point of an MPS
is to **cap** the bond dimension at some `maxdim` and accept a small error. Each call to
`svd_split` reports the **normalized** weight it discarded; `tensor_to_MPS` sums these into
a total truncation error.

For a **normalized** input tensor $T$ ($\lVert T\rVert = 1$), that summed discarded weight
should match the squared reconstruction error $\lVert T - T_{\text{re}}\rVert^2$. We check
this by sweeping `maxdim` and comparing:

- the squared reconstruction error $\lVert T - T_{\text{re}}\rVert^2$, and
- the total (normalized) truncation error returned by `tensor_to_MPS`.

They should track each other closely. (They need not be identical to machine precision,
because truncating an earlier bond slightly changes the matrices seen at later bonds; but
the agreement is excellent.)
""")

code(r"""
using Plots

T = rand(fill(2, 10)...)
T ./= norm(T)                      # normalize so errors are O(1)

maxdims = 10:32
sq_errs = Float64[]
terrs   = Float64[]
for md in maxdims
    mps, Ds, terr = tensor_to_MPS(T; maxdim = md)
    push!(terrs, terr)
    T_re = reshape(MPS_to_tensor(mps), size(T))
    push!(sq_errs, norm(T - T_re)^2)             # squared, to match terr
end

# Floor the values so the log axis can place ticks even where the error has
# dropped to ~machine precision (at maxdim = 32 the MPS is exact, error ~ 0).
floor_at(x) = max(x, 1e-16)

plot(collect(maxdims), floor_at.(sq_errs); label = "||T - T_re||^2",
     xlabel = "maxdim (bond-dimension cap)", ylabel = "error",
     yscale = :log10, lw = 2, marker = :circle, ms = 3)
plot!(collect(maxdims), floor_at.(terrs); label = "total truncation error",
      ls = :dash, lw = 2)
""")

md(r"""
The two curves lie almost on top of each other and fall rapidly as `maxdim` increases:
once the bond dimension reaches the exact value (32), the error vanishes. This is the
central trade-off of MPS methods — a modest bond dimension already captures the tensor to
high accuracy, and the truncation error tells us how good the approximation is.
""")

# ---------------------------------------------------------------------------
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"name": "julia-1.12-mps-tutorial",
                   "display_name": "Julia 1.12 (MPS Tutorial)", "language": "julia"},
    "language_info": {"name": "julia", "file_extension": ".jl", "mimetype": "application/julia"},
}
with open("ch3_TensorToMPS.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote ch3_TensorToMPS.ipynb with", len(cells), "cells")
