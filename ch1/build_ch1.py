"""Builds ch1_TensorBasics.ipynb (Julia version) from a list of cells.

Run:  python build_ch1.py
This regenerates the notebook deterministically so it is easy to edit/extend.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s):  cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ---------------------------------------------------------------------------
md(r"""
# Chapter 1 — From quantum states to tensors

We begin with the problem that motivates everything else — a quantum state is an
exponentially large vector — and then introduce **tensors** and their diagrammatic
notation, the language we use throughout this tutorial to represent and manipulate such
large objects efficiently.

**Learning goals**

- Understand that a quantum state of $N$ sites (e.g. $N$ spins) is just a (very large) vector.
- See why the **dimension** of that vector grows **exponentially** with $N$.
- Represent tensors as Julia `Array`s and read/write them in diagrammatic notation.
- Perform the basic tensor operations: **contraction**, **reshape**, and **permute**.
""")

md(r"""
# 1. A quantum state is just a big vector

Consider a single two-level system (a **qubit**, or a spin-1/2). Its state is described
by **2 numbers** — the amplitudes of the two basis states, which we label $|0\rangle$
and $|1\rangle$:

$$|\psi\rangle = c_0\,|0\rangle + c_1\,|1\rangle.$$

Forget the physics for a moment: this is simply a vector of **dimension 2**,

$$\begin{pmatrix} c_0 \\ c_1 \end{pmatrix}.$$

Now put **two** such systems side by side. The combined system has $2\times 2 = 4$ basis
states — $|00\rangle, |01\rangle, |10\rangle, |11\rangle$ — so its state is a vector of
**dimension 4**:

$$|\psi\rangle = c_{00}|00\rangle + c_{01}|01\rangle + c_{10}|10\rangle + c_{11}|11\rangle.$$

Each amplitude is labelled by one choice of $0/1$ **per site**. With $N$ sites, a basis state
is a string $s_1 s_2 \cdots s_N$ with each $s_i \in \{0,1\}$, and the state is

$$|\psi\rangle = \sum_{s_1 s_2 \cdots s_N} C_{s_1 s_2 \cdots s_N}\,|s_1 s_2 \cdots s_N\rangle.$$

The object $C_{s_1 s_2 \cdots s_N}$ is just a list of numbers — one for every possible
string. How long is that list? Equivalently: what is the **dimension** of this vector?
""")

code(r"""
# Local dimension: each site has d basis states (d=2 for a qubit/spin-1/2).
d = 2

# The state vector of N sites has dimension d^N.
for N in (1, 2, 3, 10, 20, 30)
    println("N = ", lpad(N, 2), "  ->  dimension d^N = ", d^N)
end
""")

md(r"""
# 2. The exponential explosion

The dimension $d^N$ **doubles every time we add one site** (for $d=2$), so it gets
out of hand almost immediately.

Let us estimate how much computer memory it takes just to **store** the state vector,
using `ComplexF64` (16 bytes per number).
""")

code(r"""
bytes_per_number = 16  # ComplexF64

storage_bytes(N; d=2) = d^N * bytes_per_number

for N in (10, 20, 30, 40, 50)
    nbytes = storage_bytes(N)
    println("N = ", lpad(N, 2), "  ->  ",
            nbytes, " bytes  =  ", nbytes / 1024.0^4, " TB")
end
""")

md(r"""
For comparison: a high-end machine might have a few **terabytes** of memory. By $N=50$ we
already need on the order of $10^4$ TB just to *hold* the vector — never mind doing any
computation with it. And $N=50$ is a *tiny* system by physics standards; we routinely care
about hundreds or thousands of sites.

To make the scale concrete: for $N=300$ the dimension, $2^{300}\approx 10^{90}$,
is **larger than the estimated number of atoms in the observable universe** (about
$10^{80}$). We could never write this vector down, let alone store it.
""")

code(r"""
# A direct demonstration: once N is moderately large the full vector simply does
# not fit in memory.  We compare the request against the machine's RAM and only
# actually allocate when it is safe -- otherwise we would crash the kernel.

gb(bytes) = Float64(bytes) / 1024^3   # bytes -> GB

function try_allocate_state(N; d=2)
    need   = big(d)^N * 16              # bytes for a ComplexF64 array (exact, no overflow)
    budget = Sys.total_memory() ÷ 4     # only ever use up to 1/4 of this machine's RAM
    if need > budget
        return "N = $(lpad(N,2))  ->  REFUSED: needs $(round(gb(need), sigdigits=3)) GB, " *
               "more than our $(round(gb(budget), sigdigits=3)) GB budget"
    end
    psi = zeros(ComplexF64, ntuple(_ -> d, N))   # an N-leg tensor = the state vector
    return "N = $(lpad(N,2))  ->  allocated, size = $(size(psi))"
end

for N in (10, 20, 30, 45)
    println(try_allocate_state(N))
end
""")

md(r"""
> **Note.** We stored the state as an $N$-leg array `zeros(ComplexF64, ntuple(_ -> d, N))`
> rather than a flat vector of length $d^N$. These are the *same* numbers, just reshaped — an
> $N$-site state is naturally an **$N$-index tensor**, one index per site.

This is exactly why we need **tensors**. The rest of this chapter introduces tensors, their
diagrammatic notation, and the basic operations we will use to manipulate them.
""")

md(r"""
# 3. Tensor diagrammatic notation

It is convenient to represent tensors by **diagrammatic notation**. A tensor is drawn as a
node, and the number of **legs** indicates the number of indices.

<img src="./imag/tensors.png" width="280" style="display:block; margin-left:0;">

So a scalar has no legs, a vector has one, a matrix has two, and a general tensor has as
many legs as it has indices.
""")

md(r"""
## Create tensors as Julia `Array`s

A simple way to define a tensor is a Julia `Array`. For example, a $2\times 2$ tensor (a
matrix) can be created as follows.
""")

code(r"""
# Create a 2x2 matrix
A = [1 2;
     3 4]
println(A)

# Create a random matrix
random_tensor = rand(2, 2)
println(random_tensor)
""")

md(r"""
## Shape of a tensor

The **shape** (or **size**) of a tensor lists the dimensions of its indices. For example, a
$2\times 2$ matrix has size $(2, 2)$. One can check it with the `size` function.
""")

code(r"""
A = [1 2; 3 4]
println(size(A))

B = rand(2, 3, 4)
println(size(B))
""")

md(r"""
## Matrix-matrix multiplication

One can perform matrix-matrix multiplication in Julia using the `*` operator.
""")

code(r"""
A = [1 2; 3 4]
B = [5 6; 7 8]
C = A * B
println(C)
""")

md(r"""
# 4. Tensor contractions

Diagrammatic notation also represents **tensor contractions**: legs shared by two tensors
indicate the indices that are summed over (contracted).

<img src="./imag/tensor_contraction.png" width="560" style="display:block; margin-left:0;">

Matrix multiplication is the simplest example — contracting one shared index between two
matrices.
""")

md(r"""
## The `@tensor` macro

[`TensorOperations.jl`](https://github.com/Jutho/TensorOperations.jl) provides the
`@tensor` macro, a convenient and readable way to write tensor contractions. You write the
contraction the way you would write it on paper with index labels:

- an index that appears **on both sides** of `*` (and not on the left of `:=`) is
  **contracted** (summed over);
- the indices listed in the **output** brackets `C[...]` are the open (uncontracted) indices,
  in the order you want them.

We will use `@tensor` throughout this tutorial.
""")

md(r"""
## <span style="color:green">Example</span>: matrix multiplication with `@tensor`

Compute $C_{ik} = \sum_j A_{ij} B_{jk}$ using `@tensor`. The shared index $j$ appears on
both `A` and `B`, so it is contracted; the open indices $i, k$ are the output.
""")

code(r"""
using TensorOperations

A = [1 2; 3 4]
B = [5 6; 7 8]

# A_{ij} B_{jk}: index j is repeated -> contracted; i, k are the output indices.
@tensor C[i, k] := A[i, j] * B[j, k]
println(C)
println("matches A * B: ", C == A * B)
""")

md(r"""
## <span style="color:green">Example</span>: contracting three tensors

Compute the triangle contraction from the figure above,

$$T_{ikn} = \sum_{jqm} A_{ijm} B_{jkq} C_{mqn},$$

where $A, B, C$ each have three indices of dimension 2. Following the figure, the shared
(contracted) indices are $j, q, m$ and the open indices are $i, k, n$.
""")

code(r"""
A = rand(2, 2, 2)   # A_{ijm}
B = rand(2, 2, 2)   # B_{jkq}
C = rand(2, 2, 2)   # C_{mqn}

# Contracted indices: j, q, m (each repeated).  Open indices: i, k, n.
@tensor T[i, k, n] := A[i, j, m] * B[j, k, q] * C[m, q, n]
println("size of T: ", size(T))
""")

md(r"""
# 5. Reshape

**Reshape** changes the shape of a tensor without changing its data. The total number of
elements must stay the same. Reshape is used to view a tensor as a matrix or a vector, and
to **combine** or **split** indices — operations we will rely on constantly when building an
MPS.

<img src="./imag/reshape.png" width="240" style="display:block; margin-left:0;">

> **Column-major note.** Julia stores arrays in **column-major** order: the *first* index
> varies fastest. (numpy is row-major, where the last index varies fastest.) This only
> matters when you reshape — Julia walks the elements in column-major order. As long as you
> reshape and reshape back consistently, the data round-trips exactly.

## <span style="color:green">Example</span>: reshape a $2\times 2$ matrix to a length-4 vector

Watch the order of the flattened vector below: because Julia is column-major, the matrix
`[1 2; 3 4]` flattens **down the columns** to `[1, 3, 2, 4]` (not `[1, 2, 3, 4]`). Reshaping
back to $2\times2$ recovers the original exactly.
""")

code(r"""
# Create a 2x2 tensor
A = [1 2; 3 4]
# Reshape it to a length-4 vector  (column-major: flattens down the columns)
V = reshape(A, 4)
# Reshape back to a 2x2 tensor
B = reshape(V, 2, 2)

println("A = ", A)
println("V = ", V)
println("B = ", B)
println("round-trip ok: ", B == A)
""")

md(r"""
## <span style="color:green">Example</span>: combine indices, $2\times2\times2\times2 \to 4\times4$

Reshaping a rank-4 tensor into a matrix **combines** its four indices into two: the first
two legs merge into one index of dimension $2\times2=4$, and so do the last two.

<img src="./imag/reshape2.png" width="380" style="display:block; margin-left:0;">
""")

code(r"""
# Create a 2x2x2x2 tensor
A = rand(2, 2, 2, 2)
# Reshape it to a 4x4 matrix: legs (1,2) -> rows, legs (3,4) -> columns
M = reshape(A, 4, 4)
println("size of M: ", size(M))
""")

md(r"""
# 6. Permute

**Permute** changes the *ordering* of a tensor's indices. Use `permutedims` with the new
index order: for a tensor `A` with three indices, `permutedims(A, (2, 1, 3))` returns a
tensor whose legs are reordered to `(2, 1, 3)`, where these numbers refer to the original
positions.

Note that permuting is relatively expensive: it creates a new tensor and copies every
element into the new memory layout.

<img src="./imag/permute.png" width="360" style="display:block; margin-left:0;">

## <span style="color:green">Example</span>: transpose a matrix
""")

code(r"""
A = [1 3; 2 4]
println("A = ", A)

# Transpose using the ' (adjoint) operator
println("A' = ", A')

# Transpose using permutedims with an explicit index order
AT = permutedims(A, (2, 1))
println("AT = ", AT)
""")

# ---------------------------------------------------------------------------
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"name": "julia-1.12-mps-tutorial",
                   "display_name": "Julia 1.12 (MPS Tutorial)", "language": "julia"},
    "language_info": {"name": "julia", "file_extension": ".jl", "mimetype": "application/julia"},
}
with open("ch1_TensorBasics.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote ch1_TensorBasics.ipynb with", len(cells), "cells")
