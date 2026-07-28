# MPS Tutorial

A hands-on, from-scratch tutorial on **Matrix Product States (MPS)**, as a series of Jupyter
notebooks. It assumes comfort with linear algebra and no quantum background: each quantum
concept is introduced first in the language of vectors and matrices, then given its physical
interpretation.

The same material is available in two languages — pick whichever you prefer:

| Edition | Folder |
| --- | --- |
| **Julia** | [`MPS/Julia/`](MPS/Julia/) |
| **Python** | [`MPS/Python/`](MPS/Python/) |

Each edition has its own `README.md` with installation instructions and a chapter list.

## Chapters

| Chapter | Topic |
| --- | --- |
| 0 | Introduction and references |
| 1 | From quantum states to tensors |
| 2 | Tensor decompositions: eigendecomposition, SVD, truncation |
| 3 | Decomposing a tensor into an MPS |
| 4 | Gauge freedom and canonical form |
| 5 | Entanglement and bond dimension |

Later chapters (MPO, MPS operations, TEBD, DMRG) are planned.

## Conventions

Both editions share the same conventions:

- An MPS is a plain list of rank-3 tensors with legs `(left_bond, physical, right_bond)`,
  with a dummy bond of dimension 1 at each end.
- The **bond (virtual) dimension** is always written `D`, the **physical dimension** `d`.
- Sites are numbered `1 … N` in the Julia edition and `0 … N-1` in the Python edition,
  following each language's indexing convention.

---

This tutorial was developed with [Claude AI](https://claude.ai).
