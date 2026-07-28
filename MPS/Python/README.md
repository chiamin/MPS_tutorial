# MPS Tutorial (Python)

A hands-on, from-scratch tutorial on **Matrix Product States (MPS)** as a series of Python
Jupyter notebooks.

This is the Python edition of the tutorial; a Julia edition of the same material lives in
[`../Julia/`](../Julia/). The chapter syllabus is in [`SYLLABUS.md`](SYLLABUS.md).

## Installation

Each notebook is self-contained and depends only on widely-available public packages:

```bash
pip install numpy scipy matplotlib ncon jupyterlab
```

Then open a chapter with `jupyter lab` and run it top to bottom.

## Chapters

| Chapter | Notebook | Topic |
| --- | --- | --- |
| 0 | [`ch0/ch0_Introduction.ipynb`](ch0/ch0_Introduction.ipynb) | Introduction and references |
| 1 | [`ch1/ch1_TensorBasics.ipynb`](ch1/ch1_TensorBasics.ipynb) | From quantum states to tensors |
| 2 | [`ch2/ch2_TensorDecompositions.ipynb`](ch2/ch2_TensorDecompositions.ipynb) | Eigendecomposition, SVD, truncation |
| 3 | [`ch3/ch3_TensorToMPS.ipynb`](ch3/ch3_TensorToMPS.ipynb) | Decomposing a tensor into an MPS |
| 4 | [`ch4/ch4_CanonicalForm.ipynb`](ch4/ch4_CanonicalForm.ipynb) | Gauge freedom and canonical form |
| 5 | [`ch5/ch5_Entanglement.ipynb`](ch5/ch5_Entanglement.ipynb) | Entanglement and bond dimension |

Each chapter folder also contains a `build_chN.py` script that regenerates that chapter's
notebook deterministically from a list of cells, and (where applicable) an `imag/` folder
with the tensor-network diagrams plus the `draw.py` script that produced them.

## Conventions

- An MPS is a plain **list of rank-3 NumPy arrays**, each with legs
  `(left_bond, physical, right_bond)`, with a dummy bond of dimension 1 at each end.
- The **bond (virtual) dimension** is always written `D`, the **physical dimension** `d`.
- Tensor contractions use [`ncon`](https://github.com/mhauru/ncon): positive labels are
  contracted, negative labels are the open indices ordered $-1, -2, \dots$
- Sites are numbered `0 … N-1` (Python is 0-based), so the orthogonality center of a
  right-canonical MPS is site `0`. The Julia edition numbers them `1 … N`.

## Tests

```bash
python tests/run_all.py
```

Runs the correctness checks; should report **ALL TESTS PASSED**. `tests/run_all.py` can also
execute every chapter notebook end-to-end (Stage 2), which is disabled by default because it
is slow — uncomment the `stage_execute_notebooks()` call to enable it.

---

This tutorial was developed with [Claude AI](https://claude.ai).
