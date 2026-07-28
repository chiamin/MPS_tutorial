# MPS Tutorial (Julia)

A hands-on, from-scratch tutorial on **Matrix Product States (MPS)** as a series of Julia
Jupyter notebooks.

## Installation

Each notebook is self-contained. You need [`IJulia`](https://github.com/JuliaLang/IJulia.jl)
for the Jupyter kernel; install any package you need from a Julia REPL with, e.g.,
`using Pkg; Pkg.add("...")`. Then open a chapter with `jupyter lab` and select
the Julia kernel.

## Faster startup with a sysimage (optional)

Julia compiles code the first time it runs, so the first cell of a fresh session can take a
while before anything happens — this is normal and only
affects that first run. To skip it, you can bake the packages into a **sysimage** (a
prebuilt snapshot of compiled code) so every session starts instantly:

```bash
cd build_sysimage
julia build_sysimage.jl
```

Which packages are baked in, and where the sysimage is written, are set at the top of
[`build_sysimage/build_sysimage.jl`](build_sysimage/build_sysimage.jl) — edit those settings
before running.

**Using it.** Register a Jupyter kernel that loads the sysimage (the build prints this
command with the right paths filled in):

```julia
using IJulia
installkernel("Julia (mps_core)", "-J", "/path/to/mps_core.so")
```

Then pick that kernel from the kernel menu when you open a notebook.

## Tests

```bash
julia tests/run_all.jl
```

Runs the correctness checks and executes every notebook; should report **ALL TESTS PASSED**.

---

This tutorial was developed with [Claude AI](https://claude.ai).
