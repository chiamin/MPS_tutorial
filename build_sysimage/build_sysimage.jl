# build_sysimage.jl
#
# Build a Julia sysimage that bakes in the packages the notebooks use, so a fresh kernel
# starts instantly instead of spending time compiling on first use.
#
# This is OPTIONAL — the notebooks run fine on a plain Julia kernel, just with a slower
# first cell.
#
# HOW TO USE: edit the three settings below (PACKAGES / OUTDIR / NAME) to taste, then run
#
#     julia build_sysimage.jl
#
# The script installs whatever it needs into your current Julia environment, so you only
# ever edit the settings below. When it finishes it prints the sysimage path and a
# ready-to-use Jupyter kernel.json.

# ===========================================================================
# Settings — edit these directly.
# ===========================================================================

# Packages to bake in. Add or remove entries as you need (note the leading ':').
const PACKAGES = [
    :TensorOperations,
    :KrylovKit,
    :Plots,
    :LinearAlgebra,
    :Random,
]

# Directory the sysimage is written to. It must already exist (the script will not
# create it for you), so create it once if needed:  mkdir -p ~/.julia/sysimages
const OUTDIR = joinpath(homedir(), ".julia", "sysimages")

# File name for the sysimage (without extension); produces  NAME.so
const NAME = "mps_core"

# ===========================================================================
# Build (no need to edit below here).
# ===========================================================================

# Make sure PackageCompiler and every package to bake are available in the current
# environment (create_sysimage requires them to be installed). This is why you only
# need to edit PACKAGES above — the script installs whatever it lists.
using Pkg
const STDLIBS = ("LinearAlgebra", "Random", "Statistics", "Dates", "Printf")  # no install needed
Pkg.add(filter(p -> p ∉ STDLIBS, String.(PACKAGES)))
Pkg.add("PackageCompiler")
using PackageCompiler

const SYSIMG   = joinpath(OUTDIR, NAME * ".so")
const WORKLOAD = joinpath(@__DIR__, "precompile_workload.jl")

# Require the output directory to exist already (don't silently create it, so a typo in
# OUTDIR is caught instead of building into the wrong place).
isdir(OUTDIR) || error("Output directory does not exist: $OUTDIR\n" *
                       "Create it first (e.g. `mkdir -p \"$OUTDIR\"`), or fix OUTDIR above.")

@info "Building sysimage" packages=PACKAGES output=SYSIMG workload=WORKLOAD

create_sysimage(
    PACKAGES;
    sysimage_path             = SYSIMG,
    precompile_execution_file = WORKLOAD,
    # On low-RAM machines the final link step can be OOM-killed (ProcessSignaled 9);
    # -O1 lowers the compiler's peak memory use. If it still OOMs, add temporary swap.
    sysimage_build_args       = `-O1`,
)

println()
println("=" ^ 70)
println("The sysimage has been built and saved to:")
println()
println("    ", SYSIMG)
println()
println("=" ^ 70)
println("To register a Jupyter kernel that uses this sysimage, run in Julia:")
println()
println("    using IJulia")
println("    installkernel(\"Julia ($(NAME))\", \"-J\", \"$(SYSIMG)\")")
println()
println("Then pick \"Julia ($(NAME))\" from the kernel menu when you open a notebook.")
