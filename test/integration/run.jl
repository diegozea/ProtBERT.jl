# Optional developer check. Only this disposable project installs extra packages.
using Pkg

const ROOT = normpath(joinpath(@__DIR__, "../.."))
const PROFILE = only(ARGS)
PROFILE in ("cpu", "mkl", "mkl-test", "gpu", "gpu-reference") ||
    error("pass cpu, mkl, mkl-test, gpu or gpu-reference")

mktempdir() do env
    # The small MKL tests need neither the training dependencies nor model weights.
    if PROFILE != "mkl-test"
        cp(joinpath(@__DIR__, "Project.toml"), joinpath(env, "Project.toml"))
    end
    Pkg.activate(env)
    Pkg.develop(path = ROOT)
    if PROFILE == "gpu"
        Pkg.add("CUDA")
    elseif PROFILE == "gpu-reference"
        Pkg.add(PackageSpec(name = "CUDA", version = v"6.6.0"))
    elseif PROFILE in ("mkl", "mkl-test")
        Pkg.add([PackageSpec(name = "MKL_jll", version = v"2022.2.0+0"),
            PackageSpec(name = "IntelOpenMP_jll", version = v"2023.2.0+0")])
    end
    Pkg.instantiate()

    # Free inference workspaces before testing an update. This also exercises
    # reopening the original checkpoints offline in another Julia process.
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$env --threads=4`
    if PROFILE == "gpu-reference"
        # Configure both JLLs in this temporary project before the test process starts.
        setup = "using CUDA; CUDA.set_runtime_version!(v\"12.1\")"
        run(`$cmd -e $setup`)
    end
    if get(ENV, "JULIA_TEST_COVERAGE", "") == "true"
        cmd = `$cmd --code-coverage=@$ROOT`
    end
    cmd = addenv(cmd, "OPENBLAS_NUM_THREADS" => "4", "MKL_NUM_THREADS" => "4",
        "OMP_NUM_THREADS" => "4", "OMP_WAIT_POLICY" => "PASSIVE")
    if PROFILE == "mkl-test"
        return run(`$cmd $(joinpath(ROOT, "test", "mkl.jl"))`)
    end
    run(`$cmd $(joinpath(ROOT, "test", "pretrained.jl")) $PROFILE`)
    if PROFILE != "mkl"
        run(`$cmd $(joinpath(ROOT, "test", "lux.jl")) $PROFILE`)
    end
end
