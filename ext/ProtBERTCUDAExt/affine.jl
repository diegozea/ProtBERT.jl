# PyTorch v2.4.1 aten/src/ATen/cuda/CUDABlas.cpp (BSD notice in LICENSES/).
# Match its Float32 bias epilogue and workspace limit. cuBLASLt chooses the
# algorithm for a matrix layout, independently of the actual weights.
const WORKSPACE_BYTES = 1024^2
const MAX_PLANS = 32
const Layout = Base.RefValue{cuBLAS.cublasLtMatrixLayoutOpaque_t}
const PlanKey = Tuple{Tuple{Int, Int}, Tuple{Int, Int}, Bool, NTuple{4, UInt32}}

# The layers repeatedly multiply matrices of the same sizes. A plan records how the GPU
# should read and multiply them. The next layer can use that plan with different numbers.
struct MatmulPlan
    weight::Layout
    input::Layout
    output::Layout
    algorithm::cuBLAS.cublasLtMatmulAlgo_t
end

struct MatmulCache
    handle::Base.RefValue{cuBLAS.cublasLtHandle_t}
    plans::Dict{PlanKey, MatmulPlan}
end

# The context validity check lives with CuContext, in CUDA.jl 5 or CUDACore in 6.
const ContextAPI = parentmodule(CUDA.CuContext)

function matmul_handle(ctx)
    handle = Ref{cuBLAS.cublasLtHandle_t}()
    cuBLAS.cublasLtCreate(handle)
    finalizer(handle) do h
        # A GPU reset may have already destroyed the context and its resources.
        ContextAPI.isvalid(ctx) || return
        CUDA.context!(ctx) do
            cuBLAS.cublasLtDestroy(h[])
            h[] = C_NULL
        end
    end
    return handle
end

# Bound the cache per task and CUDA context. It holds no array, stream,
# workspace or bias pointer. In particular it cannot keep a model alive.
function matmul_cache()
    ctx = CUDA.context()
    cache = get!(task_local_storage(), (:ProtBERT_cuBLASLt, ctx)) do
        MatmulCache(matmul_handle(ctx), Dict{PlanKey, MatmulPlan}())
    end
    return cache::MatmulCache
end

function lt_matrix(a)
    desc = Ref{cuBLAS.cublasLtMatrixLayoutOpaque_t}()
    cuBLAS.cublasLtMatrixLayoutInit_internal(desc, sizeof(cuBLAS.cublasLtMatrixLayoutOpaque_t),
        Float32, size(a, 1), size(a, 2), stride(a, 2))
    return desc
end

# This describes y = W*x + bias. Asking the library to add the bias as
# it writes the result (the epilogue) saves a separate pass over y.
function lt_operation(bias, trans)
    op = Ref{cuBLAS.cublasLtMatmulDescOpaque_t}()
    cuBLAS.cublasLtMatmulDescInit_internal(op, sizeof(cuBLAS.cublasLtMatmulDescOpaque_t),
        cuBLAS.CUBLAS_COMPUTE_32F_PEDANTIC, Float32)
    flag = Ref(trans ? cuBLAS.CUBLAS_OP_T : cuBLAS.CUBLAS_OP_N)
    cuBLAS.cublasLtMatmulDescSetAttribute(op, cuBLAS.CUBLASLT_MATMUL_DESC_TRANSA, flag, sizeof(flag[]))
    epilogue = Ref(cuBLAS.CUBLASLT_EPILOGUE_BIAS)
    cuBLAS.cublasLtMatmulDescSetAttribute(op, cuBLAS.CUBLASLT_MATMUL_DESC_EPILOGUE, epilogue, sizeof(epilogue[]))
    biasptr = Ref(pointer(bias))
    cuBLAS.cublasLtMatmulDescSetAttribute(op, cuBLAS.CUBLASLT_MATMUL_DESC_BIAS_POINTER, biasptr, sizeof(biasptr[]))
    return op
end

# Some GPU instructions need data to start on a particular byte boundary. Two arrays of
# the same size can start at different offsets, so alignment is part of the plan key.
alignment(x) = UInt32(1) << min(8, trailing_zeros(UInt(pointer(x))))

function select_plan(cache, op, w, x, y, key)
    pref = Ref{cuBLAS.cublasLtMatmulPreferenceOpaque_t}()
    cuBLAS.cublasLtMatmulPreferenceInit_internal(pref, sizeof(cuBLAS.cublasLtMatmulPreferenceOpaque_t))
    cuBLAS.cublasLtMatmulPreferenceSetAttribute(
        pref, cuBLAS.CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        Ref{Csize_t}(WORKSPACE_BYTES), sizeof(Csize_t))
    attributes = (cuBLAS.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
        cuBLAS.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
        cuBLAS.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
        cuBLAS.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES)
    for (attr, bytes) in zip(attributes, last(key))
        cuBLAS.cublasLtMatmulPreferenceSetAttribute(pref, attr, Ref(bytes), sizeof(bytes))
    end
    a, b, c = lt_matrix(w), lt_matrix(x), lt_matrix(y)
    proposal = Ref{cuBLAS.cublasLtMatmulHeuristicResult_t}()
    count = Ref{Cint}(0)
    # Ask the library for one compatible algorithm within the memory budget.
    # If it has none, cuda_affine! can still multiply and add the bias separately.
    cuBLAS.cublasLtMatmulAlgoGetHeuristic(cache.handle[], op, a, b, c, c, pref, 1, proposal, count)
    count[] == 1 || return nothing
    plan = MatmulPlan(a, b, c, proposal[].algo)
    length(cache.plans) >= MAX_PLANS && empty!(cache.plans)
    cache.plans[key] = plan
    return plan
end

function lt_affine!(y, x, w, bias, trans, workspace)
    rows, depth = trans ? reverse(size(w)) : size(w)
    depth == size(x, 1) && length(bias) == rows ||
        throw(DimensionMismatch("invalid affine dimensions"))
    size(y) == (rows, size(x, 2)) || throw(DimensionMismatch("invalid affine output"))
    cache = matmul_cache()
    op = lt_operation(bias, trans)
    # Match the original selection, conservatively respecting bias alignment.
    alignments = (alignment(w), alignment(x), alignment(y), min(alignment(y), alignment(bias)))
    key = (size(w), size(x), trans, alignments)
    plan = get(cache.plans, key) do
        select_plan(cache, op, w, x, y, key)
    end
    isnothing(plan) && return nothing
    # The operation stores a raw pointer to this layer's bias. Keep the Julia array
    # alive while submitting the operation and use the caller's current CUDA stream.
    GC.@preserve bias CUDA.with_workspace(workspace, WORKSPACE_BYTES) do scratch
        cuBLAS.cublasLtMatmul(cache.handle[], op, Ref(1.0f0), w, plan.weight, x, plan.input,
            Ref(0.0f0), y, plan.output, y, plan.output, Ref(plan.algorithm),
            scratch, length(scratch), CUDA.stream())
    end
    return y
end
