"""
    resolve_device(device)

Validate a Float32-preserving Lux device or resolve a symbolic selection.
Return `:cpu`, `:gpu` for the current CUDA device, or the selected native
device. An explicit GPU request fails if no GPU is available.
"""
function resolve_device(device::Symbol)
    device === :cpu && return :cpu
    device in (:auto, :gpu) || throw(ArgumentError("use :cpu, :gpu, :auto or a native Lux device"))
    # A package extension adds CUDA methods only when the application loads CUDA.jl.
    # CPU users can run the same package without installing those GPU libraries.
    # CUDA also works without the cuDNN trigger for Lux GPU selection.
    ext = Base.get_extension(@__MODULE__, :ProtBERTCUDAExt)
    if !MLDataDevices.loaded(MLDataDevices.CUDADevice) && !isnothing(ext) && ext.available()
        return :gpu
    end
    dev = MLDataDevices.gpu_device()
    dev isa MLDataDevices.CUDADevice && return :gpu
    dev isa MLDataDevices.AbstractGPUDevice && return dev
    # Only :auto gives permission to switch to the CPU if no GPU is available.
    device === :auto && return :cpu
    throw(ArgumentError("GPU requested but no functional native GPU backend is loaded"))
end

function resolve_device(dev::Union{MLDataDevices.CPUDevice, MLDataDevices.AbstractGPUDevice})
    eltype(dev) in (Missing, Nothing, Float32) ||
        throw(ArgumentError("pretrained inference requires a Float32-preserving device"))
    dev isa MLDataDevices.CPUDevice && return :cpu
    if dev isa MLDataDevices.CUDADevice
        ext = Base.get_extension(@__MODULE__, :ProtBERTCUDAExt)
        !isnothing(ext) && ext.available() && return dev
    end
    MLDataDevices.functional(dev) || throw(ArgumentError("requested backend is unavailable: $dev"))
    return dev
end

resolve_device(dev) = throw(ArgumentError("expected :cpu, :gpu, :auto or a native Lux device, got $dev"))

"""
    device_transfer(device)

Return a callable Lux device for a symbolic selector or native device.
Apply it to an array or parameter tree to transfer the data.
"""
function device_transfer(device)
    # A Lux device can be called like a function. Applying it to a nested collection
    # of weights moves the arrays inside while preserving their names and grouping.
    dev = resolve_device(device)
    dev === :cpu && return MLDataDevices.cpu_device()
    if dev === :gpu || dev isa MLDataDevices.CUDADevice
        return dev === :gpu ? MLDataDevices.CUDADevice() : dev
    end
    return dev
end

"""
    on_device(f, dev)

Run `f()` on the selected device. When passed a concrete Lux CUDA device,
this restores the caller's active CUDA device after the call.
"""
on_device(f, dev) = f()
