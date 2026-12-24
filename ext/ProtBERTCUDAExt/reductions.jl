# PyTorch v2.4.1 ATen cuda/Reduce.cuh. Bias, tile and loss reductions
# visit the same logical groups. The physical storage stays on the GPU.
# `x` has shape (positions, channels, batches). Each output sums one channel.
# For example, each learned bias is shared across positions and sequences.
# Its gradient adds up the contributions from both axes, keeping the feature
# (channel) fixed. divrem recovers the sequence and position from one running index.
@inline function _item(x, i, c)
    batch, pos = divrem(i-1, size(x, 1))
    @inbounds return x[pos + 1, c, batch + 1]
end

@inline function lane_sum(x, c, lane, step, n, ::Val{vec}) where {vec}
    a = b = d = e = 0.0f0
    if vec
        # The first elements of an unaligned row precede the vectorized part.
        shift = ((c-1)*n) % 4
        head = (4-shift) % 4
        if shift > 0 && shift < lane <= 4
            a = _item(x, lane-shift, c)
        end
        for i in lane:step:((n - head) ÷ 4)
            j = head+4i
            a += _item(x, j-3, c)
            b += _item(x, j-2, c)
            d += _item(x, j-1, c)
            e += _item(x, j, c)
        end
        tail = (n-head)%4
        lane <= tail && (a += _item(x, n-tail+lane, c))
    else
        for i in lane:4step:n
            a += _item(x, i, c)
            i+step <= n && (b += _item(x, i+step, c))
            i+2step <= n && (d += _item(x, i+2step, c))
            i+3step <= n && (e += _item(x, i+3step, c))
        end
    end
    return ((a+b)+d)+e
end

# A block of threads handles one part of one channel. Each thread adds a subset of
# the entries. Threads then combine those partial sums in pairs until just one remains.
function sum_kernel!(y, x, width, groups, inner, vec, finish)
    lane = Int(CUDA.threadIdx().x)
    col = Int(CUDA.blockIdx().x)
    part = Int(CUDA.blockIdx().y)
    lanes = width*groups
    step = lanes*Int(CUDA.gridDim().y)
    n = size(x, 1)*size(x, 3)
    v = 0.0f0
    if lane <= lanes
        first = lane + lanes*(part-1)
        if finish
            for i in first:step:n
                v += _item(x, i, col)
            end
        else
            v = lane_sum(x, col, first, step, n, vec)
        end
    end
    # Shared memory lets threads in the same block exchange values. Each round halves
    # the number of sums left to combine. The last 32 threads can exchange values directly.
    shared = CUDA.CuStaticSharedArray(Float32, 512)
    @inbounds shared[lane] = v
    gap = lanes÷2
    while gap >= 32
        CUDA.sync_threads()
        if lane <= gap
            @inbounds v += shared[lane + gap]
            @inbounds shared[lane] = v
        end
        gap ÷= 2
    end
    if lane <= 32
        # When summing contiguous positions, combine nearest neighbours
        # first. Strided rows halve the distance between lanes each time.
        for shift in (1, 2, 4, 8, 16)
            v += CUDA.shfl_down_sync(CUDA.FULL_MASK, v, inner ? shift : 16÷shift)
        end
        lane == 1 && (@inbounds y[part, col] = v)
    end
    return
end

function ProtBERT.cuda_channel_sum(x::CUDA.AnyCuArray{Float32}; inner = true, contiguous = size(x, 1))
    ndims(x) in (2, 3) && all(>(0), size(x)) && contiguous > 0 ||
        throw(DimensionMismatch("expected a nonempty matrix or three-dimensional array"))
    vec = inner && size(x, 3) == 1 && size(x, 1) > 128
    n, cols = size(x, 1)*size(x, 3), size(x, 2)
    pack = inner ? 1 : gcd(4, contiguous)
    maxthreads = 512 ÷ pack
    # Even a single channel needs one group when it fills only part of a pack.
    a = prevpow(2, inner ? (vec ? n÷4 : n) : max(1, cols÷pack))
    b = prevpow(2, inner ? cols : n)
    height = min(b, maxthreads÷min(32, a))
    width = min(a, maxthreads÷height)
    lanes = inner ? width : 1
    groups = cld(n, lanes) >= min(16height, 256) ? height : 1
    threads = max(32, lanes*groups)
    parts = 1
    work = cld(n, lanes*groups)
    # If there are very few channels but many entries per channel, split
    # each sum among several blocks to give more of the GPU useful work.
    if work >= 256
        device = CUDA.device()
        sms = CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        per_sm = CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
        target = sms * (per_sm ÷ (width*height))
        grid = inner ? cols : cld(cols, width*pack)
        if grid <= target
            parts = max(min(cld(target, grid), cld(work, 16)), cld(work, 256))
        end
    end
    y = similar(x, parts, cols)
    CUDA.@cuda threads=threads blocks=(cols, parts) sum_kernel!(
        y, x, lanes, groups, inner, Val(vec), false)
    # Blocks cannot share their temporary memory.
    # A second kernel adds their partial results in a fixed order.
    if parts > 1
        z = similar(x, 1, cols)
        CUDA.@cuda threads=threads blocks=cols sum_kernel!(
            z, y, lanes, groups, inner, Val(false), true)
        return reshape(z, :)
    end
    return reshape(y, :)
end
