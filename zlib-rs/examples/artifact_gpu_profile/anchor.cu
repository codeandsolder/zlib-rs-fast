// Experimental cross-artifact anchor index. Every COPY is subsequently
// checked and extended against the actual host bytes.
using u32 = unsigned int;
using u64 = unsigned long long;
constexpr u32 STRIDE = 16;
constexpr u32 PROBES = 8;
constexpr u32 SPAN = 64;
__device__ __forceinline__ u32 word(const unsigned char* p) {
    return u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24);
}
__device__ __forceinline__ u32 fingerprint(const unsigned char* p) {
    u32 h = word(p) * 0x9e3779b1u;
    h = (h ^ word(p + 4)) * 0x85ebca6bu;
    h = (h ^ word(p + 8)) * 0xc2b2ae35u;
    h = (h ^ word(p + 12)) * 0x27d4eb2du;
    return h ^ (h >> 16);
}
__device__ __forceinline__ bool equal16(const unsigned char* a, const unsigned char* b) {
    return word(a) == word(b) && word(a+4) == word(b+4)
        && word(a+8) == word(b+8) && word(a+12) == word(b+12);
}
__device__ __forceinline__ u32 length(const unsigned char* a, const unsigned char* b, u32 max) {
    if (max < 16 || !equal16(a,b)) return 0;
    u32 n = 16;
    while (n+4 <= max && word(a+n) == word(b+n)) n += 4;
    while (n < max && a[n] == b[n]) ++n;
    return n;
}
__device__ __forceinline__ void index_position(const unsigned char* base, u32 size, u64* table, u32 mask, u32 bits, u32 position) {
    u32 pos = position * (bits ? 1 : STRIDE);
    if (pos >= size || size-pos < 16) return;
    u32 h = fingerprint(base + pos);
    if (bits && (h & ((1u << bits)-1))) return;
    u32 bucket = h >> bits;
    u64 entry = (u64(h) << 32) | (pos + 1);
    u32 duplicates = 0;
    for (u32 probe=0; probe<PROBES; ++probe) {
        u64 old = atomicCAS(table + ((bucket+probe)&mask), 0ull, entry);
        if (!old) return;
        if (u32(old >> 32) == h && equal16(base+pos, base+u32(old)-1)) {
            if (++duplicates == 2) return;
        }
    }
}
__device__ __forceinline__ void query_position(const unsigned char* base, u32 base_size,
                                      const unsigned char* target, u32 target_size,
                                      const u64* table, u32 mask, u32 bits, u32* output, u32 pos) {
    u32 lane = threadIdx.x & 31;
    u32 tile = pos / 32;
    // All threads in a warp participate, including the final partial tile.
    if (tile >= (target_size+31)/32) return;
    u32 same = 0;
    if (lane==0 && pos < base_size && pos < target_size) {
        same = length(base+pos, target+pos, min(SPAN, min(base_size-pos,target_size-pos)));
    }
    same = __shfl_sync(0xffffffffu, same, 0);
    if (same == SPAN) {
        if (lane == 0) {
            output[2*tile] = pos;
            output[2*tile+1] = same << 5;
        }
        return;
    }
    u32 best = 0;
    u32 source = 0;
    if (pos < target_size && target_size-pos >= 16) {
        if (pos < base_size) {
            best = length(base+pos,target+pos,min(SPAN,min(base_size-pos,target_size-pos)));
            source = pos;
        }
        if (best < SPAN) {
            u32 h = fingerprint(target+pos);
            u32 bucket = h >> bits;
            for (u32 probe=0; probe<PROBES && !(h & ((1u << bits)-1)); ++probe) {
                u64 entry = table[(bucket+probe)&mask];
                if (!entry) break;
                if (u32(entry >> 32) != h) continue;
                u32 offset = u32(entry)-1;
                u32 n = length(base+offset,target+pos,min(SPAN,min(base_size-offset,target_size-pos)));
                if (n>best) { best=n; source=offset; }
                if (best==SPAN) break;
            }
        }
    }
    // Longest, then earliest start in the tile. The host extends and
    // verifies, so neither hash collisions nor lossy candidate selection
    // can compromise correctness.
    u32 rank = best ? (best << 5) | (31-lane) : 0;
    for (u32 shift=16; shift; shift>>=1) {
        u32 other = __shfl_down_sync(0xffffffffu,rank,shift);
        u32 other_source = __shfl_down_sync(0xffffffffu,source,shift);
        if (lane+shift<32 && other>rank) { rank=other; source=other_source; }
    }
    if (!lane) {
        output[2*tile] = source;
        output[2*tile+1] = rank ? ((rank >> 5) << 5) | (31-(rank&31)) : 0;
    }
}

// A batch descriptor holds the four disjoint arena ranges:
// base byte offset/length, target byte offset/length, table word
// offset/mask, candidate word offset. Each block task is (job, position).
extern "C" __global__ void index_base(const unsigned char* base, u32 size, u64* table, u32 mask, u32 bits) {
    index_position(base,size,table,mask,bits,blockIdx.x*blockDim.x+threadIdx.x);
}
extern "C" __global__ void query_base(const unsigned char* base, u32 base_size,
                                      const unsigned char* target, u32 target_size,
                                      const u64* table, u32 mask, u32 bits, u32* output) {
    query_position(base,base_size,target,target_size,table,mask,bits,output,blockIdx.x*blockDim.x+threadIdx.x);
}
extern "C" __global__ void index_batch(const unsigned char* base, u64* table, const u32* jobs,
                                     const u32* tasks, u32 bits) {
    const u32* job = jobs + 7* tasks[2*blockIdx.x];
    index_position(base+job[0],job[1],table+job[4],job[5],bits,tasks[2*blockIdx.x+1]+threadIdx.x);
}
extern "C" __global__ void query_batch(const unsigned char* base, const unsigned char* target,
                                     const u64* table, const u32* jobs, const u32* tasks,
                                     u32 bits, u32* output) {
    const u32* job = jobs + 7*tasks[2*blockIdx.x];
    query_position(base+job[0],job[1],target+job[2],job[3],table+job[4],job[5],bits,
                   output+job[6],tasks[2*blockIdx.x+1]+threadIdx.x);
}

// Jobs are flattened (source byte offset, output byte offset, length).
// Each output range is disjoint, all source ranges were validated on host.
extern "C" __global__ void restore_batch(const unsigned char* input,
                                         const u32* tasks, unsigned char* output) {
    const u32* task=tasks+3*blockIdx.x;
    const unsigned char* source=input+task[0];
    unsigned char* dest=output+task[1];
    const u32 size=task[2];
    for (u32 pos=threadIdx.x;pos<size;pos+=blockDim.x)
        dest[pos]=source[pos];
}
