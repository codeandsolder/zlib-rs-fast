"""OpenCL runtime and hybrid Zstd benchmark; Linux, trusted local CAS samples.

OpenCL 1.2 bindings via ctypes, no Python-side GPU compiler or third-party
runtime. Hybrid kernels are read from the pinned MIT AMDcompressor checkout.
The host passes validated exact-length standard Zstd sequences to libzstd.
"""
import ctypes as C
import mmap
import sys
import time
from pathlib import Path

P = C.c_void_p
U = C.c_uint32
I = C.c_int32
N = C.c_size_t
L = C.c_uint64
CHUNK = 262144
SUB = 32768
SLICES = 8
cl = C.CDLL("libOpenCL.so.1")
z = C.CDLL("libzstd.so.1")

def bind(lib, name, result, *args):
    f = getattr(lib, name)
    f.restype = result
    f.argtypes = args
    return f

platforms = bind(cl, "clGetPlatformIDs", I, U, P, P)
devices = bind(cl, "clGetDeviceIDs", I, P, L, U, P, P)
info = bind(cl, "clGetDeviceInfo", I, P, U, N, P, P)
create_context = bind(cl, "clCreateContext", P, P, U, P, P, P, P)
create_queue = bind(cl, "clCreateCommandQueue", P, P, P, L, P)
create_program = bind(cl, "clCreateProgramWithSource", P, P, U, P, P, P)
build = bind(cl, "clBuildProgram", I, P, U, P, C.c_char_p, P, P)
build_info = bind(cl, "clGetProgramBuildInfo", I, P, P, U, N, P, P)
create_kernel = bind(cl, "clCreateKernel", P, P, C.c_char_p, P)
create_buffer = bind(cl, "clCreateBuffer", P, P, L, N, P, P)
set_arg = bind(cl, "clSetKernelArg", I, P, U, N, P)
ndrange = bind(cl, "clEnqueueNDRangeKernel", I, P, P, U, P, P, P, U, P, P)
write = bind(cl, "clEnqueueWriteBuffer", I, P, P, U, N, N, P, U, P, P)
read = bind(cl, "clEnqueueReadBuffer", I, P, P, U, N, N, P, U, P, P)
mapping = bind(cl, "clEnqueueMapBuffer", P, P, P, U, L, N, N, U, P, P, P)
unmap = bind(cl, "clEnqueueUnmapMemObject", I, P, P, P, U, P, P)
finish = bind(cl, "clFinish", I, P)
release_mem = bind(cl, "clReleaseMemObject", I, P)
release_kernel = bind(cl, "clReleaseKernel", I, P)
release_program = bind(cl, "clReleaseProgram", I, P)
release_queue = bind(cl, "clReleaseCommandQueue", I, P)
release_context = bind(cl, "clReleaseContext", I, P)
compress = bind(z, "ZSTD_compress", N, P, N, P, N, I)
decompress = bind(z, "ZSTD_decompress", N, P, N, P, N)
bound = bind(z, "ZSTD_compressBound", N, N)
iserr = bind(z, "ZSTD_isError", U, N)
errname = bind(z, "ZSTD_getErrorName", C.c_char_p, N)
newctx = bind(z, "ZSTD_createCCtx", P)
freectx = bind(z, "ZSTD_freeCCtx", N, P)
reset = bind(z, "ZSTD_CCtx_reset", N, P, U)
param = bind(z, "ZSTD_CCtx_setParameter", N, P, I, I)
sequences = bind(z, "ZSTD_compressSequences", N, P, P, N, P, N, P, N)

def check(code):
    if code != 0:
        raise RuntimeError(f"OpenCL error {code}")

def zcheck(code):
    if iserr(code):
        raise RuntimeError(errname(code).decode())
    return code

def ptr(buf):
    if isinstance(buf, bytes):
        return C.cast(C.c_char_p(buf), P)
    return C.cast(buf, P)

class Runtime:
    def __init__(self):
        count = U()
        check(platforms(0, None, C.byref(count)))
        ps = (P * count.value)()
        check(platforms(count, ps, None))
        for p in ps:
            ds = (P * 32)()
            n = U()
            if devices(p, 4, len(ds), ds, C.byref(n)) == 0 and n.value:
                self.device = P(ds[0])
                break
        else:
            raise RuntimeError("no OpenCL GPU")
        name = C.create_string_buffer(1024)
        check(info(self.device, 0x102B, len(name), name, None))
        print("OpenCL device:", name.value.decode(), file=sys.stderr)
        err = I()
        self.ctx = create_context(None, 1, C.byref(self.device), None, None, C.byref(err))
        check(err.value)
        self.q = create_queue(self.ctx, self.device, 0, C.byref(err))
        check(err.value)
        self.allocations = []
        self.kernels = []
        self.programs = []

    def program(self, source):
        data = source.encode()
        src = C.c_char_p(data)
        size = N(len(data))
        err = I()
        p = create_program(self.ctx, 1, C.byref(src), C.byref(size), C.byref(err))
        check(err.value)
        self.programs.append(p)
        rc = build(p, 1, C.byref(self.device), b"-cl-std=CL1.2", None, None)
        if rc:
            n = N()
            check(build_info(p, self.device, 0x1183, 0, None, C.byref(n)))
            log = C.create_string_buffer(n.value)
            check(build_info(p, self.device, 0x1183, n, log, None))
            raise RuntimeError(log.value.decode())
        return p

    def kernel(self, program, name):
        err = I()
        k = create_kernel(program, name.encode(), C.byref(err))
        check(err.value)
        self.kernels.append(k)
        return k

    def buffer(self, size, flags=1, host=None):
        err = I()
        b = create_buffer(self.ctx, flags, size, host, C.byref(err))
        check(err.value)
        self.allocations.append(b)
        return b

    def run(self, kernel, groups, local, *args):
        for i, arg in enumerate(args):
            check(set_arg(kernel, i, C.sizeof(arg), C.byref(arg)))
        glob = N(groups * local)
        loc = N(local)
        check(ndrange(self.q, kernel, 1, None, C.byref(glob), C.byref(loc), 0, None, None))

    def put(self, b, data, size=None):
        check(write(self.q, b, 1, 0, len(data) if size is None else size,
                    ptr(data), 0, None, None))

    def get(self, b, data, size):
        if size:
            check(read(self.q, b, 1, 0, size, ptr(data), 0, None, None))

    def map(self, b, size, flags):
        err = I()
        p = mapping(self.q, b, 1, flags, 0, size, 0, None, None, C.byref(err))
        check(err.value)
        return p

    def unmap(self, b, p):
        check(unmap(self.q, b, p, 0, None, None))

    def close(self):
        check(finish(self.q))
        for k in self.kernels:
            check(release_kernel(k))
        for b in self.allocations:
            check(release_mem(b))
        for p in self.programs:
            check(release_program(p))
        check(release_queue(self.q))
        check(release_context(self.ctx))

XOR = """
__kernel void transform(__global const uint *a, __global uint *b, uint n) {
    uint i=get_global_id(0);
    if(i<n) b[i]=a[i]^0xa5a5a5a5u;
}
"""

def timings():
    return time.perf_counter(), time.process_time()

def elapsed(t):
    return tuple((v-u)*1000 for u,v in zip(t,timings()))

def transform(data, width, rounds):
    total = len(data)
    blocks = [data[i:i+width].ljust(width,b"\0") for i in range(0,total,width)]
    print("mode,round,batch_bytes,raw_bytes,padded_bytes,batches,wall_ms,cpu_ms,alias")
    for mode in ("resident","copy","mapped","imported"):
        r = Runtime()
        p = r.program(XOR)
        k = r.kernel(p,"transform")
        mem = []
        addresses = []
        if mode == "imported":
            for _ in range(2):
                m = mmap.mmap(-1,width)
                addresses.append(C.addressof(C.c_char.from_buffer(m)))
                mem.append(m)
            a,b = [r.buffer(width,1|8,P(addr)) for addr in addresses]
        else:
            flags = 1 | (16 if mode=="mapped" else 0)
            a,b = [r.buffer(width,flags) for _ in range(2)]
        r.put(a,blocks[0])
        out = C.create_string_buffer(width)
        alias = True if mode=="imported" else None
        for rnd in range(-1,rounds):
            t=timings()
            for v in blocks:
                if mode=="copy":
                    r.put(a,v)
                elif mode in ("mapped","imported"):
                    m=r.map(a,width,4)
                    if mode=="imported": alias &= m==addresses[0]
                    C.memmove(m,v,width)
                    r.unmap(a,m)
                r.run(k,width//4//256,256,P(a),P(b),U(width//4))
                if mode=="resident":
                    check(finish(r.q))
                    if rnd<0:
                        r.get(b,out,width)
                        expected=blocks[0].translate(bytes(x^165 for x in range(256)))
                        assert out.raw==expected
                elif mode=="copy":
                    r.get(b,out,width)
                    if rnd<0: assert out.raw==v.translate(bytes(x^165 for x in range(256)))
                else:
                    m=r.map(b,width,1)
                    if mode=="imported":alias &= m==addresses[1]
                    if rnd<0:
                        assert C.string_at(m,width)==v.translate(bytes(x^165 for x in range(256)))
                    r.unmap(b,m)
                    check(finish(r.q))
            wall,cpu=elapsed(t)
            if rnd>=0:
                print(f"{mode},{rnd},{width},{total},{width*len(blocks)},{len(blocks)},{wall:.3f},{cpu:.3f},{alias}",flush=True)
        r.close()
        for m in mem:m.close()

# Transform the existing MIT match kernels to accept true subchunk lengths;
# this avoids false matches extending into padded tails in batched CAS inputs.
# The appended kernel assembles the matched sequences into compact per-frame
# ZSTD_Sequence arrays (offset, litLength, matchLength, rep).
ASSEMBLE = """
__kernel void assemble(__global const uint *meta,
                       __global const uint *seqs,
                       __global uint *out,
                       __global uint *frame_meta,
                       __global volatile uint *cursor,
                       uint nslices) {
    uint frame=get_group_id(0), lane=get_local_id(0);
    uint first=frame*64;
    __local uint counts[64], starts[64], carry[64], base;
    if(lane==0) {
        uint total=0, trailing=0;
        for(uint i=0;i<64;i++){
            uint s=first+i, n=meta[s];
            starts[i]=total; counts[i]=n; carry[i]=trailing;
            total+=n;
            trailing=n?meta[2*nslices+s]:trailing+meta[2*nslices+s];
        }
        base=atomic_add(cursor,total);
        frame_meta[2*frame]=base;
        frame_meta[2*frame+1]=total;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint i=0;i<64;i++){
        uint src=3*meta[nslices+first+i];
        for(uint j=lane;j<counts[i];j+=get_local_size(0)){
            uint a=src+3*j,b=4*(base+starts[i]+j);
            out[b]=seqs[a+2];
            out[b+1]=seqs[a]+(j==0?carry[i]:0);
            out[b+2]=seqs[a+1]+3;
            out[b+3]=0;
        }
    }
}
"""

def hybrid(paths,kernel_file,cap,rounds):
    frames=[data[i:i+CHUNK] for p in paths for data in [p.read_bytes()] for i in range(0,len(data),CHUNK)]
    raw=sum(map(len,frames)); n=len(frames)
    source=kernel_file.read_text()
    old="""uint this_chunk_size = chunk_size;
    if (chunk_start + this_chunk_size > total_input_size) {
        this_chunk_size = total_input_size - (uint)chunk_start;
    }"""
    old2="""uint this_chunk_size = chunk_size;
        if (chunk_start + this_chunk_size > total_input_size) {
            this_chunk_size = total_input_size - (uint)chunk_start;
        }"""
    assert old in source and old2 in source
    source=source.replace("uint total_input_size)", "uint total_input_size, __global const uint *lengths)")
    source=source.replace(old,"uint this_chunk_size = lengths[chunk_idx];").replace(old2,"uint this_chunk_size = lengths[chunk_idx];")
    r=Runtime()
    program=r.program(source+ASSEMBLE)
    k1=r.kernel(program,"zstd_build_cands");k2=r.kernel(program,"zstd_parse_seqs");k3=r.kernel(program,"assemble")
    nb=cap*8; ns=nb*8; maxseq=cap*CHUNK//3
    inp=r.buffer(cap*CHUNK); cand=r.buffer(cap*CHUNK*4)
    scratch=r.buffer(maxseq*12); meta=r.buffer(ns*12); compact=r.buffer(maxseq*12)
    cursor=r.buffer(4); lengths=r.buffer(nb*4); out=r.buffer(maxseq*16); fm=r.buffer(cap*8); cursor2=r.buffer(4)
    hmeta=(U*(cap*2))(); hout=C.create_string_buffer(maxseq*16)
    zero=(U*1)(0); enc=C.create_string_buffer(bound(CHUNK)); dec=C.create_string_buffer(CHUNK)
    ctx=newctx()
    if not ctx: raise RuntimeError("zstd context allocation")
    zcheck(param(ctx,100,1)); zcheck(param(ctx,1009,1)) # validate sequence bounds
    zcheck(param(ctx,1008,0)); zcheck(param(ctx,105,3))
    print("mode,cap,round,raw_bytes,frames,stored_bytes,wall_ms,cpu_ms,gpu_wall_ms,gpu_cpu_ms,entropy_wall_ms,entropy_cpu_ms,sequence_bytes")
    try:
        # CPU baseline on identical frame boundaries.
        for mode in ("cpu","hybrid"):
            for rnd in range(-1,rounds):
                t=timings(); stored=32*len(paths); gpu_wall=gpu_cpu=ent_wall=ent_cpu=seq_bytes=0
                for j in range(0,n,cap):
                    batch=frames[j:j+cap]; count=len(batch)
                    if mode=="hybrid":
                        g=timings()
                        padded=b"".join(v.ljust(CHUNK,b"\0") for v in batch)
                        sizes=(U*(count*8))(*(max(0,min(SUB,len(v)-i*SUB)) for v in batch for i in range(8)))
                        r.put(inp,padded);r.put(lengths,sizes,C.sizeof(sizes))
                        r.put(cursor,zero,4);r.put(cursor2,zero,4)
                        r.run(k1,count*8,256,P(inp),P(cand),U(SUB),U(count*8),U(len(padded)),P(lengths))
                        r.run(k2,count*64,32,P(inp),P(scratch),P(meta),P(cand),P(compact),P(cursor),U(SUB),U(count*64),U(8|(16<<8)),U(len(padded)),P(lengths))
                        r.run(k3,count,64,P(meta),P(compact),P(out),P(fm),P(cursor2),U(count*64))
                        r.get(fm,hmeta,count*8)
                        total=sum(hmeta[2*i+1] for i in range(count))
                        assert total<=maxseq
                        r.get(out,hout,total*16)
                        gw,gc=elapsed(g);gpu_wall+=gw;gpu_cpu+=gc;seq_bytes+=total*16
                    e=timings()
                    for i,v in enumerate(batch):
                        if mode=="cpu":
                            size=zcheck(compress(enc,len(enc),ptr(v),len(v),1))
                        else:
                            base,cnt=hmeta[2*i],hmeta[2*i+1]
                            assert base+cnt<=total
                            zcheck(reset(ctx,1))
                            size=zcheck(sequences(ctx,enc,len(enc),P(C.addressof(hout)+base*16),cnt,ptr(v),len(v)))
                        stored+=min(size,len(v))+8
                        if rnd<0:
                            got=zcheck(decompress(dec,len(dec),enc,size))
                            assert got==len(v) and dec.raw[:got]==v
                    ew,ec=elapsed(e);ent_wall+=ew;ent_cpu+=ec
                wall,cpu=elapsed(t)
                if rnd>=0:
                    print(f"{mode},{cap},{rnd},{raw},{n},{stored},{wall:.3f},{cpu:.3f},{gpu_wall:.3f},{gpu_cpu:.3f},{ent_wall:.3f},{ent_cpu:.3f},{seq_bytes}",flush=True)
    finally:
        zcheck(freectx(ctx));r.close()

if __name__=="__main__":
    mode,manifest,dim,rounds,*extra=sys.argv[1:]
    paths=[Path(p) for p in Path(manifest).read_text().splitlines()]
    if mode=="transform":
        transform(b"".join(p.read_bytes() for p in paths),int(dim)*1024*1024,int(rounds))
    elif mode=="hybrid":
        hybrid(paths,Path(extra[0]),int(dim),int(rounds))
    else:
        raise ValueError(mode)
