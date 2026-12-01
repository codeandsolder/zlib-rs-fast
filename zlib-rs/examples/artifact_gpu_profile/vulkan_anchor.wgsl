// Whole-reference sparse anchor search. Offset-only atomic slots allow this
// layout on GPUs without 64-bit storage atomics. Every candidate is verified
// and extended by the common CPU parser.
@group(0) @binding(0) var<storage, read> bases: array<u32>;
@group(0) @binding(1) var<storage, read> targets: array<u32>;
@group(0) @binding(2) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(4) var<storage, read> tasks: array<u32>;
@group(0) @binding(5) var<storage, read_write> results: array<u32>;
var<workgroup> ranks: array<u32,256>;
var<workgroup> sources: array<u32,256>;

fn bw(p:u32)->u32 {
    let a = bases[p/4u];
    let shift = (p&3u)*8u;
    if shift==0u {return a;}
    return (a>>shift)|(bases[p/4u+1u]<<(32u-shift));
}
fn tw(p:u32)->u32 {
    let a = targets[p/4u];
    let shift = (p&3u)*8u;
    if shift==0u {return a;}
    return (a>>shift)|(targets[p/4u+1u]<<(32u-shift));
}
fn bh(p:u32)->u32 {
    var h = bw(p)*0x9e3779b1u;
    h=(h^bw(p+4u))*0x85ebca6bu;
    h=(h^bw(p+8u))*0xc2b2ae35u;
    h=(h^bw(p+12u))*0x27d4eb2du;
    return h^(h>>16u);
}
fn th(p:u32)->u32 {
    var h=tw(p)*0x9e3779b1u;
    h=(h^tw(p+4u))*0x85ebca6bu;
    h=(h^tw(p+8u))*0xc2b2ae35u;
    h=(h^tw(p+12u))*0x27d4eb2du;
    return h^(h>>16u);
}
fn beq(a:u32,b:u32)->bool {
    return bw(a)==bw(b)&&bw(a+4u)==bw(b+4u)&&bw(a+8u)==bw(b+8u)&&bw(a+12u)==bw(b+12u);
}
fn span(a:u32,b:u32,limit:u32)->u32 {
    if limit<16u {return 0u;}
    if bw(a)!=tw(b)||bw(a+4u)!=tw(b+4u)||bw(a+8u)!=tw(b+8u)||bw(a+12u)!=tw(b+12u) {return 0u;}
    var n=16u;
    while n+4u<=limit {
        if bw(a+n)!=tw(b+n) {break;}
        n+=4u;
    }
    while n<limit {
        if ((bw(a+n)^tw(b+n))&255u)!=0u {break;}
        n+=1u;
    }
    return n;
}
@compute @workgroup_size(256)
fn index_batch(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let task=group.y*32768u+group.x;
    if task>=arrayLength(&tasks)/2u {return;}
    let job=tasks[2u*task]*8u;
    let pos=tasks[2u*task+1u]+lane;
    let size=jobs[job+1u];
    if pos>=size||size-pos<16u {return;}
    let base=jobs[job];
    let bits=jobs[job+7u];
    let h=bh(base+pos);
    if (h&((1u<<bits)-1u))!=0u {return;}
    let bucket=h>>bits;
    var duplicates=0u;
    for(var probe=0u;probe<8u;probe+=1u){
        let slot=jobs[job+4u]+((bucket+probe)&jobs[job+5u]);
        let old=atomicCompareExchangeWeak(&table[slot],0u,pos+1u);
        if old.exchanged {return;}
        if old.old_value!=0u && beq(base+pos,base+old.old_value-1u){
            duplicates+=1u;
            if duplicates==2u {return;}
        }
    }
}
@compute @workgroup_size(256)
fn query_batch(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let task=group.y*32768u+group.x;
    if task>=arrayLength(&tasks)/2u {return;}
    let job=tasks[2u*task]*8u;
    let pos=tasks[2u*task+1u]+lane;
    let base=jobs[job];
    let bs=jobs[job+1u];
    let target_base=jobs[job+2u];
    let ts=jobs[job+3u];
    let bits=jobs[job+7u];
    let tile_lane=lane&31u;
    let tile_pos=pos-tile_lane;
    // Cooperative aligned-run shortcut, like the CUDA warp path.
    if tile_lane==0u {
        var same=0u;
        if tile_pos<bs&&tile_pos<ts {
            same=span(base+tile_pos,target_base+tile_pos,min(64u,min(bs-tile_pos,ts-tile_pos)));
        }
        ranks[lane]=same;
    }
    workgroupBarrier();
    let same=ranks[lane-tile_lane];
    // Ensure every lane has read the shortcut before reusing ranks.
    workgroupBarrier();
    var best=0u;
    var source=0u;
    if same==64u {
        if tile_lane==0u {best=64u;source=pos;}
    } else if pos<ts&&ts-pos>=16u {
        if pos<bs {
            best=span(base+pos,target_base+pos,min(64u,min(bs-pos,ts-pos)));
            source=pos;
        }
        if best<64u {
            let h=th(target_base+pos);
            if (h&((1u<<bits)-1u))==0u {
                let bucket=h>>bits;
                for(var probe=0u;probe<8u;probe+=1u){
                    let entry=atomicLoad(&table[jobs[job+4u]+((bucket+probe)&jobs[job+5u])]);
                    if entry==0u {break;}
                    let offset=entry-1u;
                    let n=span(base+offset,target_base+pos,min(64u,min(bs-offset,ts-pos)));
                    if n>best {best=n;source=offset;}
                    if best==64u {break;}
                }
            }
        }
    }
    ranks[lane]=select(0u,(best<<5u)|(31u-tile_lane),best!=0u);
    sources[lane]=source;
    workgroupBarrier();
    if tile_lane==0u && tile_pos<ts {
        var rank=0u;
        var chosen=0u;
        for(var i=0u;i<32u;i+=1u){
            if ranks[lane+i]>rank {rank=ranks[lane+i];chosen=sources[lane+i];}
        }
        let output=jobs[job+6u]+2u*(tile_pos/32u);
        results[output]=chosen;
        results[output+1u]=select(0u,(rank&0xffffffe0u)|(31u-(rank&31u)),rank!=0u);
    }
}
