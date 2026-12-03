// Single-block read-only descriptor waterfalls. See victory-shader/resource.rs
// (waterfall) and tools/startup/gfx2hlsl.py (waterfall_refusal). Every pass
// removes exactly the lanes it sampled. No other loop effect can be projected
// onto an individual invocation.
struct PixelWaterfalls {
    // table is compute_resource_heap or the root parameter of a bound table.
    struct Access { unsigned key; Inst descriptor_load; bool key_is_bytes; unsigned table; };
    std::map<unsigned,Access> accesses;
    std::map<unsigned,std::vector<unsigned>> poisoned;
    std::set<unsigned> exits, saves, restores;

    static bool readonly_image(const Inst &i) {
        if (i.enc!=Encoding::Image) return false;
        // Use only the existing nonuniform float SRV path. Plain implicit
        // sample has explicit quad-gradient lowering in image_io.
        switch (i.op) {
        case 0: case 1: case 14: // load, load_mip, get_resinfo
        case 32: case 34: case 36: case 39: // sample, sample_d, sample_l, sample_lz
        case 68: case 71: // gather4_l, gather4_lz
            return true;
        default:
            return false;
        }
    }

    void find(Program &p, bool wave32) {
        auto &code=p.code;
        const auto mov=wave32 ? "s_mov_b32" : "s_mov_b64";
        const auto intersect=wave32 ? "s_and_saveexec_b32" : "s_and_saveexec_b64";
        const auto remaining_op=wave32 ? "s_andn2_wrexec_b32" : "s_andn2_wrexec_b64";
        auto idle=[](const Inst &i) {return i.name=="s_waitcnt" || i.name=="s_nop" || i.name=="s_clause";};
        auto pair=[&](unsigned r) {return wave32 ? r<=105 : r<=104 && !(r&1);};
        for (size_t tail=2; tail+1<code.size(); ++tail) {
            auto &retry=code[tail];
            if (!retry.branch() || retry.target()>=retry.pc) continue;
            const size_t head=p.at.at(retry.target());
            // A waterfall attempt reads a lane key, partitions EXEC, accesses
            // an image and removes pending lanes with s_andn2_wrexec. A retry
            // that skips its key read still targets the instruction after it.
            // Other loops, such as uniform counters around local CMPX regions,
            // stay with the generic loop lowering. For an attempt, name the
            // first unproven part of its shape.
            bool reads=false, partitions=false, images=false, updates=false;
            for (size_t j=head ? head-1 : 0;j<tail;++j) {
                reads |= code[j].name=="v_readfirstlane_b32";
                if (j<head) continue;
                partitions |= (code[j].name.substr(0,7)=="v_cmpx_" && code[j].dst==126) ||
                    code[j].name=="s_and_saveexec_b64" || code[j].name=="s_and_saveexec_b32";
                images |= code[j].enc==Encoding::Image;
                updates |= code[j].name==remaining_op;
            }
            if (!reads || !partitions || !images || !updates) continue;
            auto reject=[&](const char *why) { refuse(retry.pc,string("pixel descriptor waterfall: ")+why); };
            const auto &advance=code[tail-1], &restore=code[tail+1];
            if (retry.op!=5 && retry.op!=9) reject("the retry branch does not test the remaining lanes");
            std::vector<size_t> body;
            for (size_t j=head;j<tail-1;++j) if (!idle(code[j])) body.push_back(j);
            if (body.empty() || code[body[0]].name!="v_readfirstlane_b32")
                reject("the backedge does not target the readfirstlane head");
            if (advance.name!=remaining_op || !pair(advance.dst) || advance.src[0]!=advance.dst)
                reject("the retry does not directly follow the s_andn2_wrexec update of the pending lanes");
            if (restore.name!=mov || restore.dst!=126 || !pair(restore.src[0]) || restore.src[0]==advance.dst)
                reject("the exit does not restore a separate EXEC copy");
            if (body.size()<4 || body.size()>6)
                reject("the pass has operations besides the key read, compare, shift, descriptor load and image");
            const size_t load_index=body[body.size()-2];
            const auto &read=code[body[0]], &cmp=code[body[1]], &load=code[load_index], &image=code[body.back()];
            const bool cmpx=(cmp.name=="v_cmpx_eq_i32" || cmp.name=="v_cmpx_eq_u32") && cmp.dst==126;
            const bool compare=(cmp.name=="v_cmp_eq_i32" || cmp.name=="v_cmp_eq_u32") &&
                (cmp.dst==106 || pair(cmp.dst));
            const bool keys_match=(cmp.src[0]==read.dst && cmp.src[1]==read.src[0]) ||
                (cmp.src[1]==read.dst && cmp.src[0]==read.src[0]);
            if (read.src[0]<256 || read.subword || read.dpp_control ||
                (!cmpx && !compare) || !keys_match || cmp.abs || cmp.neg || cmp.scale || cmp.clamp ||
                cmp.subword || cmp.dpp_control || (cmp.wide && (cmp.a&0x7800)))
                reject("the compare does not select the lanes holding the read key");
            size_t next=2;
            const Inst *save=nullptr;
            if (compare) {
                save=&code[body[next++]];
                if (save->pc!=cmp.next || save->name!=intersect || save->src[0]!=cmp.dst || !pair(save->dst))
                    reject("s_and_saveexec does not immediately select the compared lanes");
            }
            if (body.size()!=next+2 && body.size()!=next+3)
                reject("the pass has operations besides the key read, compare, shift, descriptor load and image");
            const Inst *shift=body.size()==next+3 ? &code[body[next]] : nullptr;
            const unsigned offset_reg=shift ? shift->dst : read.dst;
            if (load.enc!=Encoding::Smem || load.op!=3 || load.dst>98 || (load.b>>25)!=offset_reg ||
                !readonly_image(image) ||
                ((image.b>>16)&31)*4!=load.dst)
                reject("the image does not use the descriptor loaded at the read key");
            if (load.b&31) reject("the descriptor byte offset is not 32-byte aligned");
            // The slot or the already shifted byte offset may be the key.
            if (shift && (shift->name!="s_lshl_b32" || shift->dst>105 || shift->src[0]!=read.dst ||
                !(source(*shift,shift->src[1],p.before[body[next]])==Symbol{Symbol::Type::constant,5})))
                reject("the slot key is not shifted to a descriptor byte offset");
            const unsigned width=wave32 ? 1u : 2u;
            auto overlaps=[](unsigned a,unsigned na,unsigned b,unsigned nb) {return a<b+nb && b<a+na;};
            auto clobbers_input=[&](unsigned reg,unsigned count) {
                return overlaps(reg,count,advance.dst,width) || overlaps(reg,count,restore.src[0],width) ||
                    overlaps(reg,count,load.src[0],2);
            };
            if (clobbers_input(read.dst,1) || clobbers_input(load.dst,8) || clobbers_input(offset_reg,1) ||
                overlaps(read.dst,1,load.dst,8) || overlaps(offset_reg,1,load.dst,8))
                reject("the key, descriptor and EXEC copies overlap");
            auto clobbers_key_or_descriptor=[&](unsigned reg) {
                return clobbers_input(reg,width) || overlaps(reg,width,read.dst,1) || overlaps(reg,width,load.dst,8);
            };
            if (compare && clobbers_key_or_descriptor(cmp.dst))
                reject("the compare destination overlaps the key, descriptor or EXEC copies");
            if (save && clobbers_key_or_descriptor(save->dst))
                reject("the s_and_saveexec destination overlaps the key, descriptor or EXEC copies");
            const auto &table=p.before[load_index].at(load.src[0]);
            // A bound table is addressed through its zero-extended 64-bit pointer.
            if (table.type!=Symbol::Type::table || table.value==compute_sampler_heap ||
                (table.value!=compute_resource_heap &&
                 !(p.before[load_index].at(load.src[0]+1)==Symbol{Symbol::Type::constant,0})))
                reject("the descriptor is not read from a bound table or the resource heap");
            // Copies of exactly the entering EXEC must reach both the retry and
            // the restore. No alternate edge may enter past either copy.
            auto anchor=[&](unsigned r)->size_t {
                for (size_t at=head; at;) {
                    const auto &save=code[--at];
                    if (save.name!=mov || save.dst!=r || save.src[0]!=126) continue;
                    if (!GraphicsMaskRegions::preserves_exec(p,at+1,head,r,wave32)) break;
                    for (const auto &edge:code) {
                        if (!edge.branch() || edge.pc==retry.pc) continue;
                        if (edge.target()>save.pc && edge.target()<=restore.pc &&
                            (edge.pc<save.pc || edge.pc>=retry.pc || edge.target()>code[head].pc))
                            reject("a branch enters the loop past an EXEC copy");
                    }
                    return at;
                }
                reject("the pending or restored lanes are not a copy of the entering EXEC");
                return 0;
            };
            const size_t parent=anchor(restore.src[0]), left=anchor(advance.dst);
            saves.insert(code[parent].pc);
            saves.insert(code[left].pc);
            restores.insert(restore.pc);
            auto forget=[&](unsigned pc,unsigned r,unsigned n) {
                for (unsigned j=0;j<n;++j) poisoned[pc].push_back(r+j);
            };
            // Keep the actual saves in the instruction stream. They can have
            // consumers earlier in the shader; only this validated restore
            // is an identity on the original coverage.
            forget(read.pc,read.dst,1);
            if (compare) forget(cmp.pc,cmp.dst,width);
            if (save) forget(save->pc,save->dst,width);
            if (shift && shift->dst!=read.dst) forget(shift->pc,shift->dst,1);
            forget(load.pc,load.dst,8);
            forget(advance.pc,advance.dst,width);
            exits.insert(advance.pc);
            accesses.emplace(image.pc,Access{read.src[0],load,!shift,table.value});
            for (size_t j=head;j<=tail;++j)
                if (code[j].pc!=image.pc) GraphicsMaskRegions::skip_proven(code[j]);
            // The final iteration's uniform descriptor cannot escape the loop
            // as a varying handle. Later genuine loads have a new definition.
            for (size_t j=tail+2;j<code.size();++j)
                for (auto &sym:p.before[j]) if (sym.type==Symbol::Type::indexed_descriptor && sym.definition==load.pc)
                    sym.type=Symbol::Type::unbound;
        }
    }
};
