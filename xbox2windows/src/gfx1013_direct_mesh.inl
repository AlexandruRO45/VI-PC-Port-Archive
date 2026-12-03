static void mesh_offen_raw_load(DirectCompute &alu, const Inst &i, const State &state, unsigned count) {
    if (i.dst + count > 256)
        refuse(i.pc, "direct buffer data overflow");
    const unsigned base = ((i.b >> 16) & 31) * 4;
    const auto &low = state.at(base);
    string handle;
    if (low.type == Symbol::Type::root_address) {
        if (!alu.raw_root_descriptor(state, base))
            refuse(i.pc, "unsupported raw root buffer descriptor or offset");
        // Mesh86 materializes the guest root address as a bounded raw SRV.
        // A short view can still provide the first DWORDs of a vector load.
        handle = alu.root_buffer_handle(low.value, 4);
    } else {
        if (low.type != Symbol::Type::descriptor)
            refuse(i.pc, "unproven mesh raw buffer descriptor");
        const auto kind = state.at(base+1).type == Symbol::Type::zero_stride_word ?
            ComputeViewKind::byte_window_srv : ComputeViewKind::raw_vector_srv;
        handle = alu.resource(i, state, base, kind, 4);
    }

    auto &ir = alu.ir;
    auto address = alu.read(256 + (i.b & 255));
    string no_wrap = "true";
    const auto add_offset = [&](const string &offset) {
        const auto sum = ir.binary("add", address, offset);
        const auto fits = alu.cmp("uge", sum, address);
        no_wrap = no_wrap == "true" ? fits : ir.value("and i1 " + no_wrap + ", " + fits);
        address = sum;
    };
    if (i.a & 0xfff)
        add_offset(to_string(i.a & 0xfff));
    if ((i.b >> 24) != 128)
        add_offset(alu.operand32(i, i.b >> 24));
    const auto aligned = ir.binary("and", address, "4294967292");

    const auto dimensions = alu.texture_dimensions(handle, "undef");
    const auto bytes = ir.value("extractvalue %dx.types.Dimensions " + dimensions + ", 0");
    const auto inside = alu.cmp("ult", aligned, bytes);
    const auto valid = no_wrap == "true" ? inside : ir.value("and i1 " + no_wrap + ", " + inside);
    const auto available = ir.binary("sub", bytes, aligned);
    const auto result = alu.load_buffer(handle, alu.select(valid, aligned, bytes), true, count);
    // Raw vector reads check bounds per DWORD. Keep the in-range prefix of a
    // read at the end of a view, and zero each unavailable component.
    for (unsigned j = 0; j < count; ++j) {
        const auto fits = alu.cmp("uge", available, to_string(4*(j+1)));
        const auto in_bounds = ir.value("and i1 " + valid + ", " + fits);
        const auto word = ir.value("extractvalue %dx.types.ResRet.i32 " + result + ", " + to_string(j));
        alu.vector_write(256 + i.dst + j, alu.select(in_bounds, word, "0"));
    }
}

// RDNA2 merged-wave mesh entry, GS_ALLOC_REQ and EXP encoding. The slot-57
// exchange proof is also described in tools/startup/gfx2hlsl.py:mesh_skeleton.
// The desktop MS writes lane-indexed vertices and triangle indices directly.
NativeComputeShader lower_mesh(const string &code, const MeshStageLayout &layout,
                               const GuestShaderStage *reflected = nullptr,
                               const D3D12_ROOT_SIGNATURE_DESC1 &root = {}) {
    if (!layout.threads || layout.threads > 128 || !layout.max_vertices || layout.max_vertices > 256 ||
        !layout.max_primitives || layout.max_primitives > 256 || layout.topology != 2 ||
        code.empty() || code.size() % 4)
        refuse(0,"unsupported mesh group, output dimensions or topology");
    Program program;
    // This subset has a single forward path after the proven exchange.
    // The shared ALU's SGPR provenance lookup uses the current state.
    program.graphics_wave64=!layout.wave32;
    program.before.emplace_back();
    for (auto &s : program.before.front()) s.type=Symbol::Type::unbound;
    Emit emitter{{},program,root};
    DirectCompute alu{emitter, translation_options()};
    // A container stage reflects its table records; an IDXEN raw load takes its record stride from them.
    alu.graphics_interface=reflected;
    // The mesh tracks which half of a VGPR a 16-bit write defined: a mixed
    // f16 fma writes one half, and a later read may consume the whole word
    // only when both halves have been written.
    alu.graphics_half_writes=true;
    GuestShaderStage fixed_outputs{};
    fixed_outputs.output_signature.push_back({"SV_Position",0,1,3,0,15,15});
    GraphicsStage graphics{reflected ? *reflected : fixed_outputs,alu,false};
    auto &ir = alu.ir;
    ir.mesh_vertices = layout.max_vertices;
    ir.mesh_primitives = layout.max_primitives;
    auto thread = ir.invoke("i32","flattenedThreadIdInGroup.i32",96,{},"nounwind readnone");
    const unsigned width = layout.wave32 ? 32 : 64;
    const auto wave_lane = ir.binary("and",thread,to_string(width-1));
    const auto wave_number = ir.binary("lshr",thread,layout.wave32 ? "5" : "6");
    static constexpr unsigned vcc_words=0x70000000, vcc_nonempty=vcc_words+2;
    alu.graphics_input = [&](unsigned r) -> string {
        refuse(alu.graphics_pc,"unproven mesh entry register " + to_string(r));
    };
    // RDNA2 ISA, Initial Wave State (ES+GS): only WaveInSubgroup in s3[27:24]
    // has a desktop equivalent here. A whole-word read would also expose GS
    // counts and launch state. TGID enables and thread-ID VGPRs belong to CS.
    auto entry_wave_info = [&](const Inst &i) -> string {
        if (i.dst>=106 || alu.graphics_registers.count(3)) return {};
        if (i.name=="s_bfe_u32" && i.src[0]==3) {
            const auto field=constant32(i,i.src[1]);
            if (!field) return alu.graphics_input(3);
            const unsigned offset=*field&31, count=(*field>>16)&127;
            if (offset<24 || offset>=28 || !count || count>28-offset)
                return alu.graphics_input(3);
            if (offset==24 && count==4) return wave_number;
            const auto bits=offset==24 ? wave_number : ir.binary("lshr",wave_number,to_string(offset-24));
            return ir.binary("and",bits,to_string((1u<<count)-1));
        }
        if (i.name=="s_and_b32" && (i.src[0]==3 || i.src[1]==3)) {
            const auto mask=constant32(i,i.src[i.src[0]==3 ? 1 : 0]);
            if (!mask || (*mask&~0x0f000000u)) return alu.graphics_input(3);
            const auto bits=ir.binary("shl",wave_number,"24");
            return *mask==0x0f000000u ? bits : ir.binary("and",bits,to_string(*mask));
        }
        return {};
    };
    alu.after_graphics_write = [&](unsigned r) {
        if (r<106) program.before.front()[r].type=alu.graphics_registers.at(r).empty() ?
            Symbol::Type::unbound : Symbol::Type::unknown;
        else if (r==106 || r==107) {
            alu.write(vcc_words,{}); alu.write(vcc_words+1,{}); alu.write(vcc_nonempty,{});
        }
    };
    auto &state=program.before.front();
    auto inputs=layout.root_inputs;
    auto heap=layout.resource_heap_sgpr;
    if (reflected) {
        // The ES+GS ABI has at most 32 user words after the eight system
        // words. FSSM gives individual user-data spans, not a CS system tail.
        for (const auto &input : reflected->inputs) {
            if (input.type!=0 && input.type!=1 && input.type!=3 && input.type!=5) continue;
            const unsigned at=input.user_data, count=input.sgpr_count;
            if (!count || at>=32 || count>32-at ||
                (input.type==1 && (count!=2 || input.offset_dwords)) ||
                ((input.type==3 || input.type==5) && count!=1))
                refuse(0,"invalid FSSM mesh user-data range or width");
            const auto sgpr=reflected->physical_user_sgpr(at);
            if (input.type==5) {
                if (heap) refuse(0,"duplicate mesh resource heap");
                heap=sgpr;
            } else
                inputs.push_back({sgpr,input.root_parameter,input.type==0 ? count : 0,input.type==1});
        }
    }
    for (const auto &input : inputs) {
        const auto at=input.sgpr, param=input.root_parameter, count=input.constant_count;
        if (at<8 || at>=106 || count>106-at || param>=16)
            refuse(0,"mesh root input outside user SGPR range");
        if (!reflected || root.NumParameters) {
            if (param>=root.NumParameters) refuse(0,"missing mesh root parameter");
            const auto &binding=root.pParameters[param];
            if (input.root_address ? binding.ParameterType!=D3D12_ROOT_PARAMETER_TYPE_SRV :
                count ? (binding.ParameterType!=D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS ||
                         binding.Constants.Num32BitValues!=count) :
                        binding.ParameterType!=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
                refuse(0,"mesh root parameter kind or size disagrees with entry");
        }
        if (input.root_address) {
            if (count || at+1>=106 || state[at].type!=Symbol::Type::unbound || state[at+1].type!=Symbol::Type::unbound)
                refuse(0,"invalid mesh root address pair");
            state[at]={Symbol::Type::root_address,param,0};
            state[at+1]={Symbol::Type::root_address,param,1};
        } else if (!count) {
            const Symbol table{Symbol::Type::table,param};
            if (state[at].type!=Symbol::Type::unbound && !(state[at]==table))
                refuse(0,"overlapping mesh entry table");
            state[at]=table;
        } else {
            for (unsigned j=0;j<count;++j) {
                if (state[at+j].type!=Symbol::Type::unbound) refuse(0,"overlapping mesh entry constants");
                state[at+j]={};
            }
            emitter.result.constants.push_back({param,at,count});
        }
    }
    if (heap) {
        if (*heap<8 || *heap>=106 || state[*heap].type!=Symbol::Type::unbound) refuse(0,"invalid mesh resource heap SGPR");
        state[*heap]={Symbol::Type::table,compute_resource_heap};
    }
    alu.initialize_constants();
    // Proofs belong to reaching SSA values, so moves (including a proven
    // uniform READFIRSTLANE) keep the proof and an overwrite loses it.
    // The runtime evaluates ((root >> shift) & mask) + base on the CPU.
    // Refer only to entry constants, whose recorded values it can validate.
    struct RootBits {
        MeshHeapRead selector;
        string root;
        bool scaled{};
    };
    std::map<string,RootBits> root_values;
    std::map<unsigned,RootBits> heap_fetches;
    std::set<string> heap_entry_offsets;
    std::map<unsigned,string> texture_heap_fetches;
    // The heap slot an eight-dword descriptor fetch read, by the pc of that fetch.
    std::map<unsigned,string> heap_descriptor_slots;
    // The same slot when the fetch offset was a compile-time constant.
    std::map<unsigned,unsigned> heap_descriptor_slot_values;
    // The fetch's byte index when it was a compile-time constant; a fixed s_load folds it into
    // each destination symbol's offset, so the word index is relative to this base.
    std::map<unsigned,unsigned> heap_descriptor_slot_offsets;
    // Values known to be constants, keyed by the SSA text an SGPR holds.
    std::map<string,unsigned> known_words;
    const auto constant_word=[&](const string &text)->std::optional<unsigned> {
        if (const auto known=known_words.find(text); known!=known_words.end()) return known->second;
        if (text.empty() || text.find_first_not_of("0123456789")!=string::npos) return {};
        try {
            const auto value=std::stoull(text);
            if (value<=UINT32_MAX) return static_cast<unsigned>(value);
        } catch (const std::exception&) {}
        return {};
    };
    // heap_tokens: the heap descriptor loads at a byte offset in heap_entry_offsets (a multiple of the 32-byte
    // descriptor size), by pc, with that offset.
    if (layout.heap_tokens && !layout.validate_uint_heap_reads)
        refuse(0,"mesh heap tokens require validated heap reads");
    std::map<unsigned,string> token_fetches;
    // The heap slot of a token fetch at byte address `at` (MeshHeapTokens): base + id when the token holds the magic, an
    // id below count and that id's kind has the one-channel 32-bit typed buffer bit, else the null slot, counting the
    // miss once per wave. Every value is uniform (scalar address), so the slot is too.
    auto heap_token_slot=[&](const string &at) {
        auto &tokens=emitter.result.mesh_heap_tokens;
        if (!tokens) tokens=MeshHeapTokens{emitter.srv++,emitter.srv++,emitter.uav++,0};
        ++tokens->reads;
        // 16: the module reads raw buffers (the token memory and the kind table); 0x10000: a UAV (the miss counter)
        // outside the compute and pixel stages; 0x40000000: ResourceDescriptorHeap. The validator checks all three.
        ir.features|=16|0x10000|0x40000000;
        const auto words=ir.handle({2,1,13,0,0,16});
        const auto row=ir.invoke("%dx.types.CBufRet.i32","cbufferLoadLegacy.i32",59,
                                 {{"%dx.types.Handle",words},{"i32","0"}},"nounwind readonly");
        const auto word=[&](unsigned j) { return ir.value("extractvalue %dx.types.CBufRet.i32 "+row+", "+to_string(j)); };
        const auto base=word(0), count=word(1), null=word(2);
        const auto load_word=[&](const string &h,const string &address) {
            return ir.value("extractvalue %dx.types.ResRet.i32 "+alu.load_buffer(h,address,true,1)+", 0");
        };
        const auto memory=ir.handle({0,tokens->token_srv,11}), kinds=ir.handle({0,tokens->kinds_srv,11});
        const auto magic=load_word(memory,at), id=load_word(memory,ir.binary("add",at,"4"));
        const auto in_range=alu.cmp("ult",id,count);
        const auto clamped=alu.select(in_range,id,ir.binary("sub",count,"1"));
        const auto kind=load_word(kinds,ir.binary("shl",clamped,"2"));
        auto valid=ir.value("and i1 "+alu.cmp("eq",magic,to_string(heap_token_magic))+", "+in_range);
        // A bit test, not equality: one view id may carry other kind bits as well (raw views, #3631).
        const auto typed=ir.binary("and",kind,to_string(heap_token_r32_uint_buffer));
        valid=ir.value("and i1 "+valid+", "+alu.cmp("ne",typed,"0"));
        ir.uses_wave=true;
        const auto first_lane=ir.invoke("i1","waveIsFirstLane",110,{},"nounwind");
        const auto missed=ir.value("and i1 "+ir.value("xor i1 "+valid+", true")+", "+first_lane);
        const auto tag=to_string(alu.label_number++);
        ir.body<<"  br i1 "<<missed<<", label %meshTokenMiss"<<tag<<", label %meshTokenMissEnd"<<tag<<"\nmeshTokenMiss"
               <<tag<<":\n";
        ir.invoke("i32","atomicBinOp.i32",78,
                  {{"%dx.types.Handle",ir.handle({1,tokens->miss_uav,11})},{"i32","0"},{"i32","0"},{"i32","undef"},
                   {"i32","undef"},{"i32","1"}},"nounwind");
        ir.body<<"  br label %meshTokenMissEnd"<<tag<<"\nmeshTokenMissEnd"<<tag<<":\n";
        return alu.select(valid,ir.binary("add",base,id),null);
    };
    if (layout.validate_uint_heap_reads) {
        for (const auto &block : emitter.result.constants)
            for (unsigned j=0;j<block.count;++j) {
                const auto root_word=alu.read(block.first_sgpr+j);
                root_values.emplace(root_word,RootBits{{block.root_parameter,j,~0u},root_word});
            }
    }
    constexpr unsigned max_heap_slot=~0u >> 5;
    auto constant_operand=[&](const Inst &i, unsigned r) -> std::optional<Word> {
        if (r<106 && state[r].type==Symbol::Type::constant) return state[r].value;
        return constant32(i,r);
    };
    auto register_bits=[&](unsigned r) -> const RootBits * {
        if (r>=106 && (r<256 || r>=512)) return nullptr;
        const auto reg=alu.graphics_registers.find(r);
        if (reg==alu.graphics_registers.end()) return nullptr;
        const auto bits=root_values.find(reg->second);
        return bits==root_values.end() ? nullptr : &bits->second;
    };
    const auto same_bits=[](const RootBits &a, const RootBits &b) {
        const auto &x=a.selector, &y=b.selector;
        return a.root==b.root && a.scaled==b.scaled && x.root_parameter==y.root_parameter &&
               x.dword==y.dword && x.mask==y.mask && x.shift==y.shift && x.base==y.base;
    };
    const auto add_slot_base=[&](RootBits &bits, Word add) {
        auto &s=bits.selector;
        if (s.mask==~0u || uint64_t{add}+s.base+s.mask>max_heap_slot) return false;
        s.base+=add;
        return true;
    };
    const auto root_heap_slot=[&](const RootBits &bits) {
        const auto &selector=bits.selector;
        emitter.result.mesh_heap_reads.push_back(selector);
        const auto word=selector.shift ? ir.binary("lshr",bits.root,to_string(selector.shift)) : bits.root;
        const auto slot=ir.binary("and",word,to_string(selector.mask));
        return selector.base ? ir.binary("add",slot,to_string(selector.base)) : slot;
    };
    auto root_bits=[&](const Inst &i) -> std::optional<RootBits> {
        if (root_values.empty()) return {};
        const auto name=i.name;
        if (name=="s_cselect_b32" || name=="v_cndmask_b32") {
            const auto a=register_bits(i.src[0]), b=register_bits(i.src[1]);
            if (a && b && same_bits(*a,*b)) return *a;
            return {};
        }
        const bool mask=name=="s_and_b32" || name=="v_and_b32";
        const bool add=name=="s_add_u32" || name=="s_add_i32" || name=="v_add_nc_u32";
        const bool or_bits=name=="s_or_b32" || name=="v_or_b32";
        const bool multiply=name=="s_mul_i32";
        const bool right=name=="s_lshr_b32" || name=="v_lshrrev_b32";
        const bool left=name=="s_lshl_b32" || name=="v_lshlrev_b32";
        const bool extract=name=="s_bfe_u32" || name=="v_bfe_u32";
        const bool commutative=mask || add || or_bits || multiply;
        if (!commutative && !right && !left && !extract) return {};
        const unsigned src=name=="v_lshrrev_b32" || name=="v_lshlrev_b32" ||
                           (commutative && constant_operand(i,i.src[0])) ? 1 : 0;
        const auto imm=constant_operand(i,i.src[1-src]);
        const auto bits=register_bits(i.src[src]);
        if (!imm || !bits) return {};
        auto out=*bits;
        auto &selector=out.selector;
        if (add || or_bits) {
            if (out.scaled && (*imm&31)) return {};
            const auto base=out.scaled ? *imm >> 5 : *imm;
            // OR is an addition when the constant sets no possible selector
            // bits and the existing selector has no additive base.
            if (or_bits && (selector.base || (base&selector.mask))) return {};
            if (!add_slot_base(out,base)) return {};
        } else if (out.scaled) {
            return {};
        } else if (right || extract) {
            if (selector.base) return {};
            const unsigned shift=*imm&31;
            if (shift>31-selector.shift) return {};
            selector.shift+=shift;
            // Keep an unmasked value ineligible for scaling until AND or BFE
            // supplies a mask. A logical right shift alone does not qualify.
            if (selector.mask!=~0u) selector.mask>>=shift;
            if (extract) {
                const auto width=name=="v_bfe_u32" ? constant_operand(i,i.src[2]) :
                                 std::optional<Word>((*imm>>16)&127);
                if (!width || !*width || *width>=32) return {};
                selector.mask&=((1u<<*width)-1)&(~0u>>selector.shift);
            }
        } else if (mask) {
            if (selector.base) return {};
            if (*imm!=~0u) selector.mask&=*imm&(~0u>>selector.shift);
        } else if ((left && (*imm&31)==5) || (multiply && *imm==32)) {
            if (uint64_t{selector.mask}+selector.base>max_heap_slot) return {};
            out.scaled=true;
        } else return {};
        return out;
    };
    auto scalar_arithmetic=[&](const Inst &i) {
        const auto bits=i.enc==Encoding::Sop2 && i.dst<106 ? root_bits(i) : std::nullopt;
        alu.arithmetic(i,state);
        if (bits) root_values.emplace(alu.read(i.dst),*bits);
    };
    // Guest V# words read numerically from an eight-dword heap fetch. The runtime supplies a
    // 1024-entry table of the fetched descriptors; the load is bounds-checked in the table.
    unsigned descriptor_word_root=~0u;
    const auto descriptor_table_root=[&]() {
        if (descriptor_word_root!=~0u) return descriptor_word_root;
        for (const auto &input : layout.root_inputs) {
            if (input.root_address || input.constant_count) continue;
            if (root.NumParameters && (input.root_parameter>=root.NumParameters ||
                root.pParameters[input.root_parameter].ParameterType!=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE))
                continue;
            descriptor_word_root=input.root_parameter;
            return descriptor_word_root;
        }
        refuse(alu.graphics_pc,"mesh descriptor word table requires a guest descriptor table");
        return 0u;
    };
    std::map<std::pair<unsigned,unsigned>,string> descriptor_word_values;
    const auto descriptor_word=[&](const Inst &op,unsigned reg)->std::optional<string> {
        if (reg>=106) return {};
        const auto &sym=state[reg];
        if (sym.type!=Symbol::Type::indexed_descriptor || sym.value!=compute_resource_heap || (sym.offset&3)) return {};
        unsigned word=sym.offset/4;
        if (const auto base=heap_descriptor_slot_offsets.find(sym.definition); base!=heap_descriptor_slot_offsets.end()) {
            if (sym.offset<base->second || sym.offset-base->second>=32) return {};
            word=(sym.offset-base->second)/4;
        } else if (sym.offset>=32) return {};
        string slot;
        if (const auto fetch=heap_descriptor_slots.find(sym.definition); fetch!=heap_descriptor_slots.end())
            slot=fetch->second;
        else return {};
        const auto key=std::make_pair(sym.definition,word);
        if (const auto hit=descriptor_word_values.find(key); hit!=descriptor_word_values.end()) return hit->second;
        const auto root=descriptor_table_root();
        emitter.result.mesh_descriptor_word_table=root;
        const auto fixed=heap_descriptor_slot_values.find(sym.definition);
        if (fixed!=heap_descriptor_slot_values.end() && fixed->second>=1024)
            refuse(op.pc,"mesh descriptor word slot outside 1024");
        const auto index=ir.binary("add",ir.binary("shl",slot,"3"),to_string(word));
        const auto in_range=alu.cmp("ult",index,"8192");
        const auto safe=alu.select(in_range,index,"0");
        const auto table=ir.handle({0,0,10,5,1,0,1,false,2});
        const auto raw=ir.value("extractvalue %dx.types.ResRet.i32 "+alu.load_buffer(table,safe,false,1)+", 0");
        const auto value=alu.select(in_range,raw,"0");
        descriptor_word_values.emplace(key,value);
        return value;
    };
    // The scalar operations that consume a V# word as data. A raw descriptor word is never
    // numeric: only these named reads may leave the table.
    const auto descriptor_numeric=[&](const Inst &op)->bool {
        const bool compare=op.name.rfind("s_cmp_",0)==0;
        if (!compare && op.dst>=106) return false;
        if (op.name!="s_bfe_u32" && op.name!="s_and_b32" && op.name!="s_or_b32" &&
            op.name!="s_xor_b32" && op.name!="s_lshr_b32" && op.name!="s_lshl_b32" && !compare)
            return false;
        auto first=descriptor_word(op,op.src[0]);
        auto second=descriptor_word(op,op.src[1]);
        if (!first && !second) return false;
        if (compare) {
            if (!first) first=alu.operand32(op,op.src[0]);
            if (!second) second=alu.operand32(op,op.src[1]);
            const auto suffix=op.name.substr(6);
            string predicate;
            if (suffix=="eq_i32" || suffix=="eq_u32") predicate="eq";
            else if (suffix=="lg_i32" || suffix=="lg_u32") predicate="ne";
            else if (suffix=="lt_i32") predicate="slt";
            else if (suffix=="le_i32") predicate="sle";
            else if (suffix=="gt_i32") predicate="sgt";
            else if (suffix=="ge_i32") predicate="sge";
            else if (suffix=="lt_u32") predicate="ult";
            else if (suffix=="le_u32") predicate="ule";
            else if (suffix=="gt_u32") predicate="ugt";
            else if (suffix=="ge_u32") predicate="uge";
            else refuse(op.pc,"unsupported mesh descriptor word comparison");
            const auto result=alu.cmp(predicate,*first,*second);
            alu.write(128,ir.value("zext i1 "+result+" to i32"));
            return true;
        }
        if (!first) first=alu.operand32(op,op.src[0]);
        if (!second) second=alu.operand32(op,op.src[1]);
        string value, scc;
        if (op.name=="s_bfe_u32") {
            const auto field=constant32(op,op.src[1]);
            if (!field) refuse(op.pc,"mesh descriptor word bitfield requires a constant field");
            const unsigned offset=*field&31, width=(*field>>16)&127;
            if (!width || offset+width>32) refuse(op.pc,"invalid mesh descriptor word bitfield");
            value=ir.binary("lshr",*first,to_string(offset));
            if (width<32) value=ir.binary("and",value,to_string((Word{1}<<width)-1));
        } else {
            const auto kind=op.name=="s_and_b32" ? "and" : op.name=="s_or_b32" ? "or" :
                op.name=="s_xor_b32" ? "xor" : op.name=="s_lshl_b32" ? "shl" : "lshr";
            const auto shift=op.name=="s_lshl_b32" || op.name=="s_lshr_b32";
            value=ir.binary(kind,shift ? *first : *first, shift ? ir.binary("and",*second,"31") : *second);
        }
        scc=ir.value("zext i1 "+alu.cmp("ne",value,"0")+" to i32");
        const auto next=transfer(op,state,!layout.wave32,true,false,true);
        alu.write(op.dst,value);
        alu.write(128,scc);
        state=next;
        return true;
    };
    // The f32 V_CMPX predicates with an fcmp in the shared compare. f and tru,
    // which give a constant EXEC, and class stay refused.
    auto float_cmpx=[](const string &name) {
        static const std::set<string> names{
            "v_cmpx_lt_f32","v_cmpx_eq_f32","v_cmpx_le_f32","v_cmpx_gt_f32","v_cmpx_lg_f32","v_cmpx_ge_f32",
            "v_cmpx_o_f32","v_cmpx_u_f32","v_cmpx_nge_f32","v_cmpx_nlg_f32","v_cmpx_ngt_f32","v_cmpx_nle_f32",
            "v_cmpx_neq_f32","v_cmpx_nlt_f32"};
        return names.count(name)!=0;
    };
    const auto plain_cmpx_lt=[](const Inst &i) {
        return i.name=="v_cmpx_lt_u32" && i.enc==Encoding::Vopc && !i.dpp_control && !i.subword &&
            !i.abs && !i.neg && !i.scale && !i.clamp && (!i.wide || (!(i.a&0x7800) && !i.src[2]));
    };
    std::set<string> uniform_values;
    string exec_value[2], wave_active, lane_active;
    std::map<string,std::pair<string,string>> active_uniform, mask_uniform;
    std::map<string,string> one_on_mask;
    auto uniform=[&](const string &v) -> string {
        if (v.empty()) return {};
        if (v.find_first_not_of("0123456789-")==string::npos || uniform_values.count(v)) return v;
        auto it=active_uniform.find(v); return it==active_uniform.end() || it->second.first!=lane_active ? string{} : it->second.second;
    };
    auto remember_scalar=[&](unsigned r) {
        const auto it=alu.graphics_registers.find(r);
        if (it!=alu.graphics_registers.end() && !it->second.empty()) uniform_values.insert(it->second);
    };
    for (const auto &block : emitter.result.constants)
        for (unsigned j=0;j<block.count;++j) remember_scalar(block.first_sgpr+j);
    // Values equal in every thread of the group: root constants, the group identifier and scalar
    // work on them. A merge phi joins them only while every scalar branch so far was taken on a
    // group-uniform condition. Scalar loads count until the shader stores to memory.
    std::set<string> group_uniform;
    bool group_flow=true, memory_stored=false, uniform_join=false;
    // Scalar loads whose descriptor table, offset and base were group-uniform.
    std::set<unsigned> uniform_descriptor_defs;
    auto group_uniform_value=[&](const string &v) {
        return !v.empty() && (v.find_first_not_of("0123456789-")==string::npos || group_uniform.count(v));
    };
    for (const auto &block : emitter.result.constants)
        for (unsigned j=0;j<block.count;++j) {
            const auto it=alu.graphics_registers.find(block.first_sgpr+j);
            if (it!=alu.graphics_registers.end() && !it->second.empty()) group_uniform.insert(it->second);
        }
    // Unsigned upper bounds between values: v <= each value in at_most[v].
    std::map<string,std::set<string>> at_most;
    auto bounded_by=[&](const string &low,const string &high) {
        std::set<string> seen{low};
        std::vector<string> work{low};
        while (!work.empty()) {
            const auto v=work.back(); work.pop_back();
            if (v==high) return true;
            auto it=at_most.find(v);
            if (it==at_most.end()) continue;
            for (const auto &u : it->second) if (seen.insert(u).second) work.push_back(u);
        }
        return false;
    };
    std::set<string> wave_bases, low_group, low_lane, whole_lane, linear_threads;
    std::set<unsigned> partial_writes;
    auto remember_partial=[&] {
        for (auto reg : partial_writes) {
            const auto it=alu.graphics_registers.find(reg);
            if (it!=alu.graphics_registers.end() && !it->second.empty()) alu.partial_values[reg]=it->second;
        }
    };
    bool full_exec = true, allocated = false, position = false, indices = false;
    std::set<unsigned> parameter_exports;
    std::optional<Word> allocation_word;
    unsigned vertices = 0, primitives = 0;
    string vertex_count, primitive_count, export_limit;
    struct MeshExportScratch { string indices, position_written; } export_scratch;
    string position_scope;
    std::map<unsigned,string> attribute_scopes;
    // Unlike lane_limits, these masks are exactly thread < limit. Keep the
    // reaching count value and, where available, its whole-wave skip test.
    struct ExportCountMask { string limit,wave; };
    std::map<string,ExportCountMask> export_count_masks;
    std::set<string> exact_count_bits;
    struct ClipExport {
        unsigned next, channels, row;
        Word sources;
        string scope;
    };
    std::optional<ClipExport> clip_export;
    std::map<string,unsigned> upper_bound;
    auto bound=[&](const Inst &op,unsigned source) {
        if (auto c=constant32(op,source)) return *c;
        auto it=alu.graphics_registers.find(source);
        if (it!=alu.graphics_registers.end() && upper_bound.count(it->second)) return upper_bound.at(it->second);
        return ~0u;
    };
    string exchanged_group;
    if (layout.group_stride) {
        const auto group = ir.invoke("i32","groupId.i32",94,{{"i32","0"}},"nounwind readnone");
        exchanged_group = ir.binary("mul",group,to_string(layout.group_stride));
        group_uniform.insert(exchanged_group);
    }
    unsigned shared_words=0;
    auto declare_shared=[&](unsigned pc, const string &name, unsigned words) {
        constexpr unsigned max_shared_words=8192; // 32 KiB of DXIL groupshared storage.
        if (words>max_shared_words-shared_words) refuse(pc,"mesh groupshared storage exceeds 32 KiB");
        shared_words+=words;
        ir.globals<<"@"<<name<<" = internal addrspace(3) global ["<<words<<" x i32] undef, align 4\n";
    };
    unsigned scope = 0;
    auto guarded = [&](const string &limit, auto body, const string &lane = {}) {
        auto tag = to_string(scope++);
        auto pred = alu.cmp("ult",thread,limit);
        if (!lane.empty()) pred=ir.value("and i1 "+pred+", "+lane);
        ir.body << "  br i1 " << pred << ", label %mesh_write" << tag << ", label %mesh_next" << tag
                << "\nmesh_write" << tag << ":\n";
        body();
        ir.body << "  br label %mesh_next" << tag << "\nmesh_next" << tag << ":\n";
    };
    auto emit_triangle=[&](const string &packed) {
        auto culled=alu.cmp("slt",packed,"0");
        std::array<string,3> triangle;
        const bool staged=!export_scratch.indices.empty();
        for (unsigned c=0;c<3;++c) {
            // The tenth bit of each packed index is an edge flag.
            triangle[c]=ir.binary("and",ir.binary("lshr",packed,to_string(10*c)),"511");
            const auto out_of_range=alu.cmp("uge",triangle[c],vertex_count);
            if (!staged) {
                culled=ir.value("or i1 "+culled+", "+out_of_range);
                continue;
            }
            const auto safe=alu.select(out_of_range,"0",triangle[c]);
            const auto at=alu.shared_address("meshPositionWritten",layout.threads,safe);
            const auto present=ir.value("load i32, i32 addrspace(3)* "+at+", align 4");
            culled=ir.value("or i1 "+culled+", "+ir.value("or i1 "+out_of_range+", "+alu.cmp("eq",present,"0")));
        }
        ir.invoke("void","emitIndices",169,{{"i32",thread},{"i32",alu.select(culled,"0",triangle[0])},
                  {"i32",alu.select(culled,"0",triangle[1])},{"i32",alu.select(culled,"0",triangle[2])}},"nounwind");
    };
    // Scalar forward if/else only. Keep both predecessor register files so
    // a value live after the join is selected from the edge that wrote it.
    struct Edge {
        State symbols;
        decltype(alu.graphics_registers) regs;
        string group;
        std::set<unsigned> partial;
    };
    struct ExecMask { string lane,wave; std::array<string,2> words; bool full=false; };
    struct SaveExecMasks { ExecMask parent, alternate; };
    struct Diamond {
        unsigned start, alternate, join;
        Edge entry, first;
        bool restores_exec=false;
        // Joins where the enclosing lane skip ends (an in-skip saveexec else arm).
        bool joins_skip_end=false;
        unsigned lane_else=0;
        std::set<unsigned> scalar_clobbers{};
        std::optional<SaveExecMasks> masks{};
    };
    std::optional<Diamond> branch;
    std::vector<Diamond> branch_parents;
    std::map<string,string> mask_parent;
    // Bounds use the reaching scalar SSA value, so another definition of
    // the same count register cannot reopen a conditionally written VGPR.
    std::map<string,string> lane_limits, value_limits;
    auto covered_by=[&](string current,const string &ancestor) {
        if (ancestor.empty()) return true;
        while (current!=ancestor) {
            auto it=mask_parent.find(current);
            if (it==mask_parent.end()) return false;
            current=it->second;
        }
        return true;
    };
    auto covers_position=[&](const string &attribute) {
        if (covered_by(position_scope,attribute)) return true;
        const auto required=export_count_masks.find(attribute);
        if (required==export_count_masks.end()) return false;
        for (auto active=position_scope; !active.empty();) {
            const auto count=export_count_masks.find(active);
            if (count!=export_count_masks.end() && count->second.limit==required->second.limit) return true;
            const auto parent=mask_parent.find(active);
            active=parent==mask_parent.end() ? string{} : parent->second;
        }
        return false;
    };
    auto terminate_arm=[&](unsigned start,bool first) {
        const string edge=(first ? "mesh_then_end" : "mesh_else_end")+to_string(start);
        ir.body<<"  br label %"<<edge<<"\n"<<edge<<":\n  br label %mesh_join"<<start<<"\n";
    };
    struct MaskState { bool full; string lane,wave,lo,hi; decltype(alu.graphics_registers) regs; std::set<unsigned> partial; };
    std::map<unsigned,MaskState> saved_exec;
    std::map<string,Edge> before_narrowing;
    // One CMPX narrowing an open lane skip's guard, with no EXECZ: the registers when it ran (all exact
    // for the guard's lanes) and, per register, the value merged per lane against them since (see the
    // EXEC restore). A merged value is exact only in the register it was merged into, not in a copy.
    struct SkipNarrowing { unsigned skip; string lane; decltype(alu.graphics_registers) regs; std::map<unsigned,string> merged; };
    std::optional<SkipNarrowing> skip_narrowing;
    auto saved_mask=[&](unsigned source)->const MaskState * {
        if (source>104 || (source&1)) return nullptr;
        const auto &lo=state[source], &hi=state[source+1];
        if (lo.type!=Symbol::Type::lane_mask || hi.type!=lo.type || lo.offset || hi.offset!=1 || lo.value!=hi.value)
            return nullptr;
        const auto it=saved_exec.find(lo.value); return it==saved_exec.end() ? nullptr : &it->second;
    };
    // The compiler may send GS_ALLOC_REQ only from flat thread zero. The
    // other path in that arm is a null position plus a culled primitive.
    // Match both exits before moving the allocation to group-uniform code.
    auto guarded_allocation=[&](unsigned pc) -> unsigned {
        constexpr unsigned bytes=72;
        if (!full_exec || allocated || code.size()-pc<bytes || (reflected && reflected->lds_bytes))
            return 0;
        const auto inst=[&](unsigned offset) { return decode(code,pc+offset,true,true); };
        const auto lane=inst(0);
        if (lane.next!=pc+4 || lane.name!="v_cmpx_eq_u32" || lane.subword || lane.dpp_control ||
            constant32(lane,lane.src[0])!=0u || lane.src[1]<256)
            return 0;
        const auto lane_id=alu.graphics_registers.find(lane.src[1]);
        if (lane_id==alu.graphics_registers.end() || !linear_threads.count(lane_id->second))
            return 0;
        for (auto [offset,name] : {std::pair<unsigned,Name>{4,"s_cbranch_execz"}, {8,"s_lshl_b32"},
            {12,"s_andn2_b64"}, {16,"s_or_b32"}, {20,"s_mov_b32"}, {28,"s_waitcnt"},
            {32,"s_cbranch_vccnz"}, {40,"v_bfrev_b32"}, {60,"s_waitcnt"}, {64,"s_mov_b64"}}) {
            const auto op=gfx1013::probe_instruction(code,pc+offset);
            if (op.size!=4 || op.name!=name) return 0;
        }
        const auto empty=inst(4);
        if (empty.target()!=pc+60 || word(code,pc+24)!=0xbf900009 || word(code,pc+36)!=0xbf8a0000)
            return 0;
        unsigned rendezvous=pc+68;
        while (rendezvous+4<=code.size() && (word(code,rendezvous)&0xffff0000)==0xbf8c0000)
            rendezvous+=4;
        if (rendezvous+4>code.size() || word(code,rendezvous)!=0xbf8a0000) return 0;
        const auto shift=inst(8), normal=inst(12), pack=inst(16), m0=inst(20);
        const auto skip_dummy=inst(32), cull=inst(40), restore=inst(64);
        const unsigned p=shift.dst, v=pack.dst, mask=normal.src[1];
        const auto pos=word(code,pc+44), prim=word(code,pc+52);
        if (p>=106 || shift.src[0]!=p || constant32(shift,shift.src[1])!=12u ||
            normal.dst!=106 || normal.src[0]!=126 || mask>104 || (mask&1) ||
            v>=106 || p==v || pack.src[0]!=p || pack.src[1]!=v || m0.dst!=124 || m0.src[0]!=v ||
            skip_dummy.target()!=empty.target() || cull.dst<256 || constant32(cull,cull.src[0])!=1u ||
            pos!=0xf80008c0 || prim!=0xf8000941 || (word(code,pc+56)&255)!=cull.dst-256 ||
            restore.dst!=126)
            return 0;
        const auto parent=saved_mask(restore.src[0]);
        if (!parent || !parent->full || (restore.src[0]<=v && v<=restore.src[0]+1) ||
            (restore.src[0]<=p && p<=restore.src[0]+1))
            return 0;
        const auto bit=alu.graphics_lane_mask(normal,state,mask,"unproven mesh allocation fallback mask");
        const auto fallback=mask_uniform.find(bit);
        if (fallback==mask_uniform.end() || !fallback->second.first.empty()) return 0;
        const auto input_v=alu.read(v), input_p=alu.read(p);
        const auto invalid=fallback->second.second;
        const auto fallback_count=[&](const string &value) {
            const auto proof=one_on_mask.find(value);
            return proof!=one_on_mask.end() && proof->second==invalid;
        };
        if (!fallback_count(input_v) || !fallback_count(input_p)) return 0;
        const unsigned max_v=(std::min)(layout.max_vertices,layout.threads);
        const unsigned max_p=(std::min)(layout.max_primitives,layout.threads);
        const auto valid_v=alu.cmp("ule",input_v,to_string(max_v));
        const auto valid_p=alu.cmp("ule",input_p,to_string(max_p));
        const auto nonzero=alu.cmp("ne",input_v,"0");
        const auto valid=ir.value("and i1 "+valid_v+", "+ir.value("and i1 "+valid_p+", "+nonzero));
        const auto draw=ir.value("and i1 "+valid+", "+ir.value("xor i1 "+invalid+", true"));
        declare_shared(pc,"meshCounts",2);
        const auto vertex_slot=alu.shared_address("meshCounts",2,"0");
        const auto primitive_slot=alu.shared_address("meshCounts",2,"1");
        guarded("1",[&] {
            const auto safe_v=alu.select(draw,input_v,"0");
            const auto safe_p=alu.select(draw,input_p,"0");
            ir.body<<"  store i32 "<<safe_v<<", i32 addrspace(3)* "<<vertex_slot<<", align 4\n"
                   <<"  store i32 "<<safe_p<<", i32 addrspace(3)* "<<primitive_slot<<", align 4\n";
        });
        alu.barrier();
        vertex_count=ir.value("load i32, i32 addrspace(3)* "+vertex_slot+", align 4");
        primitive_count=ir.value("load i32, i32 addrspace(3)* "+primitive_slot+", align 4");
        ir.invoke("void","setMeshOutputCounts",168,{{"i32",vertex_count},{"i32",primitive_count}},"nounwind");
        // Each thread owns one primitive and one position marker. Finish
        // indices after the position arm, which may execute under a different
        // mask. A skipped export must never leave a live triangle.
        declare_shared(pc,"meshPackedIndices",layout.threads);
        declare_shared(pc,"meshPositionWritten",layout.threads);
        export_scratch.indices=alu.shared_address("meshPackedIndices",layout.threads,thread);
        export_scratch.position_written=alu.shared_address("meshPositionWritten",layout.threads,thread);
        ir.body<<"  store i32 -2147483648, i32 addrspace(3)* "<<export_scratch.indices<<", align 4\n"
               <<"  store i32 0, i32 addrspace(3)* "<<export_scratch.position_written<<", align 4\n";
        // The skipped arm conditionally changes these registers. Any later
        // consumer must first define them again.
        for (auto reg : {v,p,106u,107u,128u,cull.dst}) alu.write(reg,{});
        partial_writes.erase(cull.dst);
        if (cull.dst==261) exchanged_group.clear();
        allocation_word.reset();
        allocated=true;
        return rendezvous+4;
    };
    auto pure_lane_arm=[&](unsigned begin,unsigned end) {
        for (auto at=begin;at<end;) {
            const auto inst=decode(code,at,true,true);
            const bool vector=inst.dst>=256 && (inst.enc==Encoding::Vop1 || inst.enc==Encoding::Vop2 || inst.enc==Encoding::Vop3);
            const bool compare=inst.enc==Encoding::Vopc && inst.dst==106 && inst.name.substr(0,6)=="v_cmp_";
            const bool literal=inst.name=="s_mov_b32" && inst.dst<106 && constant32(inst,inst.src[0]);
            if ((!vector && !compare && !literal && inst.name!="s_nop") || inst.next<=at || inst.next>end)
                return false;
            at=inst.next;
        }
        return true;
    };
    // Prove scalar dependencies when two mutually exclusive lane arms
    // gather uniform buffer records. Scalar registers execute per wave, so
    // the inverse arm may observe the first arm's writes unless it defines
    // them itself before first use.
    struct GatherArm { std::set<unsigned> writes, inputs; };
    auto gather_arm=[&](unsigned begin,unsigned end)->std::optional<GatherArm> {
        GatherArm arm;
        auto use=[&](unsigned r) { if (r<=107 && !arm.writes.count(r)) arm.inputs.insert(r); };
        for (unsigned at=begin;at<end;) {
            auto op=decode(code,at,true,true);
            if (op.next<=at || op.next>end || op.subword || op.dpp_control) return {};
            if (op.name=="s_add_u32" && op.dst<106) {
                use(op.src[0]); use(op.src[1]); arm.writes.insert(op.dst); arm.writes.insert(128);
            } else if (op.enc==Encoding::Smem && op.op==12 && op.dst+16<=106) {
                for (unsigned j=0;j<4;++j) use(op.src[0]+j);
                use(op.b>>25);
                for (unsigned j=0;j<16;++j) arm.writes.insert(op.dst+j);
            } else if (op.enc==Encoding::Vopc && op.name=="v_cmp_gt_i32" && op.dst<=106 && !(op.dst&1)) {
                use(op.src[0]); use(op.src[1]); arm.writes.insert(op.dst); arm.writes.insert(op.dst+1);
            } else if (op.name=="v_mov_b32" && op.dst>=256) use(op.src[0]);
            else if (op.name=="v_cndmask_b32" && op.dst>=256 && op.src[2]<=106) {
                use(op.src[0]); use(op.src[1]); use(op.src[2]); use(op.src[2]+1);
            } else if (op.name!="s_waitcnt") return {};
            at=op.next;
        }
        return arm;
    };
    // cmpx: for a region opened by an EXEC copy and a later CMPX (see match_cmpx_child), the CMPX's address.
    struct SaveExecShape {
        unsigned saved, then_begin, alternate, else_begin=0, join=0, reset=0, end=0, cmpx=0;
        bool contains_child=false, needs_exact_exec=false;
        std::set<unsigned> then_writes{}, gap_writes{};
    };
    std::map<unsigned,SaveExecShape> saveexec_shapes;
    // CMPX address -> address of the EXEC copy that opens its region.
    std::map<unsigned,unsigned> cmpx_children;
    // SGPRs, M0, null, inline and literal constants, and SCC; not VCC, EXEC, VCCZ or EXECZ.
    const auto lane_free=[](unsigned s) { return s<106 || s==124 || s==125 || (s>=128 && s<=250) || s==253 || s==255; };
    // 32-bit scalar ALU only: no 64-bit mask forms, calls, register writes or relative moves.
    static const std::set<Name> scalar_alu32{
        "s_mov_b32","s_not_b32","s_brev_b32","s_movk_i32","s_addk_i32","s_mulk_i32",
        "s_add_u32","s_sub_u32","s_add_i32","s_sub_i32","s_addc_u32","s_subb_u32","s_mul_i32",
        "s_mul_hi_u32","s_mul_hi_i32","s_min_i32","s_min_u32","s_max_i32","s_max_u32","s_absdiff_i32",
        "s_cselect_b32","s_and_b32","s_or_b32","s_xor_b32","s_andn2_b32","s_orn2_b32","s_nand_b32",
        "s_nor_b32","s_xnor_b32","s_lshl_b32","s_lshr_b32","s_ashr_i32","s_bfm_b32","s_bfe_u32",
        "s_bfe_i32","s_lshl1_add_u32","s_lshl2_add_u32","s_lshl3_add_u32","s_lshl4_add_u32",
        "s_pack_ll_b32_b16","s_pack_lh_b32_b16","s_pack_hh_b32_b16"};
    auto saveexec_wait=[](const Inst &op) {
        return op.name=="s_waitcnt" || op.name=="s_clause" || op.name=="s_nop";
    };
    // These two arms execute as a lane diamond. Wave-wide reads and writes
    // would see the real guest schedule, including scalar changes from the first arm.
    auto inverse_lane_arm=[&](unsigned begin,unsigned end) {
        for (auto at=begin;at<end;) {
            const auto op=decode(code,at,true,true);
            if (op.next<=at || op.next>end) return false;
            if (!saveexec_wait(op)) {
                const auto name=op.name;
                if ((op.enc!=Encoding::Vop1 && op.enc!=Encoding::Vop2 && op.enc!=Encoding::Vop3 &&
                     op.enc!=Encoding::Mix) || op.dst<256 || op.dpp_control || carry_destination(op) ||
                    name.find("lane")!=Name::npos || name.find("cndmask")!=Name::npos || name.find("div_")!=Name::npos)
                    return false;
                const auto reads_wave=[](unsigned r) { return r==106 || r==107 || r==126 || r==127 || (r>=251 && r<=253); };
                const unsigned sources=op.enc==Encoding::Vop1 ? 1u : op.enc==Encoding::Vop2 ? 2u : 3u;
                if (std::any_of(op.src.begin(),op.src.begin()+sources,reads_wave) ||
                    ((name=="v_lshlrev_b64" || name=="v_lshrrev_b64") && reads_wave(op.src[1]+1))) return false;
            }
            at=op.next;
        }
        return true;
    };
    auto saveexec_scalar_tail=[&](const Inst &op) {
        if (op.enc==Encoding::Smem)
            return (op.op<=4 || (op.op>=8 && op.op<=12)) && op.dst+memory_count(op)<=106;
        if (op.enc==Encoding::Sopp) return saveexec_wait(op);
        if (op.enc==Encoding::Sopc)
            return (op.name.rfind("s_cmp",0)==0 || op.name.rfind("s_bitcmp",0)==0) &&
                lane_free(op.src[0]) && lane_free(op.src[1]);
        return (op.enc==Encoding::Sop1 || op.enc==Encoding::Sop2 || op.enc==Encoding::Sopk) &&
            scalar_alu32.count(op.name) && op.dst<106 && lane_free(op.src[0]) &&
            (op.enc==Encoding::Sopk || lane_free(op.src[1]));
    };
    // Inside a SAVEEXEC then arm: s_mov_b64 sX, exec, straight-line work that leaves EXEC, sX and control
    // flow alone, one CMPX, and s_cbranch_execz L. The instructions up to L run only for the
    // compare lanes. At L, both paths execute any scheduled scalar tail before s_mov_b64 exec, sX.
    // The EXECZ may instead skip to the end of an if-only enclosing arm (chain_ok), leaving the copy unrestored:
    // the rest of the arm is then the region, and the enclosing restore ends both. With an else arm the inverse
    // would read the narrowed EXEC, so that form needs the enclosing arm to have none.
    auto match_cmpx_child=[&](const Inst &save,unsigned boundary,bool chain_ok)->std::optional<SaveExecShape> {
        const unsigned saved=save.dst;
        if (save.name!="s_mov_b64" || save.src[0]!=126 || saved>104 || (saved&1)) return {};
        const auto writes_saved=[&](const Inst &op) {
            const auto hits=[&](unsigned r,unsigned n) { return r<=saved+1 && saved<r+n; };
            if (op.enc==Encoding::Smem) return hits(op.dst,memory_count(op));
            const bool scalar=op.enc==Encoding::Sop1 || op.enc==Encoding::Sop2 || op.enc==Encoding::Sopk ||
                op.enc==Encoding::Vop1 || op.enc==Encoding::Vop3 || op.enc==Encoding::Vopc;
            const auto carry=carry_destination(op);
            return (scalar && op.dst<=107 && hits(op.dst,2)) || (carry && hits(*carry,2));
        };
        for (unsigned at=save.next;at<boundary;) {
            const auto op=decode(code,at,true,true);
            const string name(op.name);
            if (op.next<=at || op.next>boundary) return {};
            if (name.rfind("v_cmpx",0)==0) {
                const auto skip=decode(code,op.next,true,true);
                if (skip.name!="s_cbranch_execz" || skip.target()<=skip.next || skip.target()>boundary) return {};
                if (skip.target()==boundary) {
                    if (!chain_ok) return {};
                    SaveExecShape shape{saved,skip.next,boundary};
                    shape.join=shape.end=boundary;
                    shape.cmpx=at;
                    return shape;
                }
                SaveExecShape shape{saved,skip.next,skip.target()};
                shape.join=skip.target();
                shape.cmpx=at;
                // The diamond restores its logical parent EXEC at the join. Until the guest
                // restore, admit only instructions that cannot observe that difference.
                for (unsigned pos=shape.join;pos<boundary;) {
                    const auto tail=decode(code,pos,true,true);
                    if (tail.next<=pos || tail.next>boundary) return {};
                    if (tail.name=="s_mov_b64" && tail.dst==126 && tail.src[0]==saved) {
                        shape.reset=pos;
                        shape.end=tail.next;
                        return shape;
                    }
                    if (tail.enc==Encoding::Smem || !saveexec_scalar_tail(tail)) return {};
                    if (tail.enc==Encoding::Sop1 || tail.enc==Encoding::Sop2 || tail.enc==Encoding::Sopk)
                        shape.gap_writes.insert(tail.dst);
                    pos=tail.next;
                }
                return {};
            }
            if (op.branch() || op.dst==126 || op.dst==127 || name.find("exec")!=string::npos || writes_saved(op) ||
                std::any_of(op.src.begin(),op.src.end(),[](unsigned s) { return s==126 || s==127 || s==252; }))
                return {};
            at=op.next;
        }
        return {};
    };
    // The AND sets SCC at its own PC. A later VCC branch can still use the
    // captured nonempty predicate after intervening 32-bit ALU rewrites SCC.
    struct SaveExecTest { unsigned jump; std::optional<unsigned> mask; string value{}; };
    std::map<unsigned,SaveExecTest> saveexec_tests;
    std::map<unsigned,unsigned> saveexec_test_branches;
    auto match_saveexec=[&](const Inst &i,unsigned boundary,bool can_join_skip,bool can_share_exit=false,
                            bool parent_has_inverse=false,bool standalone=false) {
        if (i.dst>104 || (i.dst&1) || i.src[0]>106 || (i.src[0]&1))
            refuse(i.pc,"unsupported mesh SAVEEXEC operands");
        const auto pair=[&](const Inst &op) {
            return (op.src[0]==126 && op.src[1]==i.dst) || (op.src[0]==i.dst && op.src[1]==126);
        };
        const auto restores=[&](const Inst &op) {
            return op.dst==126 && ((op.name=="s_mov_b64" && op.src[0]==i.dst) ||
                                  (op.name=="s_or_b64" && pair(op)));
        };
        const auto inverts=[&](const Inst &op) {
            return op.dst==126 && ((op.name=="s_andn2_b64" && op.src[0]==i.dst && op.src[1]==126) ||
                                  (op.name=="s_xor_b64" && pair(op)));
        };
        if (i.next>=boundary)
            refuse(i.pc,"mesh SAVEEXEC then arm lacks a saved-mask restore or inverse");
        const auto a=decode(code,i.next,true,true);
        SaveExecShape shape{i.dst,i.next,0};
        if (a.name=="s_cbranch_execz") {
            if (standalone) return SaveExecShape{};
            if (a.target()<=a.next || a.target()>boundary || (a.target()==boundary && can_join_skip))
                refuse(i.pc,"mesh SAVEEXEC then arm lacks an EXECZ skip");
            if (a.target()==boundary && !can_share_exit)
                refuse(i.pc,parent_has_inverse ?
                    "nested mesh SAVEEXEC cannot share exit with an enclosing inverse" :
                    "nested mesh SAVEEXEC cannot share exit without a direct parent restore");
            shape.then_begin=a.next;
            shape.alternate=a.target();
            if (shape.alternate==boundary) {
                shape.join=shape.end=boundary;
                return shape;
            }
        } else {
            for (unsigned at=i.next;at<boundary;) {
                const auto op=decode(code,at,true,true);
                if (op.next<=at || op.next>boundary)
                    refuse(at,"mesh SAVEEXEC then arm splits an instruction");
                if (restores(op) || inverts(op)) {
                    shape.alternate=at;
                    break;
                }
                // A standalone SAVEEXEC followed by an EXECZ still uses
                // the existing narrowing and skip path, including setup
                // scheduled before that branch.
                if (standalone && op.name=="s_cbranch_execz") return SaveExecShape{};
                if (op.name.rfind("s_endpgm",0)==0) break;
                if (op.branch() || op.name=="s_and_saveexec_b64")
                    refuse(at,"mesh SAVEEXEC then arm is not straight-line");
                at=op.next;
            }
            if (!shape.alternate)
                refuse(i.pc,"mesh SAVEEXEC then arm lacks a saved-mask restore or inverse");
        }
        const auto find_restore=[&](unsigned join) {
            shape.join=join;
            // The common scalar tail executes with either reaching EXEC.
            for (unsigned at=join;at<boundary;) {
                const auto op=decode(code,at,true,true);
                if (op.next<=at || op.next>boundary) break;
                if (restores(op)) {
                    shape.reset=at;
                    shape.end=op.next;
                    return true;
                }
                if (!saveexec_scalar_tail(op)) break;
                const unsigned count=op.enc==Encoding::Smem ? memory_count(op) :
                    op.enc==Encoding::Sop1 || op.enc==Encoding::Sop2 || op.enc==Encoding::Sopk ? 1u : 0u;
                for (unsigned j=0;j<count;++j) shape.gap_writes.insert(op.dst+j);
                at=op.next;
            }
            return false;
        };
        const auto inv=decode(code,shape.alternate,true,true);
        if (inverts(inv)) {
            const auto b=inv.next<boundary ? decode(code,inv.next,true,true) : Inst{};
            shape.else_begin=inv.next;
            if (b.name=="s_cbranch_execz") {
                if (b.target()<=b.next || b.target()>=boundary)
                    refuse(i.pc,"mesh SAVEEXEC else arm leaves the lane skip");
                if (!find_restore(b.target()))
                    refuse(i.pc,"mesh SAVEEXEC else arm does not restore the saved EXEC");
                shape.else_begin=b.next;
            } else {
                // With a vector-only else arm the compiler can omit its EXECZ.
                // Require a local restore before returning to an enclosing arm.
                for (unsigned at=inv.next;at<boundary;) {
                    const auto op=decode(code,at,true,true);
                    if (restores(op) && op.next<=boundary) {
                        shape.join=shape.reset=at;
                        shape.end=op.next;
                        return shape;
                    }
                    if (op.next<=at || op.next>boundary) break;
                    at=op.next;
                }
                if (!can_join_skip || boundary+4>code.size() || word(code,boundary)!=0xbefe04c1)
                    refuse(i.pc,"mesh SAVEEXEC else arm does not end at a full EXEC restore");
                shape.join=shape.end=boundary;
            }
        } else {
            if (!find_restore(shape.alternate))
                refuse(i.pc,"mesh SAVEEXEC else arm lacks the saved-mask inverse");
        }
        return shape;
    };
    auto validate_saveexec=[&](const Inst &head,SaveExecShape matched,bool allow_cmpx=true) {
        // Parse only complete regions, innermost first for scalar clobbers.
        // Their inverse, EXECZ and restore words are never visited as arm instructions.
        struct ArmScan { unsigned start, at; };
        const auto &outer=saveexec_shapes.emplace(head.pc,std::move(matched)).first->second;
        std::vector<ArmScan> arms{{head.pc,outer.then_begin}};
        std::optional<unsigned> scalar_branch;
        while (!arms.empty()) {
            auto &scan=arms.back();
            auto &shape=saveexec_shapes.at(scan.start);
            auto &writes=shape.then_writes;
            if (scan.at==shape.alternate) {
                for (unsigned r : {shape.saved,shape.saved+1}) {
                    if (writes.count(r))
                        refuse(scan.start,"mesh SAVEEXEC then arm overwrites the saved EXEC");
                    if (shape.gap_writes.count(r))
                        refuse(shape.reset,"mesh SAVEEXEC restore lacks its reaching parent EXEC");
                }
                for (unsigned at=shape.else_begin;at && at<shape.join;) {
                    const auto op=decode(code,at,true,true);
                    const string name(op.name);
                    if (op.next<=at || op.next>shape.join)
                        refuse(at,"mesh SAVEEXEC else arm splits an instruction");
                    if (saveexec_wait(op)) {
                        at=op.next;
                        continue;
                    }
                    // Implicit mask readers and cross-lane moves would see the wave, not this lane.
                    if (op.dst<256 || (op.enc!=Encoding::Vop1 && op.enc!=Encoding::Vop2 && op.enc!=Encoding::Vop3 &&
                        op.enc!=Encoding::Mix) || op.dpp_control || name.find("cndmask")!=string::npos ||
                        name.find("_co_")!=string::npos || name.find("div_")!=string::npos || name.find("lane")!=string::npos ||
                        std::any_of(op.src.begin(),op.src.end(),[](unsigned s) { return s==126 || s==127 || s==252; }))
                        refuse(at,"mesh SAVEEXEC else arm is not vector-only");
                    // VOP2's second source is always a VGPR.
                    for (unsigned j=0;j<(op.enc==Encoding::Vop3 || op.enc==Encoding::Mix ? 3u : 1u);++j)
                        if (writes.count(op.src[j]))
                            refuse(at,"mesh SAVEEXEC else arm reads a scalar the then arm writes");
                    if ((name=="v_lshlrev_b64" || name=="v_lshrrev_b64") && op.src[1]<=104 && writes.count(op.src[1]+1))
                        refuse(at,"mesh SAVEEXEC else arm reads a scalar the then arm writes");
                    at=op.next;
                }
                arms.pop_back();
                if (!arms.empty()) {
                    auto &parent_writes=saveexec_shapes.at(arms.back().start).then_writes;
                    parent_writes.insert(shape.saved); parent_writes.insert(shape.saved+1);
                    parent_writes.insert(writes.begin(),writes.end());
                    parent_writes.insert(shape.gap_writes.begin(),shape.gap_writes.end());
                }
                continue;
            }
            const auto at=scan.at;
            const auto op=decode(code,at,true,true);
            if (op.next<=at || op.next>shape.alternate)
                refuse(at,"mesh SAVEEXEC then arm splits an instruction");
            if (op.name=="s_and_saveexec_b64") {
                // A direct parent restore discards the child's EXEC. An inverse
                // would use it and route the child's inactive lanes into the else arm.
                const bool can_share_exit=shape.reset==shape.alternate &&
                    decode(code,shape.reset,true,true).name=="s_mov_b64";
                const auto child_shape=match_saveexec(op,shape.alternate,false,can_share_exit,shape.else_begin!=0);
                const auto &child=saveexec_shapes.emplace(at,child_shape).first->second;
                shape.contains_child=true;
                scan.at=child.end;
                arms.push_back({at,child.then_begin});
                continue;
            }
            // The EXEC copy opening a CMPX region. The work up to the CMPX runs under this arm's EXEC and
            // is scanned as part of it; the CMPX then enters the region's own arm.
            if (allow_cmpx) if (const auto cmpx_child=match_cmpx_child(op,shape.alternate,!shape.else_begin)) {
                saveexec_shapes.insert_or_assign(at,*cmpx_child);
                cmpx_children[cmpx_child->cmpx]=at;
                shape.contains_child=true;
                writes.insert(op.dst); writes.insert(op.dst+1);
                scan.at=op.next;
                continue;
            }
            if (const auto child_at=cmpx_children.find(at); child_at!=cmpx_children.end()) {
                const auto child_start=child_at->second;
                scan.at=saveexec_shapes.at(child_start).end;
                arms.push_back({child_start,saveexec_shapes.at(child_start).then_begin});
                continue;
            }
            scan.at=op.next;
            const string name(op.name);
            const bool scalar=op.enc==Encoding::Sop1 || op.enc==Encoding::Sop2 || op.enc==Encoding::Sopk ||
                op.enc==Encoding::Vop1 || op.enc==Encoding::Vop3 || op.enc==Encoding::Vopc;
            const auto mask_reg=op.src[0]==126 ? op.src[1] : op.src[0];
            const bool and_exec=op.src[0]==126 || op.src[1]==126;
            // The regular SCC emitter can also branch on a local 32-bit
            // compare once both inputs are proven wave-uniform.
            if (op.enc==Encoding::Sopc && op.op<12 && op.next<shape.alternate &&
                (op.src[0]<106 || constant32(op,op.src[0])) && (op.src[1]<106 || constant32(op,op.src[1]))) {
                const auto jump=decode(code,op.next,true,true);
                if ((jump.name=="s_cbranch_scc0" || jump.name=="s_cbranch_scc1") &&
                    jump.target()>jump.next && jump.target()<=shape.alternate) {
                    saveexec_tests.emplace(at,SaveExecTest{jump.pc,std::nullopt});
                    saveexec_test_branches.emplace(jump.pc,at);
                }
            }
            const bool and_pair=name=="s_and_b64" && !(op.dst&1) && op.dst<=106 && and_exec &&
                mask_reg<=104 && !(mask_reg&1);
            const bool vcc_test=op.dst==106 && (and_pair ||
                (layout.wave32 && and_exec && name=="s_and_b32" && mask_reg<106));
            if (and_pair || vcc_test) {
                bool scc_intact=true;
                for (unsigned pos=op.next;pos<shape.alternate;) {
                    const auto next=decode(code,pos,true,true);
                    if (next.next<=pos || next.next>shape.alternate) break;
                    const bool scc=next.name=="s_cbranch_scc0" || next.name=="s_cbranch_scc1";
                    const bool vcc=next.name=="s_cbranch_vccz" || next.name=="s_cbranch_vccnz";
                    if ((scc && scc_intact) || (vcc && vcc_test)) {
                        if (next.target()<=next.next || next.target()>shape.alternate)
                            refuse(next.pc,"mesh SAVEEXEC VCC branch must jump forward within the then arm");
                        saveexec_tests.emplace(at,SaveExecTest{pos,mask_reg});
                        saveexec_test_branches.emplace(pos,at);
                        break;
                    }
                    if (saveexec_wait(next)) {
                        pos=next.next;
                        continue;
                    }
                    const auto reads_test=[&](unsigned src) {
                        return src==op.dst || src==op.dst+1 || src==126 || src==127 || src==251 || src==252;
                    };
                    const unsigned sources=next.enc==Encoding::Vop1 ? 1u : next.enc==Encoding::Vop2 ? 2u : 3u;
                    const bool vector=(next.enc==Encoding::Vop1 || next.enc==Encoding::Vop2 ||
                        next.enc==Encoding::Vop3 || next.enc==Encoding::Mix) && next.dst>=256 &&
                        !next.dpp_control && !carry_destination(next) && next.name.find("cndmask")==Name::npos &&
                        next.name.find("lane")==Name::npos && next.name.find("div_")==Name::npos &&
                        !std::any_of(next.src.begin(),next.src.begin()+sources,reads_test) &&
                        !((next.name=="v_lshlrev_b64" || next.name=="v_lshrrev_b64") && reads_test(next.src[1]+1));
                    if (!vector) {
                        const unsigned mask_hi=mask_reg+(and_pair ? 1u : 0u);
                        if (next.enc==Encoding::Smem || next.enc==Encoding::Sopc ||
                            !saveexec_scalar_tail(next) || next.dst==op.dst || next.dst==op.dst+1 ||
                            (next.dst>=mask_reg && next.dst<=mask_hi) ||
                            std::any_of(next.src.begin(),next.src.end(),reads_test))
                            break;
                        scc_intact=false;
                    }
                    pos=next.next;
                }
                if (vcc_test && !saveexec_tests.count(at))
                    refuse(at,"mesh SAVEEXEC VCC test requires a VCC or SCC branch with an independent schedule");
                if (saveexec_tests.count(at)) {
                    writes.insert(op.dst); writes.insert(op.dst+1);
                    continue;
                }
            }
            const bool mask_copy=name=="s_and_b64" && op.dst<=104 && !(op.dst&1) && mask_reg<=106 &&
                !(mask_reg&1) && and_exec;
            const bool mask_select=name=="s_cselect_b64" && op.dst<=104 && !(op.dst&1) &&
                op.src[0]==126 && op.src[1]==128;
            if (mask_copy || mask_select) shape.needs_exact_exec=true;
            const auto carry=carry_destination(op);
            if ((scalar && (op.dst==126 || op.dst==127)) || (carry && (*carry==125 || *carry==126 || *carry==127)) ||
                name.rfind("v_cmpx",0)==0 ||
                name.find("exec")!=string::npos || op.dpp_control ||
                (!mask_copy && !mask_select &&
                 std::any_of(op.src.begin(),op.src.end(),[](unsigned s) { return s==126 || s==127 || s==252; })))
                refuse(at,"mesh SAVEEXEC then arm depends on EXEC");
            // A VCC write in the then arm changes the wave's reaching VCC at the join.
            // The arm may use its own bit, but the merged VCC is clobbered.
            if (carry) { writes.insert(*carry); writes.insert(*carry+1); }
            if (name.rfind("v_div_scale",0)==0)
                refuse(at,"mesh SAVEEXEC then arm writes VCC");
            if (name.find("lane")!=string::npos && name!="v_readfirstlane_b32")
                refuse(at,"mesh SAVEEXEC then arm reads another lane");
            if (op.enc==Encoding::Export || op.enc==Encoding::Lds || name.rfind("s_sendmsg",0)==0 ||
                name=="s_barrier" || name.rfind("s_endpgm",0)==0 || name.find("pc_")!=string::npos ||
                ((op.enc==Encoding::Mubuf || op.enc==Encoding::Image) &&
                 (name.find("store")!=string::npos || name.find("atomic")!=string::npos)))
                refuse(at,"mesh SAVEEXEC then arm has a wave or memory side effect");
            if (op.branch()) {
                if (op.target()<=at || op.target()>shape.alternate)
                    refuse(at,"mesh SAVEEXEC then arm branches out of the arm");
                if (!scalar_branch) scalar_branch=at;
            }
            if (op.enc==Encoding::Smem) {
                for (unsigned j=0;j<memory_count(op);++j) writes.insert(op.dst+j);
            } else if (scalar && op.dst<=107) {
                // A 32-bit SALU result writes one SGPR. Lane masks (compares, b64 forms) and anything else
                // still count as a pair.
                const bool salu=op.enc==Encoding::Sop1 || op.enc==Encoding::Sop2 || op.enc==Encoding::Sopk;
                writes.insert(op.dst);
                if (!salu || name.find("64")!=string::npos) writes.insert(op.dst+1);
            }
        }
        if (scalar_branch && outer.contains_child)
            refuse(*scalar_branch,"mesh scalar branch crosses a nested SAVEEXEC region");
    };
    // narrowed_from: the parent skip's guard, when this per-lane skip opened right after one CMPX narrowed it.
    struct Skip { unsigned start,end; Edge entry; bool per_lane; string guard, wave_guard, narrowed_from{}; };
    std::vector<Skip> skip_parents;
    std::optional<Skip> exec_skip;
    auto staged_export_guard=[&] {
        if (branch || !exec_skip || exec_skip->guard!=lane_active || exec_skip->wave_guard!=wave_active)
            return false;
        auto supported_skip=[&](const Skip &skip) {
            if (!covered_by(lane_active,skip.guard)) return false;
            const auto count=export_count_masks.find(skip.guard);
            return skip.per_lane || (count!=export_count_masks.end() && count->second.wave==skip.wave_guard);
        };
        return supported_skip(*exec_skip) && std::all_of(skip_parents.begin(),skip_parents.end(),supported_skip) &&
            (lane_limits.count(lane_active) || export_count_masks.count(lane_active) ||
             std::any_of(skip_parents.begin(),skip_parents.end(),[&](const Skip &parent) {
                 return lane_limits.count(parent.guard) || export_count_masks.count(parent.guard);
             }));
    };
    alu.check_graphics_read=[&](unsigned reg,const string &value) {
        const auto required=value_limits.find(value);
        if (required==value_limits.end()) return;
        // In a per-lane or whole-wave skip on lane_active, lanes outside it execute no effect.
        if (exec_skip && (exec_skip->guard==lane_active ||
            (branch && branch->masks && covered_by(lane_active,exec_skip->guard)))) {
            for (auto active=lane_active; !active.empty();) {
                const auto limit=lane_limits.find(active);
                // A read under a smaller lane count stays inside the lanes that defined the value.
                if (limit!=lane_limits.end() && (limit->second==required->second ||
                    bounded_by(limit->second,required->second))) return;
                const auto parent=mask_parent.find(active);
                active=parent==mask_parent.end() ? string{} : parent->second;
            }
        }
        refuse(alu.graphics_pc,"mesh register read outside its proven lane range: "+to_string(reg));
    };
    auto exec_nonempty_known=[&] {
        return full_exec || !wave_active.empty() || (exec_skip && exec_skip->guard==lane_active);
    };
    auto whole_wave_execution=[&] {
        return full_exec || (exec_skip && !exec_skip->per_lane && exec_skip->guard==lane_active &&
            !wave_active.empty());
    };
    auto vcc_changed=[](const Edge &entry,const auto &regs) {
        for (auto r:{106u,107u,vcc_words,vcc_words+1,vcc_nonempty}) {
            const auto old=entry.regs.find(r), now=regs.find(r);
            const auto a=old==entry.regs.end() ? std::string_view{} : std::string_view(old->second);
            const auto b=now==regs.end() ? std::string_view{} : std::string_view(now->second);
            if (a!=b) return true;
        }
        return false;
    };
    // A MUBUF load without OFFEN, with a uniform IDXEN index if any and a constant or uniform SOFFSET, reads
    // the same address in every lane. Read before the load: its destination may be its own index register.
    auto uniform_buffer_address=[&](const Inst &i) {
        if ((i.a&0x1000) || memory_stored) return false;
        // Inspect reaching values before an overlapping destination can replace
        // them. The load itself validates both the shape and its source reads.
        const auto uniform_register=[&](unsigned r) {
            const auto it=alu.graphics_registers.find(r);
            return it!=alu.graphics_registers.end() && !it->second.empty() && uniform(it->second)==it->second;
        };
        if ((i.a&0x2000) && !uniform_register(256+(i.b&255))) return false;
        const unsigned soffset=(i.b>>24)&255;
        if (constant32(i,soffset)) return true;
        return soffset<106 && uniform_register(soffset);
    };
    // Until the shader stores to memory, such a load returns the same dwords in every lane. Mark them uniform
    // under the same conditions as the heap typed load, so v_readfirstlane can read them.
    auto mark_uniform_buffer_load=[&](const Inst &i,unsigned count) {
        for (unsigned j=0;j<count;++j) {
            const auto word=alu.read(256+i.dst+j);
            if (word.empty()) continue;
            if (full_exec) uniform_values.insert(word);
            else if (whole_wave_execution() && !branch) active_uniform[word]={lane_active,word};
        }
    };
    unsigned mask_generation=0x1000000;
    auto merge_edges=[&](const Edge &first, const string &l, const string &r, const string &limit=string{}) {
        auto phi=[&](const string &a,const string &b) {
            const auto v=ir.value("phi i32 [ "+a+", %"+l+" ], [ "+b+", %"+r+" ]");
            if (uniform_join && group_uniform_value(a) && group_uniform_value(b)) group_uniform.insert(v);
            return v;
        };
        const bool partial_zero=!layout.texture_heap_slot_map && alu.options.mesh_partial_zero;
        if (!branch || !branch->masks) remember_partial();
        std::map<unsigned,std::pair<Symbol,string>> masks;
        for (unsigned reg=0;reg<=104;reg+=2) {
            const auto bit=[&](const Symbol &s,const auto &regs) -> string {
                if ((s.type!=Symbol::Type::lane_mask && s.type!=Symbol::Type::uniform_mask) || s.offset) return {};
                auto it=regs.find(1024+s.value);return it==regs.end() ? string{} : it->second;
            };
            const auto a=bit(first.symbols[reg],first.regs), b=bit(state[reg],alu.graphics_registers);
            if (a.empty() || b.empty() || first.symbols[reg]==state[reg]) continue;
            if (!layout.wave32 && (first.symbols[reg+1].value!=first.symbols[reg].value ||
                state[reg+1].value!=state[reg].value || first.symbols[reg+1].offset!=1 || state[reg+1].offset!=1 ||
                first.symbols[reg+1].type!=first.symbols[reg].type || state[reg+1].type!=state[reg].type)) continue;
            const auto id=mask_generation++;
            masks.emplace(reg,std::make_pair(Symbol{Symbol::Type::lane_mask,id,0},a==b ? a : phi(a,b)));
        }
        for (const auto &[reg,v] : first.regs) alu.graphics_registers.try_emplace(reg);
        for (auto &[reg,v] : alu.graphics_registers) {
            const auto a=first.regs.find(reg);
            const string entry = partial_zero && reg>=256 ? "0" : string{};
            const auto right_limit=value_limits.find(v);
            if (!partial_zero && !limit.empty() && reg>=256 && reg<512 && partial_writes.count(reg) &&
                !first.partial.count(reg) &&
                (a==first.regs.end() || a->second.empty() || value_limits.count(a->second)) && !v.empty() &&
                (right_limit==value_limits.end() || right_limit->second==limit)) {
                // The skipped edge never reaches a lane satisfying this
                // bound. Record the bound on the phi before any later read.
                const auto bits=alu.graphics_bits(v);
                v=phi("0",v);
                alu.record_graphics_bits(v,bits);
                value_limits.emplace(v,limit);
                continue;
            }
            if (a==first.regs.end()) {
                if (partial_zero && reg>=256 && !v.empty() && !entry.empty()) {
                    v=phi(entry,v);
                    continue;
                }
                v.clear();
            } else if (a->second.empty() || v.empty()) {
                if (partial_zero && reg>=256) {
                    const auto value=!a->second.empty() ? a->second : v;
                    if (!value.empty() && !entry.empty()) {
                        v=a->second.empty() ? phi(entry,value) : phi(value,entry);
                        continue;
                    }
                }
                v.clear();
            }
            else if (a->second!=v) {
                const auto left_limit=value_limits.find(a->second);
                if (left_limit!=value_limits.end() && right_limit!=value_limits.end() &&
                    left_limit->second!=right_limit->second) {
                    v.clear();
                    continue;
                }
                const auto av=uniform(a->second), bv=uniform(v);
                const auto bits=alu.graphics_bits(a->second)&alu.graphics_bits(v);
                const auto lhs=root_values.find(a->second), rhs=root_values.find(v);
                v=phi(a->second,v);
                if (lhs!=root_values.end() && rhs!=root_values.end() && same_bits(lhs->second,rhs->second))
                    root_values.emplace(v,lhs->second);
                alu.record_graphics_bits(v,bits);
                if (left_limit!=value_limits.end()) value_limits.emplace(v,left_limit->second);
                else if (right_limit!=value_limits.end()) value_limits.emplace(v,right_limit->second);
                if ((!branch || (!branch->lane_else && !branch->masks)) && !av.empty() && !bv.empty())
                    active_uniform[v]={lane_active,av==bv ? av : phi(av,bv)};
            }
        }
        for (unsigned j=0;j<state.size();++j) {
            if (!(first.symbols[j]==state[j]))
                state[j].type=j<106 && alu.graphics_registers.count(j) &&
                    !alu.graphics_registers.at(j).empty() ? Symbol::Type::unknown : Symbol::Type::unbound;
        }
        for (const auto &[reg,entry] : masks) {
            state[reg]=entry.first;
            if (!layout.wave32) {state[reg+1]=entry.first;state[reg+1].offset=1;}
            alu.graphics_registers[1024+entry.first.value]=entry.second;
        }
        if (exchanged_group!=first.group) exchanged_group.clear();
        partial_writes.insert(first.partial.begin(),first.partial.end());
    };
    auto save_edge=[&]() { return Edge{state,alu.graphics_registers,exchanged_group,partial_writes}; };
    // Full EXEC returns: a partial VGPR keeps only a value tagged with the lane count that defined
    // it, which check_graphics_read enforces on every later read.
    auto keep_bounded_partials=[&] {
        std::set<unsigned> kept;
        for (auto r : partial_writes) {
            const auto it=alu.graphics_registers.find(r);
            if (it!=alu.graphics_registers.end() && value_limits.count(it->second)) kept.insert(r);
            else alu.write(r,{});
        }
        partial_writes=std::move(kept);
    };
    struct Incoming {
        Edge edge;
        string label, lane, wave;
        bool full;
    };
    std::map<unsigned,std::vector<Incoming>> forward;
    bool live=true;
    // A diamond joined and only EXEC-independent scalar work has run since (see the EXEC restore).
    bool diamond_joined=false;
    unsigned next_edge=0;
    auto arrive=[&](unsigned target) {
        string label="mesh_edge"+to_string(next_edge++);
        forward[target].push_back({save_edge(),label,lane_active,wave_active,full_exec});
        return label;
    };
    auto restore=[&](const Edge &e) {
        state=e.symbols; alu.graphics_registers=e.regs; exchanged_group=e.group; partial_writes=e.partial;
    };
    auto apply_exec=[&](const ExecMask &mask) {
        full_exec=mask.full;
        lane_active=mask.lane; wave_active=mask.wave;
        exec_value[0]=mask.words[0]; exec_value[1]=mask.words[1];
    };
    constexpr Word ccdist0_vector=1u<<22;
    struct DistanceChannel { const ShaderSemantic *semantic=nullptr; unsigned column=0; };
    auto pos1_channels=[&](unsigned pc,unsigned channels) {
        const auto control=reflected ? reflected->mesh_clip_control : 0;
        const unsigned clip=control&15, cull=(control>>8)&15;
        // With a single CCDIST0 vector and no misc outputs, POS1 carries
        // the distance in each enabled hardware channel. Clip and cull
        // have separate DXIL signature components, in semantic order.
        if (!(control&ccdist0_vector) || (control&~(ccdist0_vector|0x0f0f)) ||
            (clip&cull) || !channels || channels!=(clip|cull))
            refuse(pc,"unmapped mesh export target 13");
        std::array<DistanceChannel,4> mapped{};
        for (unsigned kind : {D3D_NAME_CLIP_DISTANCE,D3D_NAME_CULL_DISTANCE}) {
            std::vector<const ShaderSemantic *> rows;
            for (const auto &s:reflected->output_signature) {
                if (s.system==D3D_NAME_RENDER_TARGET_ARRAY_INDEX || s.system==D3D_NAME_VIEWPORT_ARRAY_INDEX ||
                    s.name=="PSIZE")
                    refuse(pc,"ambiguous mesh POS1 signature");
                if (s.system==kind) rows.push_back(&s);
            }
            std::sort(rows.begin(),rows.end(),[](const auto *a,const auto *b) { return a->index<b->index; });
            unsigned enabled=kind==D3D_NAME_CLIP_DISTANCE ? clip : cull;
            const ShaderSemantic *previous=nullptr;
            for (const auto *s:rows) {
                if (s->component!=3 || !s->mask || s->mask>15 || (previous && previous->index==s->index))
                    refuse(pc,"invalid mesh POS1 distance signature");
                previous=s;
                for (unsigned col=0;col<4;++col) {
                    if (!(s->mask&(1u<<col))) continue;
                    if (!enabled) refuse(pc,"mesh POS1 distance signature does not match clip/cull control");
                    unsigned c=0;
                    while (!(enabled&(1u<<c))) ++c;
                    mapped[c]={s,col};
                    enabled &= ~(1u<<c);
                }
            }
            if (enabled) refuse(pc,"mesh POS1 distance signature does not match clip/cull control");
        }
        return mapped;
    };
    std::optional<unsigned> pending_saveexec_restore;
    // A uniform scalar loop (#3703): one header, one back edge (s_cbranch_scc0/scc1 or s_branch), and a body of
    // the scalar ALU above, scalar compares, scalar loads, waits and forward exits past the back edge. The pass
    // stays forward-only: carried SGPRs and SCC live in local slots that are stored before the header and at the
    // back edge and loaded in the header.
    std::map<unsigned,std::vector<unsigned>> back_edges;
    for (unsigned at=0;at<code.size();) {
        // A word without a known opcode ends the scan. The forward pass refuses it if it gets there,
        // and refuses any back edge the scan did not record.
        gfx1013::Instruction op{};
        try { op=gfx1013::probe_instruction(code,at); } catch (const UnsupportedComputeShader &) { break; }
        if (op.name.empty() || !op.size) break;
        const auto w=word(code,at);
        const unsigned sopp=(w>>16)&127;
        if ((w&0xff800000u)==0xbf800000u && (sopp==2 || (sopp>=4 && sopp<=9))) {
            const int64_t target=int64_t(at)+4+4*int64_t(int16_t(w&0xffff));
            if (target>=0 && target<=int64_t(at)) back_edges[unsigned(target)].push_back(at);
        }
        at+=op.size;
    }
    struct MeshLoop { unsigned head, back; std::vector<std::pair<unsigned,string>> slots; };
    std::optional<MeshLoop> loop;
    unsigned pc = 0;
    auto open_loop=[&](const std::vector<unsigned> &backs) {
        const unsigned head=pc, back=backs.front();
        if (backs.size()!=1) refuse(head,"mesh loop needs exactly one back edge");
        if (branch || allocated || (!full_exec && !exec_skip) || (exec_skip && back>=exec_skip->end))
            refuse(head,"mesh loop outside a uniform scalar region");
        for (const auto &edge : forward)
            if (edge.first>head && edge.first<=back) refuse(head,"mesh loop is entered other than at its header");
        // A value the body writes is carried into the next iteration when one pass reads it before that write,
        // or when an exit branch comes before that write (the exit then sees the previous iteration's value).
        // A value the body never writes keeps its entry value. SCC (128) is tracked like an SGPR.
        std::set<unsigned> written, read_first, before_exit, carried;
        bool exited=false;
        // Operands name SGPRs below 106; 128 there is the inline constant 0, so SCC reads go through read_scc.
        const auto read=[&](unsigned r) { if (r<106 && !written.count(r)) read_first.insert(r); };
        const auto read_scc=[&] { if (!written.count(128)) read_first.insert(128); };
        const auto write=[&](unsigned r) { written.insert(r); if (!exited) before_exit.insert(r); };
        // Scalar ALU forms here that leave SCC unchanged; every other one writes it.
        static const std::set<string> keeps_scc{"s_mov_b32","s_movk_i32","s_cselect_b32","s_mul_i32","s_mul_hi_u32",
            "s_mul_hi_i32","s_mulk_i32","s_brev_b32","s_bfm_b32","s_pack_ll_b32_b16","s_pack_lh_b32_b16",
            "s_pack_hh_b32_b16"};
        unsigned at=head;
        while (at<=back) {
            const auto i=decode(code,at,true,true);
            const string name(i.name);
            if (i.enc==Encoding::Smem) {
                const unsigned offset_reg=i.b>>25, count=memory_count(i);
                if (!(i.op<=4 || (i.op>=8 && i.op<=12)) || i.dst+count>106 || i.src[0]>=104 ||
                    (offset_reg!=125 && offset_reg>=106))
                    refuse(at,"mesh loop body holds an unsupported scalar load");
                for (unsigned j=0;j<(i.op>=8 ? 4u : 2u);++j) read(i.src[0]+j);
                if (offset_reg!=125) read(offset_reg);
                for (unsigned j=0;j<count;++j) write(i.dst+j);
            } else if (i.enc==Encoding::Sopp && (name=="s_waitcnt" || name=="s_nop" || name=="s_clause")) {
            } else if (i.enc==Encoding::Sopp && at==back) {
                if (i.target()!=head || (name!="s_cbranch_scc0" && name!="s_cbranch_scc1" && name!="s_branch"))
                    refuse(at,"mesh loop back edge needs SCC or an unconditional branch");
                if (name!="s_branch") read_scc();
            } else if (i.enc==Encoding::Sopp && (name=="s_cbranch_scc0" || name=="s_cbranch_scc1")) {
                if (i.target()<=back || i.target()>=code.size() || (exec_skip && i.target()>exec_skip->end))
                    refuse(at,"mesh loop exit must branch forward past the back edge");
                read_scc();
                exited=true;
            } else if (i.enc==Encoding::Sopc && (name.rfind("s_cmp",0)==0 || name.rfind("s_bitcmp",0)==0) &&
                       lane_free(i.src[0]) && lane_free(i.src[1])) {
                read(i.src[0]); read(i.src[1]);
                write(128);
            } else if ((i.enc==Encoding::Sop1 || i.enc==Encoding::Sop2 || i.enc==Encoding::Sopk) &&
                       scalar_alu32.count(i.name) && i.dst<106 && lane_free(i.src[0]) &&
                       (i.enc!=Encoding::Sop2 || lane_free(i.src[1]))) {
                if (i.enc!=Encoding::Sopk) read(i.src[0]);
                if (i.enc==Encoding::Sop2) read(i.src[1]);
                if (name=="s_addk_i32" || name=="s_mulk_i32") read(i.dst);
                if (name=="s_cselect_b32" || name=="s_addc_u32" || name=="s_subb_u32") read_scc();
                write(i.dst);
                if (!keeps_scc.count(name)) write(128);
            } else {
                refuse(at,"mesh loop body holds an unsupported instruction: "+name);
            }
            if (at==back) break;
            at=i.next;
        }
        if (at!=back) refuse(head,"mesh loop back edge splits an instruction");
        std::vector<std::pair<unsigned,string>> slots;
        for (auto r : written) {
            const bool read_early=read_first.count(r), exit_early=!before_exit.count(r);
            if (!read_early && !exit_early) continue;
            const auto value=alu.graphics_registers.find(r);
            const bool known=value!=alu.graphics_registers.end() && !value->second.empty() &&
                (r==128 || state[r].numeric());
            // A value seen only at an early exit may stay unbound there: a later read of it refuses.
            if (!known && !read_early) continue;
            if (!known)
                refuse(head,r==128 ? string("mesh loop reads SCC before the body defines it, without a known entry value")
                                   : "mesh loop carries a register without a numeric entry value: s"+to_string(r));
            carried.insert(r);
            slots.emplace_back(r,"%mesh_loop"+to_string(head)+(r==128 ? string("_scc") : "_s"+to_string(r)));
        }
        for (const auto &[r,slot] : slots) {
            ir.setup<<"  "<<slot<<" = alloca i32, align 4\n";
            ir.body<<"  store i32 "<<alu.graphics_registers.at(r)<<", i32* "<<slot<<", align 4\n";
        }
        ir.body<<"  br label %mesh_loop"<<head<<"\nmesh_loop"<<head<<":\n";
        for (auto r : written) if (!carried.count(r)) alu.write(r,{});
        for (const auto &[r,slot] : slots) alu.write(r,ir.value("load i32, i32* "+slot+", align 4"));
        group_flow=false;
        loop=MeshLoop{head,back,std::move(slots)};
    };
    string last_name, carried_lane;  // the last fully lowered instruction; a lane set carried to a parent skip close
    unsigned carried_at=~0u;  // the pc whose skip closes set carried_lane; it describes no other pc
    unsigned last_end=~0u;
    while (pc < code.size()) {
        // All handled scalar branches are forward, so every predecessor is
        // available when we reach its target. Funnel arbitrary fan-in into
        // binary PHI blocks, preserving descriptor and mask provenance too.
        if (!live && !forward.count(pc)) {
            auto next=forward.lower_bound(pc);
            if (next==forward.end()) refuse(pc,"mesh forward branch has no reachable successor");
            pc=next->first;
        }
        if (forward.count(pc)) {
            diamond_joined=false;  // another path arrives between the join and the restore
            if (live) ir.body<<"  br label %"<<arrive(pc)<<"\n";
            auto incoming=std::move(forward.at(pc)); forward.erase(pc);
            carried_lane.clear();  // another path arrives: the carried lane set no longer describes the state
            for (const auto &in : incoming)
                if (in.full!=full_exec || in.lane!=lane_active || in.wave!=wave_active)
                    refuse(pc,"mesh scalar branch merges different EXEC definitions");
            restore(incoming[0].edge);
            string current=incoming[0].label;
            ir.body<<current<<":\n";
            for (size_t j=1;j<incoming.size();++j) {
                const auto join="mesh_phi"+to_string(next_edge++);
                ir.body<<"  br label %"<<join<<"\n"<<incoming[j].label<<":\n  br label %"<<join<<"\n"<<join<<":\n";
                const auto first=save_edge();
                restore(incoming[j].edge);
                uniform_join=group_flow;
                merge_edges(first,current,incoming[j].label);
                uniform_join=false;
                current=join;
            }
            live=true;
        }
        bool closed_nested_skip=false;
        auto close_skip=[&]() {
            const auto tag=to_string(exec_skip->start);
            ir.body<<"  br label %mesh_done"<<tag<<"\nmesh_done"<<tag<<":\n  br label %mesh_resume"<<tag
                   <<"\nmesh_resume"<<tag<<":\n";
            if (exec_skip->per_lane) {
                // A SALU write was made by each active wave. Inactive lanes
                // skipped that invocation; deny later reads of changed scalar
                // definitions. Vector values keep their actual incoming edge.
                if (vcc_changed(exec_skip->entry,alu.graphics_registers)) {
                    alu.write(106,{}); alu.write(107,{});
                    state[106]={}; state[107]={};
                }
                for (unsigned r=0;r<=128;++r) {
                    auto now=alu.graphics_registers.find(r), old=exec_skip->entry.regs.find(r);
                    if (now!=alu.graphics_registers.end() && (old==exec_skip->entry.regs.end() || now->second!=old->second)) {
                        now->second.clear();
                        if (r==106 || r==107) alu.after_graphics_write(r);
                        if (r<128) state[r].type=Symbol::Type::unbound;
                    }
                }
            }
            const auto limit=lane_limits.find(exec_skip->guard);
            // A nested skip that closed at this same instruction (see Skip::narrowed_from) leaves its
            // narrowed mask in lane_active, but every register is exact again for the guard's lanes.
            const bool guard_lanes=exec_skip->guard==lane_active ||
                (carried_at==pc && !carried_lane.empty() && carried_lane==exec_skip->guard);
            carried_lane.clear();
            const bool retain=skip_parents.empty() && guard_lanes &&
                !branch && forward.empty() && limit!=lane_limits.end();
            merge_edges(exec_skip->entry,"mesh_empty"+tag,"mesh_done"+tag,retain ? limit->second : string{});
            // Exact for the guard's lanes, a skip opened straight after a CMPX makes the parent exact too,
            // so the lane set carries through any depth of skips closing here.
            const auto narrowed_from=exec_skip->per_lane && guard_lanes ? exec_skip->narrowed_from : string{};
            exec_skip.reset();
            if (!skip_parents.empty()) {
                exec_skip=std::move(skip_parents.back());skip_parents.pop_back();
                carried_lane=narrowed_from; carried_at=pc;  // read by the parent's close or an EXEC restore at pc
                if (pc==exec_skip->end) return true;
                closed_nested_skip=true;
            }
            return false;
        };
        // A saveexec diamond may join where its enclosing lane skip ends. Merge
        // the diamond first so the skip closes over the joined register file.
        const bool join_at_skip_end=branch && branch->joins_skip_end && exec_skip && pc==exec_skip->end && pc==branch->join;
        if (exec_skip && pc==exec_skip->end && !join_at_skip_end && close_skip()) continue;
        if (branch && pc==branch->alternate) {
            if (pc==branch->join || branch->lane_else) {
                branch->first=save_edge();
                terminate_arm(branch->start,true);
            }
            restore(branch->entry);
            ir.body<<"\nmesh_else"<<branch->start<<":\n";
            if (branch->lane_else) {
                if (branch->masks) apply_exec(branch->masks->alternate);
                pc=branch->lane_else;
                continue;
            }
        }
        const bool diamond_exec_restore=branch && pc==branch->join && branch->restores_exec;
        if (branch && pc==branch->join) {
            const auto &first=branch->first;
            terminate_arm(branch->start,false);
            ir.body<<"mesh_join"<<branch->start<<":\n";
            if (branch->masks) apply_exec(branch->masks->parent);
            if (branch->lane_else) {
                // A scalar literal in a nonempty wave may be written even
                // for its inactive lanes. Refuse later numeric use unless a
                // subsequent definition overwrites it. VCC is wave-wide too.
                if (vcc_changed(branch->entry,first.regs) || vcc_changed(branch->entry,alu.graphics_registers)) {
                    alu.write(106,{}); alu.write(107,{});
                    state[106]={}; state[107]={};
                }
                for (unsigned r=0;r<=128;++r) {
                    const auto old=branch->entry.regs.find(r);
                    const auto differs=[&](const auto &regs) {
                        auto v=regs.find(r);
                        return v!=regs.end() && (old==branch->entry.regs.end() || v->second!=old->second);
                    };
                    if (differs(first.regs) || differs(alu.graphics_registers)) {
                        alu.graphics_registers[r].clear();
                        if (r==106 || r==107) alu.after_graphics_write(r);
                        if (r<106) state[r].type=Symbol::Type::unbound;
                    }
                }
                branch->lane_else=0;
            }
            merge_edges(first,"mesh_then_end"+to_string(branch->start),"mesh_else_end"+to_string(branch->start));
            if (branch->masks && full_exec) partial_writes=branch->entry.partial;
            for (auto r:branch->scalar_clobbers) {
                alu.write(r,{});
                if (r<state.size()) state[r].type=Symbol::Type::unbound;
            }
            const auto closed=saveexec_shapes.find(branch->start);
            if (closed!=saveexec_shapes.end() && closed->second.reset)
                pending_saveexec_restore=branch->start;
            // A nested SAVEEXEC or CMPX region that runs to the end of its enclosing arm
            // joins where that arm ends, without a local restore of its own.
            const bool shared_exit=closed!=saveexec_shapes.end() && !closed->second.reset && !closed->second.else_begin;
            const bool chain_cmpx=shared_exit && closed->second.cmpx;
            branch.reset();
            if (!branch_parents.empty()) {
                branch=std::move(branch_parents.back());
                branch_parents.pop_back();
            }
            // A join at the skip end is followed by the skip close, not by a saved-mask restore.
            diamond_joined=!join_at_skip_end && !shared_exit;
            // The enclosing arm ends here too: visit this address again to close it.
            if (shared_exit) {
                if (!branch || (pc!=branch->alternate && pc!=branch->join))
                    refuse(pc,chain_cmpx ? "mesh CMPX region outlives its enclosing arm" :
                                           "nested mesh SAVEEXEC outlives its enclosing arm");
                continue;
            }
        }
        if (join_at_skip_end && close_skip()) continue;
        if (pending_saveexec_restore) {
            const auto start=*pending_saveexec_restore;
            const auto &shape=saveexec_shapes.at(start);
            if (pc==shape.reset) {
                const auto mask=saved_mask(shape.saved);
                if (mask!=&saved_exec.at(start) || mask->full!=full_exec || mask->lane!=lane_active || mask->wave!=wave_active)
                    refuse(pc,"mesh SAVEEXEC restore lacks its reaching parent EXEC");
                if (decode(code,pc,true,true).name=="s_or_b64")
                    alu.write(128,full_exec ? "1" : wave_active.empty() ? string{} : ir.value("zext i1 "+wave_active+" to i32"));
                pending_saveexec_restore.reset();
                diamond_joined=false;
                pc=shape.end;
                continue;
            }
        }
        // A scheduler may place scalar work between a diamond's join and the restore of the EXEC it saved:
        // scalar loads, scalar ALU and their waits run once per wave whatever EXEC holds, so the restore still
        // follows the join. Each must leave EXEC, VCC and control flow alone; the restore must still name the
        // open skip's guard, and an instruction that overwrites the saved mask leaves it without a valid
        // reaching mask. This also covers a restore at the join itself of a diamond whose own restore names
        // another mask (restores_exec false): it is accepted only when that mask is the open skip's guard.
        const bool after_diamond_join=diamond_joined;
        if (diamond_joined && !saveexec_scalar_tail(decode(code,pc,true,true))) diamond_joined=false;
        if (const auto edges=back_edges.find(pc); edges!=back_edges.end() && !loop) open_loop(edges->second);
        program.at[pc]=0;
        alu.graphics_pc = pc;
        const auto raw = word(code,pc);
        // All paths through this diamond rendezvous exactly once. Wave zero
        // writes its first lane's mesh-group identifier before the rendezvous,
        // the other waves read the same LDS word after it. Only v_readfirstlane
        // may use the result; v0 and the inactive lanes of v5 are not uniform.
        if (raw == 0xbefe0481 && code.size()-pc >= 60) {
            const Word save = word(code,pc+4);
            const bool has_save = (save & 0xff80ffff) == 0xbe80047e;
            const unsigned mask_offset = has_save ? 8 : 4;
            // The zero address is not fixed to v0: the fixture and the title use
            // any free VGPR. Read it from the first v_mov_b32_e32 and rebuild
            // every word that names it (the second v_mov, both DS address
            // fields and the DS read destination remains v5).
            const Word zero_mov = word(code,pc+mask_offset+4+4*3);
            const unsigned zero_vgpr = (zero_mov>>17)&127;
            const Word tail[]{0x0f000000,0xbf850007,0x2c0a0a87,
                              0x7e000280u|(zero_vgpr<<17),0xd8340008,0x500u|zero_vgpr,
                              0xbfa3ffe3,0xbf8a0000,0xbf820004,0xbf8a0000,
                              0x7e000280u|(zero_vgpr<<17),0xd8d80008,0x05000000u|zero_vgpr};
            const unsigned exchange_size = mask_offset + 4 + 4*std::size(tail);
            const Word mask = word(code,pc+mask_offset);
            bool exchange = code.size()-pc >= exchange_size && (mask & 0xff80ffff) == 0x8700ff03;
            for (unsigned k=0;exchange && k<std::size(tail);++k)
                exchange = word(code,pc+mask_offset+4+4*k)==tail[k];
            const unsigned saved = (save>>16)&127, temp = (mask>>16)&127;
            if (exchange && zero_vgpr<106 && zero_vgpr!=5 && !branch && !exec_skip && full_exec && !layout.wave32 && layout.group_stride && !alu.graphics_registers.count(3) &&
                !alu.graphics_registers.count(261) && temp<106 &&
                (!has_save || (saved<=104 && !(saved&1) && temp!=saved && temp!=saved+1))) {
                if (has_save) {
                    alu.write(saved,"1");
                    alu.write(saved+1,"0");
                } else {
                    // The scalar AND overwrites any reaching mask word in temp.
                    state[temp]={};
                }
                const auto merged = ir.binary("shl",wave_number,"24");
                alu.write(temp,merged);
                alu.write(128,ir.value("zext i1 "+alu.cmp("ne",merged,"0")+" to i32"));
                if (exchanged_group.empty()) refuse(pc,"mesh exchange lost the entry group VGPR");
                exchanged_group = ir.binary("lshr",exchanged_group,"7");
                group_uniform.insert(exchanged_group);
                alu.write(256+zero_vgpr,{});
                alu.write(261,{});
                full_exec=false;
                pc+=exchange_size;
                continue;
            }
        }
        // A wave-zero producer sends GS_ALLOC_REQ and shares its two count
        // SGPRs with the other waves through LDS. Verify the complete
        // sequence, including both rendezvous, every LDS offset and every
        // def-use edge before replacing it with group-shared DXIL.
        if (raw==0xbf8a0000 && pc+128<=code.size() && !allocated && !branch && !exec_skip && forward.empty()) {
            auto w=[&](unsigned n) { return word(code,pc+4*n); };
            const unsigned wave=w(1)&127, mask=w(3)&127, p=w(5)&255, v=w(7)&255;
            const unsigned data=(w(5)>>17)&255, addr=(w(6)>>17)&255, vdata=(w(7)>>17)&255;
            const unsigned temp=(w(15)>>16)&127, rp=(w(24)>>24)&255, rv=(w(26)>>24)&255;
            const unsigned raddr=(w(22)>>17)&255;
            const auto vector_mov=[](unsigned dst,unsigned src) { return 0x7e000200u|(dst<<17)|src; };
            bool match=w(1)==(0xbf008000u|wave) && w(2)==0xbf840010 && w(3)==(0xbefe0400u|mask) &&
                w(4)==0xbf880007 && w(5)==vector_mov(data,p) && w(6)==vector_mov(addr,128) &&
                w(7)==vector_mov(vdata,v) && data!=addr && addr!=vdata && vdata!=data &&
                w(8)==0xd8340000 && w(9)==((data<<8)|addr) && w(10)==0xd8340004 && w(11)==((vdata<<8)|addr) &&
                w(12)==0xbefe04c1 && w(13)==0xbfa3ffe3 && w(14)==0xbf8a0000 &&
                w(15)==(0x8f008c00u|(temp<<16)|p) && w(16)==(0x887c0000u|(v<<8)|temp) &&
                w(17)==0xbf900009 && w(18)==0xbf82000d && w(19)==0xbf8a0000 && w(20)==w(3) && w(21)==0xbf880009 &&
                w(22)==vector_mov(raddr,128) && w(23)==0xd8d80000 && w(24)==((rp<<24)|raddr) &&
                w(25)==0xd8d80004 && w(26)==((rv<<24)|raddr) && rp!=rv && rp!=raddr &&
                w(27)==0xbf8cc17f && w(28)==(0x7e000500u|(p<<17)|rp) && w(29)==0xbf8cc07f &&
                w(30)==(0x7e000500u|(v<<17)|rv) && w(31)==0xbefe04c1;
            if (match) {
                if (mask>104 || (mask&1) || p>=106 || v>=106 || p==v || temp>=106 || temp==v ||
                    alu.read(wave)!=wave_number || alu.read(mask)!="1" || alu.read(mask+1)!="0")
                    refuse(pc,"unproven mesh count exchange wave or lane-zero mask");
                auto input_v=alu.read(v), input_p=alu.read(p);
                const unsigned max_vertices=(std::min)(layout.max_vertices,layout.threads);
                const unsigned max_primitives=(std::min)(layout.max_primitives,layout.threads);
                const auto clamp=[&](const string& value,unsigned limit) {
                    return alu.select(alu.cmp("ugt",value,to_string(limit)),to_string(limit),value);
                };
                declare_shared(pc,"meshCounts",2);
                auto ptr0=alu.shared_address("meshCounts",2,"0"),ptr1=alu.shared_address("meshCounts",2,"1");
                alu.barrier();
                guarded("1",[&] {
                    ir.body<<"  store i32 "<<input_v<<", i32 addrspace(3)* "<<ptr0<<", align 4\n"
                           <<"  store i32 "<<input_p<<", i32 addrspace(3)* "<<ptr1<<", align 4\n";
                });
                alu.barrier();
                vertex_count=clamp(ir.value("load i32, i32 addrspace(3)* "+ptr0+", align 4"),max_vertices);
                primitive_count=clamp(ir.value("load i32, i32 addrspace(3)* "+ptr1+", align 4"),max_primitives);
                ir.invoke("void","setMeshOutputCounts",168,{{"i32",vertex_count},{"i32",primitive_count}},"nounwind");
                alu.write(v,vertex_count); alu.write(p,primitive_count);
                for (auto r:{data,addr,vdata,rp,rv,raddr}) alu.write(256+r,{});
                alu.write(temp,{}); alu.write(128,{});
                full_exec=true; lane_active.clear(); wave_active.clear(); exec_value[0].clear(); exec_value[1].clear();
                remember_partial();
                keep_bounded_partials();
                // Wave zero stored input_v; a group-uniform input_v is this thread's value too.
                if (group_uniform_value(input_v)) at_most[vertex_count].insert(input_v);
                if (group_uniform_value(input_p)) at_most[primitive_count].insert(input_p);
                allocated=true; pc+=128; continue;
            }
        }
        const auto op = gfx1013::instruction(code,pc);
        if (op.name=="v_cmpx_eq_u32" && !branch && !exec_skip && forward.empty()) {
            if (const auto next=guarded_allocation(pc)) {
                pc=next;
                continue;
            }
        }
        const bool masked_export=op.form==gfx1013::Form::exp && !export_scratch.indices.empty() &&
            forward.empty() && staged_export_guard();
        const unsigned export_target=(raw>>4)&63;
        const ShaderAttribute *packed=nullptr;
        if (op.form==gfx1013::Form::exp && export_target>=32 && reflected) {
            const auto &outputs=reflected->outputs;
            const auto found=std::find_if(outputs.begin(),outputs.end(),[&](const auto &a) {
                return a.location==export_target-32 && a.usage==6 && a.flags==3;
            });
            if (found!=outputs.end()) packed=&*found;
        }
        const auto export_count=export_count_masks.find(lane_active);
        const bool legacy_count_skip=packed && export_scratch.indices.empty() &&
            !branch && forward.empty() && exec_skip && skip_parents.empty() &&
            exec_skip->guard==lane_active && exec_skip->wave_guard==wave_active &&
            export_count!=export_count_masks.end() && export_count->second.wave==wave_active &&
            export_count->second.limit==vertex_count;
        const bool legacy_export_guard=export_scratch.indices.empty() && !export_limit.empty();
        if ((branch || exec_skip || !forward.empty()) && ((op.form==gfx1013::Form::exp && !masked_export && !legacy_export_guard && !legacy_count_skip) || op.name=="s_endpgm" || raw==0xbf900009 ||
                       raw==0xbefe0481 || raw==0xbefe04c1 || (op.name=="s_mov_b32" && ((raw>>16)&127)==124)))
            refuse(pc,"mesh scalar branch crosses allocation, EXEC or export");
        if (op.name=="s_endpgm") {
            if (!allocated || !position || !indices) refuse(pc,"mesh ended without complete position and triangle exports");
            if (!export_scratch.indices.empty()) {
                // A staged triangle may reference any lane that wrote POS0.
                // Each declared attribute must cover those lanes, in either export order.
                for (const auto &[at,mask] : attribute_scopes)
                    if (!covers_position(mask)) refuse(at,"mesh vertex outputs do not share the position mask");
                guarded("1",[&] {
                    const auto present=ir.value("load i32, i32 addrspace(3)* "+export_scratch.position_written+", align 4");
                    const auto needs_dummy=ir.value("and i1 "+alu.cmp("ne",vertex_count,"0")+", "+alu.cmp("eq",present,"0"));
                    ir.body<<"  br i1 "<<needs_dummy<<", label %mesh_dummy, label %mesh_dummy_done\nmesh_dummy:\n";
                    for (unsigned id=0; id<ir.outputs.size(); ++id) {
                        const auto &sig=ir.outputs[id];
                        const bool fp=sig.component==9;
                        for (unsigned c=0;c<sig.width;++c) {
                            if (!(sig.used & (1u<<c))) continue;
                            const bool w=sig.name=="SV_Position" && sig.first+c==3;
                            ir.invoke("void",fp ? "storeVertexOutput.f32" : "storeVertexOutput.i32",171,
                                {{"i32",to_string(id)},{"i32","0"},{"i8",to_string(c)},
                                 {fp ? "float" : "i32",fp ? (w ? "1.000000e+00" : "0.000000e+00") : "0"},
                                 {"i32","0"}},"nounwind");
                        }
                    }
                    ir.body<<"  br label %mesh_dummy_done\nmesh_dummy_done:\n";
                });
                alu.barrier();
                guarded(primitive_count,[&] {
                    emit_triangle(ir.value("load i32, i32 addrspace(3)* "+export_scratch.indices+", align 4"));
                });
            }
            ir.body << "  ret void\n";
            emitter.result.dxil_ir=ir.finish_compute(layout.threads,1,1,"ms");
            emitter.result.group={layout.threads,1,1};
            for (const auto &sig : ir.outputs)
                emitter.result.outputs.push_back({sig.name,sig.semantic_index,sig.row,sig.first,sig.width,
                                                  sig.component,sig.used,sig.kind,sig.interpolation});
            return std::move(emitter.result);
        }
        if (op.name=="s_nop" || op.name=="v_nop" || op.name=="s_clause" || op.name=="s_inst_prefetch" ||
            op.name=="s_waitcnt" || op.name=="s_waitcnt_depctr" || op.name=="s_setprio") {
            pc+=op.size;
            continue;
        }
        // HW_REG_FLAT_SCR_LO / HI are not numeric SGPRs. Scratch accesses
        // and hardware-register reads are still rejected at their own PCs.
        if (raw == 0xba80f814 || raw == 0xba80f815) {
            pc += op.size;
            continue;
        }
        if (raw==0xbf900009) {
            if (allocated || !allocation_word) refuse(pc,"mesh allocation requires one uniform, bounded m0 count word");
            vertices=*allocation_word & 4095; primitives=(*allocation_word>>12)&4095;
            if ((*allocation_word>>24) || vertices>layout.max_vertices || primitives>layout.max_primitives ||
                vertices>layout.threads || primitives>layout.threads || (!vertices && primitives))
                refuse(pc,"mesh allocation exceeds declared lane-indexed output range");
            ir.invoke("void","setMeshOutputCounts",168,{{"i32",to_string(vertices)},{"i32",to_string(primitives)}},"nounwind");
            vertex_count=to_string(vertices); primitive_count=to_string(primitives);
            allocated=true; pc+=4; continue;
        }
        if (op.form==gfx1013::Form::exp) {
            const unsigned target=export_target, channels=raw&15;
            if ((!full_exec && !masked_export && !legacy_count_skip && (!legacy_export_guard || !exec_skip || exec_skip->guard!=lane_active ||
                 export_limit!=(target==20 ? primitive_count : vertex_count))) || !allocated || (raw&0x400))
                refuse(pc,"unsupported mesh export mask or allocation");
            // EXECZ branches on wave nonemptiness for a lane-linear count.
            // The store must still honor the individual lane's EXEC bit.
            const string export_lane=masked_export && !exec_skip->per_lane ? lane_active : string{};
            const auto sources=word(code,pc+4);
            const bool pos0=target==12 && channels==15 && !position;
            const bool distance=target==13;
            const auto distances=distance ? pos1_channels(pc,channels) : std::array<DistanceChannel,4>{};
            if (target>=32 && clip_export && clip_export->next==pc && clip_export->scope==lane_active) {
                // A contiguous PARAM export cannot write the source registers.
                // Keep the proof through unrelated exports in the same scope.
                clip_export->next=pc+static_cast<unsigned>(op.size);
                if (channels==clip_export->channels) {
                    bool same_sources=true;
                    for (unsigned c=0;c<4;++c)
                        if ((channels&(1u<<c)) && ((sources^clip_export->sources)&(255u<<(8*c))))
                            same_sources=false;
                    const auto &outputs=reflected->outputs;
                    const auto at_target=[&](const ShaderAttribute &a) { return a.location==target-32; };
                    const auto alias=std::find_if(outputs.begin(),outputs.end(),at_target);
                    if (same_sources && alias!=outputs.end() && alias->usage==7 && !alias->flags &&
                        alias->row==clip_export->row &&
                        std::count_if(alias,outputs.end(),at_target)==1 && parameter_exports.insert(target).second) {
                        clip_export.reset();
                        pc+=op.size;
                        continue;
                    }
                }
            }
            if (packed) {
                const auto &attributes=reflected->outputs;
                constexpr auto unproven="unproven packed mesh signature rows";
                if (std::any_of(attributes.begin(),attributes.end(),[&](const auto &a) {
                        return &a!=packed && (a.location==packed->location || a.row==packed->row);
                    }))
                    refuse(pc,unproven);
                const auto &signature=reflected->output_signature;
                std::vector<const ShaderSemantic *> rows;
                // An unclaimed row can belong only to a packed output
                // whose recorded first row precedes it. Reject competing
                // owners even when the PARAM instructions are out of order.
                for (const auto &s:signature) {
                    const bool tail=!s.system && s.row>packed->row &&
                        std::none_of(attributes.begin(),attributes.end(),[&](const auto &a) { return a.row==s.row; });
                    if (s.row!=packed->row && !tail) continue;
                    if (s.system || s.component!=6 || (tail &&
                        std::count_if(attributes.begin(),attributes.end(),[&](const auto &a) {
                            return (a.flags&3) && a.row<s.row;
                        })!=1) ||
                        std::count_if(signature.begin(),signature.end(),[&](const auto &r) { return r.row==s.row; })!=1)
                        refuse(pc,unproven);
                    rows.push_back(&s);
                }
                std::sort(rows.begin(),rows.end(),[](const auto *a,const auto *b) { return a->row<b->row; });
                // On the direct allocation path the outer export check
                // proves full EXEC or exactly the allocated vertex lanes.
                if (branch || !forward.empty() || rows.empty() || rows.front()->row!=packed->row ||
                    !parameter_exports.insert(target).second)
                    refuse(pc,unproven);
                if (!export_scratch.indices.empty()) attribute_scopes.emplace(pc,lane_active);
                graphics.pc=pc;
                unsigned dword=0;
                guarded(vertex_count,[&] {
                    for (const auto *s:rows) {
                        // DXIL columns are relative to the signature element's
                        // first component. Guest rows begin at a fresh DWORD.
                        const auto id=graphics.row(false,s->name,s->index,0,9,s->row,s->mask,2);
                        const auto width=ir.outputs[id].width;
                        if (dword+(width+1)/2>4)
                            refuse(pc,"unsupported packed mesh signature channels");
                        for (unsigned c=0;c<width;++c) {
                            const unsigned at=dword+c/2;
                            if (!(channels & (1u<<at))) refuse(pc,"packed mesh export omits a signature channel");
                            const bool upper=c&1;
                            const auto word=alu.read_storage(256+((sources>>(8*at))&255),upper ? 0xffff0000u : 0xffffu);
                            const auto bits=upper ? ir.binary("lshr",word,"16") : ir.binary("and",word,"65535");
                            const auto value=ir.invoke("float","legacyF16ToF32",131,{{"i32",bits}},"nounwind readnone");
                            ir.invoke("void","storeVertexOutput.f32",171,{{"i32",to_string(id)},{"i32","0"},
                                {"i8",to_string(c)},{"float",value},{"i32",thread}},"nounwind");
                            ir.outputs[id].used|=1u<<c;
                        }
                        dword+=(width+1)/2;
                    }
                },export_lane);
                pc+=op.size;
                continue;
            }
            if (pos0 || ((target>=32 || distance) && channels && parameter_exports.insert(target).second)) {
                if (pos0) { position=true; position_scope=lane_active; }
                else if (!export_scratch.indices.empty()) attribute_scopes.emplace(pc,lane_active);
                graphics.pc=pc;
                guarded(vertex_count,[&] {
                    for (unsigned c=0;c<4;++c) {
                        if (!(channels & (1u<<c))) continue;
                        if (!reflected && target>=32) {
                            // Identical fixed-pipeline convention to the raw PS
                            // interpolator: semantic index = 4 * PARAM + channel.
                            const unsigned id=4*(target-32)+c;
                            const unsigned reg=1+(layout.packed_parameters ? target-32 : id);
                            if (reg>=32) refuse(pc,"raw mesh PARAM exceeds signature registers");
                            const auto row=static_cast<uint8_t>(reg), bit=static_cast<uint8_t>(1u<<c);
                            fixed_outputs.outputs.push_back({6,row,bit,static_cast<uint8_t>(target-32),0,0});
                            fixed_outputs.output_signature.push_back({"TEXCOORD",id,0,3,row,bit,bit});
                        }
                        unsigned channel=c, id;
                        if (distance) {
                            const auto &[s,col]=distances[c];
                            channel=col;
                            id=graphics.row(false,s->name,s->index,s->system==D3D_NAME_CLIP_DISTANCE ? 6 : 7,
                                            9,s->row,s->mask,2);
                        } else id=graphics.output(target,channel);
                        auto &sig=ir.outputs.at(id);
                        const unsigned col=channel-sig.first;
                        auto bits=alu.read_export(256+((sources>>(8*c))&255));
                        const bool fp=sig.component==9;
                        ir.invoke("void",fp ? "storeVertexOutput.f32" : "storeVertexOutput.i32",171,
                                  {{"i32",to_string(id)},{"i32","0"},{"i8",to_string(col)},
                                   {fp ? "float" : "i32",fp ? ir.value("bitcast i32 "+bits+" to float") : bits},
                                   {"i32",thread}},"nounwind");
                        sig.used|=1u<<col;
                    }
                    if (pos0 && !export_scratch.position_written.empty())
                        ir.body<<"  store i32 1, i32 addrspace(3)* "<<export_scratch.position_written<<", align 4\n";
                },export_lane);
                if (distance) {
                    // Only one clip semantic, with matching hardware and
                    // signature columns, can serve as the reflected alias.
                    const ShaderSemantic *clip=nullptr;
                    for (unsigned c=0;c<4;++c)
                        if (channels&(1u<<c)) { clip=distances[c].semantic; break; }
                    bool exact=clip && clip->system==D3D_NAME_CLIP_DISTANCE && clip->mask==channels;
                    for (unsigned c=0;c<4;++c)
                        if ((channels&(1u<<c)) && (distances[c].semantic!=clip || distances[c].column!=c))
                            exact=false;
                    if (exact) clip_export=ClipExport{pc+static_cast<unsigned>(op.size),channels,clip->row,sources,lane_active};
                }
            } else if (target==20 && channels==1 && !indices) {
                indices=true;
                guarded(primitive_count,[&] {
                    const auto packed=alu.read_export(256+(sources&255));
                    if (export_scratch.indices.empty()) emit_triangle(packed);
                    else ir.body<<"  store i32 "<<packed<<", i32 addrspace(3)* "<<export_scratch.indices<<", align 4\n";
                },export_lane);
            } else refuse(pc,"unmapped mesh export target "+to_string(target));
            pc+=op.size; continue;
        }
        const auto i=decode(code,pc,true,op.form!=gfx1013::Form::mtbuf);
        if (i.name=="s_and_saveexec_b64" && full_exec && !branch && !exec_skip) {
            auto shape=match_saveexec(i,static_cast<unsigned>(code.size()),false,false,false,true);
            if (shape.alternate) {
                // A first-active-lane broadcast needs a group barrier, which
                // a per-lane DXIL diamond cannot contain. A straight if-only
                // arm then narrows EXEC in place under uniform control flow.
                // Both lowerings require an arm the SAVEEXEC rules accept.
                bool broadcast=false;
                for (unsigned at=shape.then_begin;!shape.else_begin && at<shape.alternate;) {
                    const auto arm_op=decode(code,at,true,true);
                    broadcast|=arm_op.name=="v_readfirstlane_b32" && arm_op.src[0]>=256 && arm_op.src[0]<512;
                    at=arm_op.next;
                }
                validate_saveexec(i,std::move(shape),false);
                // An EXEC-dependent mask operation needs the validated exact
                // region. Keep it and let the broadcast check refuse a barrier
                // if the source still needs a cross-lane read.
                if (broadcast && !saveexec_shapes.at(pc).needs_exact_exec) saveexec_shapes.erase(pc);
            }
        }
        const bool vector_exec=full_exec || exec_skip || (branch && branch->masks);
        // AMD RDNA 2 ISA, MUBUF instructions: opcodes 0..3 write one through four VGPRs.
        // decode() admits only zero byte offsets, optional IDXEN and no cache/status modifiers.
        const unsigned format_width=i.name=="buffer_load_format" && i.op<=3 ? i.op+1 : 0;
        const unsigned format_base=((i.b>>16)&31)*4;
        const bool table_format_load=format_width && state[format_base].type==Symbol::Type::descriptor;
        std::optional<unsigned> result_bound;
        if (i.name=="s_and_b32") result_bound=(std::min)(bound(i,i.src[0]),bound(i,i.src[1]));
        if (i.name=="s_bfe_u32") {
            if (auto field=constant32(i,i.src[1]); field && ((*field>>16)&127)<32)
                result_bound=(1u<<((*field>>16)&127))-1;
        }
        if (i.name=="s_add_u32") {
            uint64_t sum=uint64_t(bound(i,i.src[0]))+bound(i,i.src[1]);
            if (sum<=UINT32_MAX) result_bound=static_cast<unsigned>(sum);
        }
        if (i.name=="s_cselect_b32") result_bound=(std::max)(bound(i,i.src[0]),bound(i,i.src[1]));
        // Group uniformity of this scalar instruction's inputs, read before it writes.
        const string iname(i.name);
        auto uniform_source=[&](unsigned r) {
            if (constant32(i,r) || r==125) return true;
            if (r==253) {
                const auto scc=alu.graphics_registers.find(128);
                return scc!=alu.graphics_registers.end() && group_uniform_value(scc->second);
            }
            if (r>=106 && (r<256 || r>=512)) return false;
            const auto it=alu.graphics_registers.find(r);
            return it!=alu.graphics_registers.end() && group_uniform_value(it->second);
        };
        auto uniform_descriptor=[&](unsigned r) {
            const auto &sym=state[r];
            return uniform_source(r) || sym.type==Symbol::Type::table || sym.type==Symbol::Type::descriptor ||
                sym.type==Symbol::Type::root_address || sym.type==Symbol::Type::constant ||
                (sym.type==Symbol::Type::indexed_descriptor && uniform_descriptor_defs.count(sym.definition));
        };
        const bool wide_scalar=iname.size()>4 && iname.substr(iname.size()-4)=="_b64";
        bool uniform_inputs=false;
        if ((i.enc==Encoding::Sop1 || i.enc==Encoding::Sop2 || i.enc==Encoding::Sopk || i.enc==Encoding::Sopc) &&
            (i.enc==Encoding::Sopc || i.dst<106) && iname.find("exec")==string::npos &&
            iname.find("getreg")==string::npos && iname.find("setreg")==string::npos &&
            iname.find("pc_")==string::npos && iname.find("movrel")==string::npos) {
            const unsigned sources=i.enc==Encoding::Sop1 ? 1 : i.enc==Encoding::Sopk ? 0 : 2;
            uniform_inputs=true;
            for (unsigned j=0;j<sources;++j)
                uniform_inputs=uniform_inputs && uniform_source(i.src[j]) &&
                    (!wide_scalar || i.src[j]>=106 || uniform_source(i.src[j]+1));
            if ((i.enc==Encoding::Sopk && iname!="s_movk_i32") || iname=="s_bitset0_b32" || iname=="s_bitset1_b32")
                uniform_inputs=uniform_inputs && uniform_source(i.dst);
            if (iname.rfind("s_cselect",0)==0 || iname.rfind("s_cmov",0)==0 || iname.rfind("s_addc",0)==0 ||
                iname.rfind("s_subb",0)==0)
                uniform_inputs=uniform_inputs && uniform_source(253);
        } else if (i.enc==Encoding::Smem && (i.op<=4 || (i.op>=8 && i.op<=12)) && !memory_stored && i.src[0]<105) {
            const unsigned offset_reg=i.b>>25;
            uniform_inputs=offset_reg==125 || uniform_source(offset_reg);
            for (unsigned j=0;j<(i.op<8 ? 2u : 4u) && uniform_inputs;++j)
                uniform_inputs=uniform_descriptor(i.src[0]+j);
        } else if ((iname=="v_mov_b32" || iname=="v_readfirstlane_b32") && full_exec && !i.dpp_control && !i.subword) {
            // A full-EXEC copy of a group-uniform value; a masked VGPR write may keep different values.
            uniform_inputs=uniform_source(i.src[0]);
        } else if (format_width && full_exec && !memory_stored) {
            // A typed load at a group-uniform index from a group-uniform descriptor.
            uniform_inputs=(!(i.a&0x2000) || uniform_source(256+(i.b&255))) && uniform_source(i.b>>24);
            for (unsigned j=0;j<4 && uniform_inputs;++j) uniform_inputs=uniform_descriptor(format_base+j);
        }
        const unsigned scalar_count=i.enc==Encoding::Smem ? memory_count(i) :
            i.enc==Encoding::Sopc ? 0 : i.enc==Encoding::Mubuf ? format_width : (wide_scalar ? 2 : 1);
        const unsigned uniform_dst=i.enc==Encoding::Mubuf ? 256+i.dst : i.dst;
        std::array<string,17> before_scalar;
        for (unsigned j=0;uniform_inputs && j<scalar_count && j<16;++j)
            if (auto it=alu.graphics_registers.find(uniform_dst+j); it!=alu.graphics_registers.end()) before_scalar[j]=it->second;
        if (uniform_inputs)
            if (auto it=alu.graphics_registers.find(128); it!=alu.graphics_registers.end()) before_scalar[16]=it->second;
        std::array<string,2> bound_operands;
        if (iname=="s_cselect_b32" || iname=="s_min_u32")
            for (unsigned j=0;j<2;++j)
                if (auto it=alu.graphics_registers.find(i.src[j]); i.src[j]<106 && it!=alu.graphics_registers.end())
                    bound_operands[j]=it->second;
        const bool image_load=i.enc==Encoding::Image && i.op<=1;
        const unsigned image_mask=image_load ? (i.a>>8)&15 : 0;
        const unsigned vec_count=image_load ? image_result_registers(i) : 4;
        const unsigned vec_dst=i.enc==Encoding::Mubuf || image_load ? 256+i.dst : i.dst;
        std::array<string,4> before_vec;
        std::array<bool,4> before_partial{};
        if (!full_exec && !lane_active.empty() && vec_dst>=256 && vec_dst<512) {
            for (unsigned j=0;j<vec_count;++j) {
                const auto old=alu.graphics_registers.find(vec_dst+j);
                if (old!=alu.graphics_registers.end()) before_vec[j]=old->second;
                before_partial[j]=partial_writes.count(vec_dst+j)!=0;
            }
        }
        const string lane_at_start=lane_active;
        // A contiguous then/else inside an already open lane skip. The inverse
        // reaches exactly the parent lanes excluded by the first narrowing.
        const bool paired_cmpx=(i.name=="v_cmpx_eq_u32" || i.name=="v_cmpx_ne_u32" || i.name=="v_cmpx_lt_u32" ||
            i.name=="v_cmpx_gt_u32" || float_cmpx(iname)) && i.enc==Encoding::Vopc && !i.wide &&
            !i.subword && !i.dpp_control && !i.abs && !i.neg && !i.scale && !i.clamp;
        const auto paired_mask=i.src[0]==126 ? i.src[1] : i.src[0];
        const bool paired_and=i.name=="s_and_b64" && i.dst==126 && (i.src[0]==126 || i.src[1]==126) &&
            paired_mask<=106 && !(paired_mask&1);
        if ((paired_cmpx || paired_and) && exec_skip && !branch && forward.empty() && !full_exec &&
            exec_skip->guard==lane_active && exec_skip->wave_guard==wave_active && [&] {
                const auto end=exec_skip->end;
                if (i.next>=end) return false;
                const auto then_skip=decode(code,i.next,true,true);
                if (then_skip.name!="s_cbranch_execz" || then_skip.target()<=then_skip.next || then_skip.target()>=end)
                    return false;
                const auto inverse=decode(code,then_skip.target(),true,true);
                if (inverse.name!="s_andn2_b64" || inverse.dst!=126 || inverse.src[1]!=126 || inverse.next>=end)
                    return false;
                const auto parent=saved_mask(inverse.src[0]);
                if (!parent || parent->full || parent->lane!=lane_active || parent->wave!=wave_active) return false;
                const auto else_skip=decode(code,inverse.next,true,true);
                if (else_skip.name!="s_cbranch_execz" || else_skip.target()<=else_skip.next || else_skip.target()>=end)
                    return false;
                const auto reset=decode(code,else_skip.target(),true,true);
                if (reset.name!="s_mov_b64" || reset.dst!=126 || reset.src[0]!=inverse.src[0] || reset.next>end ||
                    !inverse_lane_arm(then_skip.next,inverse.pc) || !inverse_lane_arm(else_skip.next,reset.pc)) return false;
                const auto take=paired_cmpx ? alu.comparison(i) :
                    alu.cmp("ne",alu.graphics_lane_mask(i,state,paired_mask,"unproven mesh paired EXEC mask"),"0");
                branch=Diamond{pc,inverse.pc,reset.pc,save_edge(),{},true};
                branch->lane_else=else_skip.next;
                branch->scalar_clobbers.insert(128);
                ir.body<<"  br i1 "<<take<<", label %mesh_then"<<pc<<", label %mesh_else"<<pc
                       <<"\nmesh_then"<<pc<<":\n";
                pc=then_skip.next;
                return true;
            }()) continue;
        const bool export_cmp=i.name=="v_cmpx_gt_i32" && allocated && i.src[0]<106 && full_exec &&
            (alu.read(i.src[0])==vertex_count || alu.read(i.src[0])==primitive_count);
        if ((i.name=="v_cmpx_gt_u32" || export_cmp) && full_exec && !branch && !exec_skip && i.enc==Encoding::Vopc && !i.wide && !i.subword && !i.dpp_control &&
            i.src[0]<106 && linear_threads.count(alu.operand32(i,i.src[1]))) {
            // Lane-linear count comparison in a merged workgroup. Construct
            // both halves from the guest wave start, independent of native
            // WaveGetLaneCount. Saturation avoids shifts by 32 or unsigned
            // underflow when the last group wave is empty.
            const auto limit=alu.operand32(i,i.src[0]);
            export_limit=export_cmp ? limit : string{};
            const auto capped=alu.select(alu.cmp("ult",limit,to_string(layout.threads)),limit,to_string(layout.threads));
            const auto base=ir.binary("sub",thread,wave_lane);
            wave_active=alu.cmp("ugt",capped,base);
            lane_active=alu.cmp("ult",thread,capped);
            lane_limits.emplace(lane_active,limit);
            if (!export_scratch.indices.empty()) export_count_masks.emplace(lane_active,ExportCountMask{limit,wave_active});
            for (unsigned j=0;j<2;++j) {
                if (j && layout.wave32) { exec_value[j]="0"; continue; }
                const auto begin=j ? ir.binary("add",base,"32") : base;
                const auto n=alu.select(alu.cmp("ugt",capped,begin),ir.binary("sub",capped,begin),"0");
                const auto bits=ir.binary("sub",ir.binary("shl","1",ir.binary("and",n,"31")),"1");
                exec_value[j]=alu.select(alu.cmp("uge",n,"32"),"4294967295",bits);
            }
            full_exec=false;
        } else if (i.name=="v_cmpx_gt_i32" && !branch && exec_skip && !lane_active.empty() &&
                   i.enc==Encoding::Vopc && !i.wide && !i.subword && !i.dpp_control) {
            const auto a=decode(code,i.next,true,true);
            if (a.name!="s_cbranch_execz" || a.target()<=a.next || a.target()>=code.size())
                refuse(pc,"mesh signed CMPX requires paired EXECZ arms");
            const auto inverse=decode(code,a.target(),true,true);
            const auto b=decode(code,inverse.next,true,true);
            if (inverse.name!="s_andn2_b64" || inverse.dst!=126 || inverse.src[1]!=126 || inverse.src[0]>104 ||
                b.name!="s_cbranch_execz" || b.target()<=b.next || b.target()>=code.size() ||
                !pure_lane_arm(a.next,a.target()) || !pure_lane_arm(b.next,b.target()))
                refuse(pc,"mesh CMPX arms contain an unproven wave effect");
            const auto mask=saved_mask(inverse.src[0]);
            if (!mask || mask->lane!=lane_active || mask->wave!=wave_active || mask->full!=full_exec)
                refuse(pc,"mesh CMPX inverse lacks the saved parent EXEC");
            const auto reset=decode(code,b.target(),true,true);
            const bool restores_exec=reset.name=="s_mov_b64" && reset.dst==126 && reset.src[0]==inverse.src[0];
            branch=Diamond{pc,a.target(),b.target(),save_edge(),{},restores_exec};
            branch->lane_else=b.next;
            auto take=alu.comparison(i);
            ir.body<<"  br i1 "<<take<<", label %mesh_then"<<pc<<", label %mesh_else"<<pc
                   <<"\nmesh_then"<<pc<<":\n";
            pc=a.next; continue;
        } else if (i.name=="v_cmpx_eq_u32" && !branch && !i.dpp_control && !i.subword && !i.abs && !i.neg &&
                   !i.scale && !i.clamp && (full_exec || !lane_active.empty())) {
            const auto before=lane_active;
            auto pred=alu.comparison(i);
            lane_active=full_exec ? pred : ir.value("and i1 "+before+", "+pred);
            mask_parent[lane_active]=before;
            full_exec=false; wave_active.clear(); exec_value[0].clear();exec_value[1].clear();
        } else if (i.name=="v_cmpx_ne_u32" && !branch && !i.dpp_control && !i.subword && !i.abs && !i.neg &&
                   !i.scale && !i.clamp && (full_exec || !lane_active.empty())) {
            // V_CMPX replaces EXEC with the per-lane predicate. On this target the
            // e32 form and the e64 SDST are not a VCC or SGPR write.
            const auto before=lane_active;
            auto pred=alu.comparison(i);
            lane_active=full_exec ? pred : ir.value("and i1 "+before+", "+pred);
            mask_parent[lane_active]=before;
            full_exec=false; wave_active.clear(); exec_value[0].clear();exec_value[1].clear();
        } else if (plain_cmpx_lt(i) && !branch && (full_exec || !lane_active.empty())) {
            // Unsigned less-than. EXEC is replaced with the per-lane predicate;
            // VCC and an e64 SGPR destination stay unused.
            const auto before=lane_active;
            auto pred=alu.comparison(i);
            lane_active=full_exec ? pred : ir.value("and i1 "+before+", "+pred);
            mask_parent[lane_active]=before;
            if (!export_scratch.indices.empty() && full_exec && linear_threads.count(alu.operand32(i,i.src[0])))
                export_count_masks.emplace(lane_active,ExportCountMask{alu.operand32(i,i.src[1]),{}});
            full_exec=false; wave_active.clear(); exec_value[0].clear();exec_value[1].clear();
        } else if ((float_cmpx(iname) || i.name=="v_cmpx_gt_u32") &&
                   !branch && !i.dpp_control && !i.subword && !i.abs && !i.neg &&
                   !i.scale && !i.clamp && (full_exec || !lane_active.empty())) {
            // The same EXEC-only narrowing as v_cmpx_lt_u32. The shared compare maps
            // each f32 predicate to its fcmp: eq, lt, le, gt, ge, lg and o are
            // ordered, so a NaN lane leaves EXEC; neq, nlt, nle, ngt, nge, nlg and u
            // are unordered, so a NaN lane stays. The lane-linear v_cmpx_gt_u32
            // count form above is matched first.
            const auto before=lane_active;
            auto pred=alu.comparison(i);
            lane_active=full_exec ? pred : ir.value("and i1 "+before+", "+pred);
            mask_parent[lane_active]=before;
            if (!export_scratch.indices.empty() && full_exec && i.name=="v_cmpx_gt_u32" &&
                linear_threads.count(alu.operand32(i,i.src[1])))
                export_count_masks.emplace(lane_active,ExportCountMask{alu.operand32(i,i.src[0]),{}});
            full_exec=false; wave_active.clear(); exec_value[0].clear();exec_value[1].clear();
        } else if (i.name=="s_cbranch_execz" && !full_exec && !lane_active.empty() && !branch &&
                   i.target()>i.next && i.target()<code.size()) {
            // A nested per-lane skip that opens straight after a CMPX narrowing the parent's guard: no
            // instruction ran under the narrowed mask outside this skip, so once it closes every
            // register is exact again for each of the parent's lanes.
            string narrowed_from;
            if (exec_skip && wave_active.empty() && last_end==pc && last_name.rfind("v_cmpx",0)==0) {
                const auto parent=mask_parent.find(lane_active);
                if (parent!=mask_parent.end() && parent->second==exec_skip->guard) narrowed_from=parent->second;
            }
            if (exec_skip) {
                if (i.target()>exec_skip->end) refuse(pc,"overlapping mesh EXECZ exits");
                skip_parents.push_back(std::move(*exec_skip));
            }
            exec_skip=Skip{pc,i.target(),save_edge(),wave_active.empty(),lane_active,wave_active,narrowed_from};
            ir.body<<"  br i1 "<<(wave_active.empty() ? lane_active : wave_active)<<", label %mesh_work"<<pc<<", label %mesh_empty"<<pc
                   <<"\nmesh_empty"<<pc<<":\n  br label %mesh_resume"<<pc<<"\nmesh_work"<<pc<<":\n";
        } else if (loop && pc==loop->back) {
            // The back edge: store the carried registers, then repeat or fall through to the exit. An
            // unconditional back edge leaves only through the body's forward exits.
            const bool always=i.name=="s_branch";
            const auto take=always ? string{} : alu.cmp(i.name=="s_cbranch_scc0" ? "eq" : "ne",alu.read(128),"0");
            for (const auto &[r,slot] : loop->slots)
                ir.body<<"  store i32 "<<alu.read(r)<<", i32* "<<slot<<", align 4\n";
            const auto head=to_string(loop->head);
            if (always) {
                ir.body<<"  br label %mesh_loop"<<head<<"\n";
                live=false;
            } else {
                ir.body<<"  br i1 "<<take<<", label %mesh_loop"<<head<<", label %mesh_loop_exit"<<head
                       <<"\nmesh_loop_exit"<<head<<":\n";
            }
            loop.reset();
        } else if (auto arm_compare=saveexec_tests.find(pc); arm_compare!=saveexec_tests.end()) {
            auto &test=arm_compare->second;
            const bool needs_proof=test.mask || allocated || (branch && branch->lane_else);
            if (const auto edge=forward.upper_bound(pc); needs_proof && edge!=forward.end() && edge->first<=test.jump)
                refuse(edge->first,test.mask ? "mesh scalar branch enters a SAVEEXEC VCC test" :
                                               "mesh scalar branch bypasses its SAVEEXEC SCC compare");
            if (test.mask) {
                constexpr auto failure="mesh SAVEEXEC VCC branch requires a wave-uniform mask";
                const auto src=*test.mask;
                const auto bit=alu.graphics_lane_mask(i,state,src,failure);
                if (state[src].type!=Symbol::Type::uniform_mask) {
                    const auto proof=mask_uniform.find(bit);
                    if (proof==mask_uniform.end() || !covered_by(lane_active,proof->second.first)) refuse(pc,failure);
                }
                // In the nonempty then arm the uniform bit determines SCC.
                // Readers of the AND's mask words still require a real mask.
                alu.write(128,bit);
                state.scc={};
                for (auto r : {i.dst,i.dst+1}) {
                    alu.write(r,{});
                    state[r].type=Symbol::Type::unbound;
                }
            } else {
                for (unsigned j=0;needs_proof && j<2;++j) {
                    const auto operand=alu.operand32(i,i.src[j]);
                    if (uniform(operand)!=operand)
                        refuse(pc,"mesh SAVEEXEC SCC branch requires wave-uniform compare inputs");
                }
                scalar_arithmetic(i);
            }
            if (needs_proof) test.value=alu.read(128);
        } else if (i.name=="s_cbranch_scc0" || i.name=="s_cbranch_scc1" ||
                   i.name=="s_cbranch_vccz" || i.name=="s_cbranch_vccnz") {
            const auto &jump=i;
            const auto test_branch=saveexec_test_branches.find(pc);
            const auto *test=test_branch==saveexec_test_branches.end() ? nullptr : &saveexec_tests.at(test_branch->second);
            const bool arm_test=test && (test->mask || allocated || (branch && branch->lane_else));
            string value;
            if (arm_test) {
                value=test->value;
                if (!branch || value.empty())
                    refuse(pc,test->mask ? "mesh scalar branch enters a SAVEEXEC VCC test" :
                                           "mesh scalar branch bypasses its SAVEEXEC SCC compare");
            }
            const auto other=jump.target();
            // A matched test stays within its validated then arm, including
            // after allocation or when that arm is followed by an else arm.
            if ((!arm_test && (allocated || (branch && branch->lane_else))) || (!full_exec && !exec_skip) ||
                other<=jump.next || other>=code.size() || (exec_skip && other>exec_skip->end))
                refuse(jump.pc,"unsupported mesh scalar branch destination");
            for (unsigned at=jump.next;at<other;) {
                const auto next=at+gfx1013::instruction(code,at).size;
                if (next<=at || next>other) refuse(jump.pc,"mesh branch target splits instruction");
                at=next;
            }
            const bool vcc=jump.name=="s_cbranch_vccz" || jump.name=="s_cbranch_vccnz";
            if (!arm_test && !vcc) value=alu.read(128);
            else if (!arm_test) {
                auto nonempty=alu.graphics_registers.find(vcc_nonempty);
                if (nonempty!=alu.graphics_registers.end() && !nonempty->second.empty()) value=nonempty->second;
                else {
                    auto lo=alu.graphics_registers.find(vcc_words), hi=alu.graphics_registers.find(vcc_words+1);
                    if (lo==alu.graphics_registers.end() || lo->second.empty() ||
                        (!layout.wave32 && (hi==alu.graphics_registers.end() || hi->second.empty())))
                        refuse(jump.pc,"VCC branch without a whole-wave mask");
                    value=layout.wave32 ? lo->second : ir.binary("or",lo->second,hi->second);
                }
            }
            if (arm_test || vcc || !group_uniform_value(value)) group_flow=false;
            auto take=alu.cmp(jump.name=="s_cbranch_scc0" || jump.name=="s_cbranch_vccz" ? "eq" : "ne",value,"0");
            const auto edge=arrive(other), fall="mesh_fall"+to_string(jump.pc);
            ir.body<<"  br i1 "<<take<<", label %"<<edge<<", label %"<<fall<<"\n"<<fall<<":\n";
        } else if (i.name=="s_branch" && (!branch || !branch->lane_else) && i.target()>=i.next && i.target()<code.size() &&
                   (!exec_skip || i.target()<=exec_skip->end)) {
            const auto target=i.target();
            for (unsigned at=i.next;at<target;) {
                const auto next=at+gfx1013::instruction(code,at).size;
                if (next<=at || next>target) refuse(pc,"mesh branch target splits instruction");
                at=next;
            }
            ir.body<<"  br label %"<<arrive(target)<<"\n";
            live=false;
        } else if (auto field=byte_descriptor_field(i,state)) {
            alu.write(i.dst,{});
            state[i.dst]=*field;
            if (i.name!="s_mul_i32" && i.name!="s_bitset1_b32")  // s_bitset1 leaves SCC alone
                alu.write(128,field->type==Symbol::Type::byte_oob || field->type==Symbol::Type::root_stride_one_high ?
                              "1" : string{});
        } else if (i.enc==Encoding::Smem) {
            const auto offset_reg=i.b>>25;
            if ((offset_reg!=125 && offset_reg>=106) || i.src[0]>=105 || i.dst+memory_count(i)>106)
                refuse(pc,"unsupported mesh scalar memory address");
            const auto &base=state[i.src[0]];
            const bool root_address=base.type==Symbol::Type::root_address;
            const bool global=base.type==Symbol::Type::table && base.value==compute_resource_heap;
            if (i.op<8 && base.type!=Symbol::Type::table) {
                const Symbol high{Symbol::Type::root_address,base.value,1,base.index_mask};
                const auto mapping="mesh scalar memory needs a verified guest root mapping: "+string(op.name);
                if (!root_address) refuse(pc,mapping);
                if (base.offset || !(state[i.src[0]+1]==high))
                    refuse(pc,mapping+" (mismatched root address high half)");
            }
            auto load=i;
            if (i.op<8 && !global && offset_reg!=125) {
                const auto reg_offset=constant_operand(i,offset_reg);
                if (!reg_offset || (!root_address && i.op!=2))
                    refuse(pc,root_address ? "unbounded root scalar memory offset" :
                                   "indexed mesh descriptor table lacks a binding contract");
                const auto offset=uint64_t{*reg_offset}+(i.b&0xfffff);
                if (offset>0xfffff || (offset&3))
                    refuse(pc,"unsupported mesh scalar memory offset");
                if (!root_address) {
                    // The fixed SGPR offset names a single record in the declared table.
                    if (offset&31 || base.value>=root.NumParameters)
                        refuse(pc,"invalid fixed mesh descriptor table offset");
                    const auto &table=root.pParameters[base.value].DescriptorTable;
                    const auto slot=offset/32;
                    uint64_t end=0;
                    bool covered=false;
                    for (unsigned j=0;j<table.NumDescriptorRanges;++j) {
                        const auto &range=table.pDescriptorRanges[j];
                        const auto start=range.OffsetInDescriptorsFromTableStart==D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND ?
                            end : range.OffsetInDescriptorsFromTableStart;
                        end=start+range.NumDescriptors;
                        covered|=start<=slot && slot<end;
                    }
                    if (!covered) refuse(pc,"fixed mesh descriptor offset outside declared table range");
                }
                load.b=(125u<<25)|static_cast<Word>(offset);
            }
            auto next=transfer(load, state, !layout.wave32, true, false, true);
            std::array<string,3> texture_metadata;
            if (global && layout.texture_heap_slot_map && i.op==3) {
                if (offset_reg>=106 || (i.b&0xfffff) ||
                    !(state[i.src[0]+1]==Symbol{Symbol::Type::constant,0}))
                    refuse(pc,"unsupported mesh texture heap descriptor address");
                const auto bytes=alu.operand32(i,offset_reg);
                if (!heap_entry_offsets.count(bytes))
                    refuse(pc,"mesh texture heap offset lacks 32-byte alignment proof");
                // Each remap record holds the typed heap index and guest
                // descriptor words 1..3 (width, base mip and related bits).
                const auto map=ir.handle({0,0,11,0,0,0,1,false,1});
                const auto size=alu.texture_dimensions(map,"undef");
                const auto length=ir.value("extractvalue %dx.types.Dimensions "+size+", 0");
                const auto slot=ir.binary("lshr",bytes,"5");
                const auto offset=ir.binary("shl",ir.binary("add",slot,"1"),"4");
                const auto address=alu.select(alu.cmp("ult",offset,length),offset,"0");
                const auto record=alu.load_buffer(map,address,true,4);
                const auto word=[&](unsigned i) {
                    return ir.value("extractvalue %dx.types.ResRet.i32 "+record+", "+to_string(i));
                };
                texture_heap_fetches.emplace(pc,word(0));
                for (unsigned j=0;j<texture_metadata.size();++j) {
                    texture_metadata[j]=word(j+1);
                    next[i.dst+j+1].projected_numeric=true;
                }
                ir.features|=16;
                emitter.result.mesh_texture_heap_slot_map=true;
            } else if (global && layout.validate_uint_heap_reads) {
                // Both descriptor widths use the same 32-byte heap slot address.
                const auto immediate=i.b&0xfffff;
                if ((i.op!=2 && i.op!=3) || offset_reg>=106 || (immediate&31) ||
                    !(state[i.src[0]+1]==Symbol{Symbol::Type::constant,0}))
                    refuse(pc,"unsupported mesh heap descriptor address");
                const auto bytes=alu.operand32(i,offset_reg);
                bool heap_descriptor=false;
                const auto bits=root_values.find(bytes);
                if (bits!=root_values.end() && bits->second.scaled) {
                    auto selected=bits->second;
                    if (!add_slot_base(selected,immediate>>5))
                        refuse(pc,"mesh heap descriptor offset exceeds slot range");
                    heap_fetches.emplace(pc,selected);
                    // The selector carries the full byte displacement. The symbolic descriptor
                    // offsets are only the positions of the words within that fetched record.
                    if (immediate)
                        for (unsigned j=0;j<memory_count(i);++j) next[i.dst+j].offset-=immediate;
                    heap_descriptor=true;
                } else if (immediate)
                    refuse(pc,"unsupported mesh heap descriptor address");
                else if (layout.heap_tokens && heap_entry_offsets.count(bytes))
                    token_fetches[pc]=bytes;
                else if (layout.heap_tokens)
                    refuse(pc,"mesh heap token byte offset is not a proven multiple of 32");
                else if (i.op==3 && heap_entry_offsets.count(bytes))
                    // A 32-byte-aligned eight-dword fetch whose slot comes from GPU data
                    // stays opaque. It records only the slot for a consumer that brings its
                    // own descriptor contract; it adds no heap_fetches, token_fetches or
                    // mesh_heap_reads entry and leaves the eight words symbolic.
                    heap_descriptor=true;
                else
                    refuse(pc,"mesh heap slot lacks masked root constant provenance");
                if (i.op==3 && heap_descriptor) {
                    // The eight words are a whole guest V# whose field bits are not
                    // available here. Record only the heap slot; a consumer that can
                    // name the fields supplies its own contract, and a numeric read
                    // keeps refusing until then.
                    const auto slot=ir.binary("lshr",bytes,"5");
                    heap_descriptor_slots[pc]=immediate ? ir.binary("add",slot,to_string(immediate>>5)) : slot;
                    if (const auto fixed=constant_word(bytes)) {
                        heap_descriptor_slot_values[pc]=(*fixed+immediate)>>5;
                        heap_descriptor_slot_offsets[pc]=*fixed+immediate;
                    }
                }
            } else {
                const auto offset=alu.graphics_registers.find(load.b>>25);
                // Inside an entered EXECZ skip each host thread that runs the load is an active guest lane,
                // and the guest wave runs the load once for them all: from a uniform address every running
                // thread reads the one value the active lanes see.
                const bool entered_skip=exec_skip && exec_skip->guard==lane_active;
                const bool uniform_load=(root_address || i.op>=8) && (whole_wave_execution() || entered_skip) &&
                    !branch && forward.empty() &&
                    ((load.b>>25)==125 ||
                     (offset!=alu.graphics_registers.end() && !uniform(offset->second).empty()));
                alu.memory(load,state);
                if (uniform_load) {
                    for (unsigned j=0;j<memory_count(i);++j) {
                        if (full_exec) remember_scalar(i.dst+j);
                        else {
                            const auto value=alu.read(i.dst+j);
                            active_uniform[value]={lane_active,value};
                        }
                    }
                }
            }
            if (i.op<8 && !root_address) {
                for (unsigned j=0;j<memory_count(i);++j)
                    alu.write(i.dst+j,j>=1 && j<=3 ? texture_metadata[j-1] : string{});
            }
            state=next;
        } else if (table_format_load && (full_exec || exec_skip)) {
            // The shared typed-buffer path checks the destination range and all four V# words.
            // DXIL specification, BufferLoad: one typed element, with separate result components.
            const bool uniform_address=uniform_buffer_address(i);
            alu.memory(i,state);
            if (!full_exec)
                for (unsigned j=0;j<format_width;++j) partial_writes.insert(256+i.dst+j);
            if (uniform_address) mark_uniform_buffer_load(i,format_width);
        } else if (format_width==1 && vector_exec) {
            // The runtime heap contract supplies an R32_UINT view, one component per element.
            const auto base=format_base;
            const auto sym=state[base];
            const auto token=token_fetches.find(sym.definition);
            if (base+4>106 || sym.type!=Symbol::Type::indexed_descriptor || sym.value!=compute_resource_heap ||
                (!heap_fetches.count(sym.definition) && token==token_fetches.end()) || sym.offset)
                refuse(pc,"formatted mesh load lacks an R32_UINT resource heap contract");
            for (unsigned j=1;j<4;++j) {
                auto expected=sym;
                expected.offset=j*4;
                if (!(expected==state[base+j])) refuse(pc,"overwritten mesh heap descriptor");
            }
            string descriptor;
            bool uniform_slot=false;
            if (token!=token_fetches.end()) {
                descriptor=heap_token_slot(token->second);
                uniform_slot=true;
            } else {
                descriptor=root_heap_slot(heap_fetches.at(sym.definition));
            }
            ir.features|=0x40000000;
            const auto handle=ir.heap_handle(descriptor,10,261,false,!uniform_slot); // TypedBuffer, one U32 component.
            const auto index=(i.a&0x2000) ? alu.read(256+(i.b&255)) : string("0");
            const auto word=ir.value("extractvalue %dx.types.ResRet.i32 "+alu.load_buffer(handle,index,false,1)+", 0");
            alu.write(256+i.dst,word);
            if (!full_exec) partial_writes.insert(256+i.dst);
            if (uniform(index)==index) {
                if (full_exec) uniform_values.insert(word);
                else if (whole_wave_execution() && !branch) active_uniform[word]={lane_active,word};
            }
        } else if (image_load && vector_exec && (layout.texture_heap_slot_map ||
                   state[((i.b>>16)&31)*4].type==Symbol::Type::descriptor)) {
            const auto base=((i.b>>16)&31)*4;
            const unsigned dim=(i.a>>3)&7, addr=i.b&255, nsa=(i.a>>1)&3;
            const bool d16=(i.b>>31)!=0;
            // UNORM leaves integer texel coordinates unchanged. GLC, DLC
            // and SLC are read-only cache hints. Require a full T# and 32-bit
            // addresses, with neither LWE nor TFE status reporting.
            if (!image_mask || (i.a&0x3c040u) || (i.b&0x7de00000u) || base+8>106)
                refuse(pc,"unsupported mesh image load operands");
            if (i.dst+vec_count>256) refuse(pc,"mesh image load destination overflow");
            const auto sym=state[base];
            const bool table=sym.type==Symbol::Type::descriptor && sym.value!=compute_resource_heap;
            if (table ? (dim!=0 && dim!=1 && dim!=5) : dim!=0)
                refuse(pc,table ? "unsupported bound mesh image load dimension" :
                                 "mesh image load lacks a remapped Texture1D heap contract");
            const unsigned coords=dim==0 ? 1 : dim==1 ? 2 : 3;
            const unsigned addresses=coords+i.op;
            if (nsa ? (nsa!=1 || addresses==1) : addr+addresses>256)
                refuse(pc,"unsupported mesh image load address list");
            if (table) {
                // The Mesh86 binder consumes a single aligned SRV record.
                // Containers supply its declaration through reflection, while
                // raw programs supply the physical ranges in the guest root.
                if (reflected && !root.NumParameters) {
                    const auto kind=d16 ? ComputeViewKind::d16_load_srv : ComputeViewKind::texture_srv;
                    ComputeViewBinding binding{kind,sym.value,sym.offset,0,0,1,0,dim};
                    if (!apply_reflected_table_use(binding,*reflected))
                        refuse(pc,"mesh image load descriptor lacks a reflected table record");
                } else {
                    const auto &descriptor_table=root.pParameters[sym.value].DescriptorTable;
                    const auto slot=sym.offset/32;
                    uint64_t end=0;
                    bool covered=false;
                    for (unsigned j=0;j<descriptor_table.NumDescriptorRanges;++j) {
                        const auto &range=descriptor_table.pDescriptorRanges[j];
                        const uint64_t first=range.OffsetInDescriptorsFromTableStart==D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND
                            ? end : range.OffsetInDescriptorsFromTableStart;
                        end=first+range.NumDescriptors;
                        if (first<=slot && slot<end && range.RangeType==D3D12_DESCRIPTOR_RANGE_TYPE_SRV)
                            covered=true;
                    }
                    if (!covered) refuse(pc,"mesh image load descriptor is outside its SRV table range");
                }
                alu.image_io(i,state);
            } else {
                // The mesh map's first word is a Texture1D heap index. Its
                // remaining words project metadata from the same guest T#.
                const auto fetch=texture_heap_fetches.find(sym.definition);
                if (!layout.texture_heap_slot_map || sym.type!=Symbol::Type::indexed_descriptor ||
                    sym.value!=compute_resource_heap || sym.offset || fetch==texture_heap_fetches.end())
                    refuse(pc,"mesh image load lacks a remapped Texture1D heap contract");
                for (unsigned j=1;j<8;++j) {
                    auto expected=sym;
                    expected.offset=4*j;
                    expected.projected_numeric=j<=3;
                    if (!(expected==state[base+j])) refuse(pc,"overwritten mesh texture heap descriptor");
                }
                ir.features|=0x40000000;
                const auto handle=ir.heap_handle(fetch->second,1,1033);
                const auto x=alu.read(256+addr);
                const auto level=i.op ? alu.read(256+(nsa ? i.image_address_words[0]&255 : addr+1)) : "0";
                const auto load=ir.invoke("%dx.types.ResRet.f32","textureLoad.f32",66,
                    {{"%dx.types.Handle",handle},{"i32",level},{"i32",x},{"i32","undef"},{"i32","undef"},
                     {"i32","undef"},{"i32","undef"},{"i32","undef"}},"nounwind readonly");
                if (d16) {
                    emitter.result.mesh_texture_heap_d16=true;
                    alu.write_d16_image_result(i,load,[&](unsigned dst,const string &bits) { alu.write(dst,bits); });
                } else {
                    unsigned dst=vec_dst;
                    for (unsigned ch=0;ch<4;++ch) {
                        if (!(image_mask&(1u<<ch))) continue;
                        const auto value=ir.value("extractvalue %dx.types.ResRet.f32 "+load+", "+to_string(ch));
                        alu.write(dst++,ir.value("bitcast float "+value+" to i32"));
                    }
                }
            }
            if (!full_exec)
                for (unsigned j=0;j<vec_count;++j) partial_writes.insert(vec_dst+j);
        } else if (i.enc==Encoding::Image && i.op==0 && !layout.texture_heap_slot_map &&
                   (full_exec || exec_skip)) {
            // A full V# fetched from the resource heap drives one 1D UNORM load
            // of three channels at a VGPR coordinate. The runtime descriptor
            // heap slot holds the guest texture descriptor, so this needs no
            // slot map; the eight-dword fetch above recorded the slot.
            const unsigned dim=(i.a>>3)&7, mask=(i.a>>8)&15;
            const auto base=((i.b>>16)&31)*4;
            const auto sym=state[base];
            if (dim!=0 || mask!=7 || !(i.a&0x1000) || (i.a&0x3c040) || (i.b&0xffe00000u) ||
                (i.b&0x3c000000u) || base+8>106 || i.dst>252 ||
                sym.type!=Symbol::Type::indexed_descriptor || sym.value!=compute_resource_heap ||
                sym.offset ||
                (!heap_fetches.count(sym.definition) && !heap_descriptor_slots.count(sym.definition)))
                refuse(pc,"unsupported mesh image load or descriptor");
            for (unsigned j=1;j<8;++j) {
                auto expected=sym;
                expected.offset=4*j;
                if (!(expected==state[base+j])) refuse(pc,"overwritten mesh texture descriptor");
            }
            string slot;
            const auto fetch=heap_fetches.find(sym.definition);
            if (fetch!=heap_fetches.end()) {
                slot=root_heap_slot(fetch->second);
            } else {
                const auto stored=heap_descriptor_slots.find(sym.definition);
                if (stored==heap_descriptor_slots.end())
                    refuse(pc,"mesh image load lacks a heap descriptor fetch");
                slot=stored->second;
            }
            ir.features|=0x40000000;
            const auto handle=ir.heap_handle(slot,1,1033);
            const auto x=alu.read(256+(i.b&255));
            const auto load=ir.invoke("%dx.types.ResRet.f32","textureLoad.f32",66,
                {{"%dx.types.Handle",handle},{"i32","0"},{"i32",x},{"i32","undef"},{"i32","undef"},
                 {"i32","undef"},{"i32","undef"},{"i32","undef"}},"nounwind readonly");
            for (unsigned j=0;j<3;++j) {
                const auto value=ir.value("extractvalue %dx.types.ResRet.f32 "+load+", "+to_string(j));
                const auto dst=256+i.dst+j;
                alu.write(dst,ir.value("bitcast float "+value+" to i32"));
                if (!full_exec) partial_writes.insert(dst);
            }
        } else if (i.enc==Encoding::Image && i.op==0 && !layout.texture_heap_slot_map &&
                   (full_exec || exec_skip)) {
            // A full V# fetched from the resource heap drives one 1D UNORM load
            // of three channels at a VGPR coordinate. The runtime descriptor
            // heap slot holds the guest texture descriptor, so this needs no
            // slot map; the eight-dword fetch above recorded the slot.
            const unsigned dim=(i.a>>3)&7, mask=(i.a>>8)&15;
            const auto base=((i.b>>16)&31)*4;
            const auto sym=state[base];
            if (dim!=0 || mask!=7 || !(i.a&0x1000) || (i.a&0x3c040) || (i.b&0xffe00000u) ||
                (i.b&0x3c000000u) || base+8>106 || i.dst>252 ||
                sym.type!=Symbol::Type::indexed_descriptor || sym.value!=compute_resource_heap ||
                sym.offset ||
                (!heap_fetches.count(sym.definition) && !heap_descriptor_slots.count(sym.definition)))
                refuse(pc,"unsupported mesh image load or descriptor");
            for (unsigned j=1;j<8;++j) {
                auto expected=sym;
                expected.offset=4*j;
                if (!(expected==state[base+j])) refuse(pc,"overwritten mesh texture descriptor");
            }
            string slot;
            const auto fetch=heap_fetches.find(sym.definition);
            if (fetch!=heap_fetches.end()) {
                const auto &guard=fetch->second;
                const auto &read=guard.selector;
                const auto entry=std::find_if(root_values.begin(),root_values.end(),[&](const auto &x) {
                    return x.second.selector.root_parameter==read.root_parameter &&
                           x.second.selector.dword==read.dword &&
                           !x.second.selector.shift && x.second.selector.mask==~0u;
                });
                if (entry==root_values.end()) refuse(pc,"missing mesh heap selector");
                emitter.result.mesh_heap_reads.push_back(read);
                slot=ir.binary("and",entry->first,to_string(read.mask));
            } else {
                const auto stored=heap_descriptor_slots.find(sym.definition);
                if (stored==heap_descriptor_slots.end())
                    refuse(pc,"mesh image load lacks a heap descriptor fetch");
                slot=stored->second;
            }
            ir.features|=0x40000000;
            const auto handle=ir.heap_handle(slot,1,1033);
            const auto x=alu.read(256+(i.b&255));
            const auto load=ir.invoke("%dx.types.ResRet.f32","textureLoad.f32",66,
                {{"%dx.types.Handle",handle},{"i32","0"},{"i32",x},{"i32","undef"},{"i32","undef"},
                 {"i32","undef"},{"i32","undef"},{"i32","undef"}},"nounwind readonly");
            for (unsigned j=0;j<3;++j) {
                const auto value=ir.value("extractvalue %dx.types.ResRet.f32 "+load+", "+to_string(j));
                const auto dst=256+i.dst+j;
                alu.write(dst,ir.value("bitcast float "+value+" to i32"));
                if (!full_exec) partial_writes.insert(dst);
            }
        } else if (op.form==gfx1013::Form::mtbuf && vector_exec) {
            const auto base=((i.b>>16)&31)*4;
            const auto low=state[base];
            string window;
            if (low.type==Symbol::Type::root_address) {
                const bool zero_stride=state[base+1]==Symbol{Symbol::Type::root_address,low.value,1} &&
                                       state[base+3]==Symbol{Symbol::Type::constant,0x31016fac};
                const bool byte_stride=state[base+1]==Symbol{Symbol::Type::root_stride_one_high,low.value,1} &&
                                       state[base+3]==Symbol{Symbol::Type::constant,0x11014fac};
                if (low.offset || (!zero_stride && !byte_stride) ||
                    !(state[base+2]==Symbol{Symbol::Type::constant,0xffffffff}))
                    refuse(pc,"mesh formatted root load requires an unbounded byte window");
                window=alu.root_buffer_handle(low.value,4);
            }
            alu.formatted_byte_load(i,state,window);
            if (!full_exec) for (unsigned j=0;j<=i.op;++j) partial_writes.insert(256+i.dst+j);
        } else if (i.name=="buffer_load_dword" && vector_exec) {
            const bool uniform_address=uniform_buffer_address(i);
            constexpr unsigned counts[]{1,2,4,3};
            const unsigned count=counts[i.op&3];
            if ((i.a&0x3000)==0x1000)
                mesh_offen_raw_load(alu,i,state,count);
            else
                alu.memory(i,state);
            if (!full_exec)
                for (unsigned j=0;j<count;++j) partial_writes.insert(256+i.dst+j);
            if (uniform_address) mark_uniform_buffer_load(i,count);
        } else if (i.enc==Encoding::Vopc && i.name.substr(0,6)=="v_cmp_" && i.dst<=106 &&
                   !i.dpp_control && !i.scale && !i.clamp && (full_exec || !lane_active.empty())) {
            auto next=transfer(i, state, !layout.wave32, true, false, true);
            auto pred=alu.comparison(i);
            if (!full_exec) pred=ir.value("and i1 "+pred+", "+lane_active);
            const auto bit=ir.value("zext i1 "+pred+" to i32");
            string count_limit;
            if (i.name=="v_cmp_gt_u32" && !i.subword &&
                i.src[0]<106 && linear_threads.count(alu.operand32(i,i.src[1]))) {
                count_limit=alu.operand32(i,i.src[0]);
                lane_limits.emplace(bit,count_limit);
                if (full_exec && !i.abs && !i.neg &&
                    (!export_scratch.indices.empty() || (allocated && count_limit==vertex_count)))
                    exact_count_bits.insert(bit);
            }
            string uniform_pred;
            if (!i.subword) {
                const auto lhs=uniform(alu.operand32(i,i.src[0])), rhs=uniform(alu.operand32(i,i.src[1]));
                if (!lhs.empty() && !rhs.empty()) {
                    uniform_pred=alu.comparison(i,lhs,rhs);
                    mask_uniform[bit]={lane_active,uniform_pred};
                }
            }
            if (i.dst==106) {
                alu.write(106,bit);
                if (!uniform_pred.empty() && exec_nonempty_known()) {
                    const auto any=wave_active.empty() ? uniform_pred : ir.value("and i1 "+uniform_pred+", "+wave_active);
                    alu.write(vcc_nonempty,ir.value("zext i1 "+any+" to i32"));
                    // The branch only needs nonemptiness. Expose mask words when EXEC's bits are known.
                    for (unsigned j=0;j<2;++j) {
                        const auto word=full_exec ? (j && layout.wave32 ? "0" : "4294967295") : exec_value[j];
                        if (!word.empty()) alu.write(vcc_words+j,alu.select(uniform_pred,word,"0"));
                    }
                } else if (full_exec && !count_limit.empty() && uniform(count_limit)==count_limit) {
                    // With full guest EXEC, a lane-linear count reaches this
                    // wave iff its first thread is below the clamped limit.
                    const auto capped=alu.select(alu.cmp("ult",count_limit,to_string(layout.threads)),
                                                count_limit,to_string(layout.threads));
                    const auto base=ir.binary("sub",thread,wave_lane);
                    alu.write(vcc_nonempty,ir.value("zext i1 "+alu.cmp("ugt",capped,base)+" to i32"));
                }
                next[106].type=next[107].type=Symbol::Type::unbound;
            } else {
                alu.write(i.dst,{});
                if (!layout.wave32) alu.write(i.dst+1,{});
                alu.write(1024+i.pc,bit);
            }
            state=next;
        } else if (i.name=="v_cndmask_b32" && !i.scale && !i.clamp && !i.dpp_control &&
                   (full_exec || !lane_active.empty())) {
            if ((i.wide && (i.a&0x7800)) || ((i.abs|i.neg)&4)) refuse(pc,"unsupported mesh CNDMASK operand selection");
            auto a=alu.operand32(i,i.src[0]), b=alu.operand32(i,i.src[1]);
            if (i.subword) {
                a=alu.subword(a,i.src_select[0],i.src_sext[0]);
                b=alu.subword(b,i.src_select[1],i.src_sext[1]);
            }
            if (i.abs&1) a=ir.binary("and",a,"2147483647");
            if (i.abs&2) b=ir.binary("and",b,"2147483647");
            if (i.neg&1) a=ir.binary("xor",a,"2147483648");
            if (i.neg&2) b=ir.binary("xor",b,"2147483648");
            auto bit=alu.graphics_lane_mask(i,state,i.src[2],"unproven mesh CNDMASK");
            const auto value=alu.place_subword(i,alu.select(alu.cmp("ne",bit,"0"),b,a));
            const auto bits=full_exec && !i.subword && !i.abs && !i.neg ? root_bits(i) : std::nullopt;
            alu.write(i.dst,value);
            if (bits) root_values.emplace(value,*bits);
            // A uniform mask proof holds on its lanes and so on any lane set narrowed from them: a select
            // inside a nested CMPX skip still picks the same source in every active lane.
            if (mask_uniform.count(bit) && covered_by(lane_active,mask_uniform.at(bit).first) &&
                !uniform(a).empty() && !uniform(b).empty() && !i.subword) {
                const auto &predicate=mask_uniform.at(bit).second;
                const auto selected=alu.select(predicate,uniform(b),uniform(a));
                active_uniform[value]={lane_active,selected};
                if (full_exec && uniform(b)=="1") one_on_mask.emplace(selected,predicate);
            }
            if (!full_exec) partial_writes.insert(i.dst);
        } else if (i.name=="s_cselect_b64" && !(i.dst&1) && i.dst<=106 &&
                   (i.src[0]==128 || i.src[0]==193) && (i.src[1]==128 || i.src[1]==193)) {
            auto bit=alu.select(alu.cmp("ne",alu.read(128),"0"),i.src[0]==193 ? "1" : "0",i.src[1]==193 ? "1" : "0");
            if (i.dst==106) {
                alu.write(106,bit);
                auto word=ir.binary("sub","0",bit);
                mask_uniform[bit]={"",alu.cmp("ne",bit,"0")};
                alu.write(vcc_words,word); alu.write(vcc_words+1,word); alu.write(vcc_nonempty,word);
                state[106]={}; state[107]={};
            } else {
                auto next=transfer(i, state, !layout.wave32, true, false, true);
                const auto word=ir.binary("sub","0",bit);
                alu.write(i.dst,word); alu.write(i.dst+1,word);
                alu.write(1024+i.pc,bit);
                state=next;
            }
        } else if (i.name=="s_cselect_b64" && i.dst<=104 && !(i.dst&1) && i.src[0]==126 &&
                   i.src[1]==128 && (full_exec || !lane_active.empty())) {
            const auto cond=alu.cmp("ne",alu.read(128),"0");
            const auto pred=full_exec ? cond : ir.value("and i1 "+cond+", "+lane_active);
            for (unsigned j=0;j<2;++j) {
                const auto word=full_exec ? (j && layout.wave32 ? "0" : "4294967295") : exec_value[j];
                alu.write(i.dst+j,word.empty() ? string{} : alu.select(cond,word,"0"));
            }
            state[i.dst]={Symbol::Type::lane_mask,pc,0};
            state[i.dst+1]={Symbol::Type::lane_mask,pc,1};
            const auto lane=ir.value("zext i1 "+pred+" to i32");
            alu.write(1024+pc,lane); mask_uniform[lane]={lane_active,cond};
        } else if ((i.name=="s_not_b64" || (i.name=="s_xor_b64" && i.src[1]==193)) &&
                   i.dst<=104 && !(i.dst&1) && (i.src[0]<=104 || i.src[0]==106) && !(i.src[0]&1)) {
            // VCC is accepted as the source: the compiler inverts a compare into an SGPR pair
            // ("if not VCC") before SAVEEXEC. Its lane bit and wave words are tracked like a pair's.
            // Inactive lanes come out set, as on the GPU; the SAVEEXEC AND with EXEC drops them.
            const auto a=alu.graphics_lane_mask(i,state,i.src[0],"unproven mesh mask complement");
            std::array<string,2> data{};
            for (unsigned j=0;j<2;++j) {
                auto it=alu.graphics_registers.find((i.src[0]==106 ? vcc_words : i.src[0])+j);
                if (it!=alu.graphics_registers.end() && !it->second.empty()) data[j]=ir.binary("xor",it->second,"4294967295");
            }
            alu.write(i.dst,data[0]); alu.write(i.dst+1,data[1]);
            state[i.dst]={Symbol::Type::lane_mask,pc,0}; state[i.dst+1]={Symbol::Type::lane_mask,pc,1};
            const auto bit=ir.binary("xor",a,"1");
            alu.write(1024+pc,bit);
            const bool xor_ones=i.name=="s_xor_b64";
            const auto proof=mask_uniform.find(a);
            if (xor_ones && proof!=mask_uniform.end() && proof->second.first==lane_active)
                mask_uniform[bit]={lane_active,ir.value("xor i1 "+proof->second.second+", true")};
            alu.write(128,xor_ones && !data[0].empty() && !data[1].empty() ?
                ir.value("zext i1 "+alu.cmp("ne",ir.binary("or",data[0],data[1]),"0")+" to i32") : string{});
        } else if (i.name=="s_and_b64" && i.dst==126 && i.src[1]==126 && i.src[0]<=104 &&
                   !full_exec && exec_skip && !branch && !lane_active.empty() &&
                   [&] {
                       auto a=decode(code,i.next,true,true);
                       if (a.name!="s_cbranch_execz" || a.target()<=a.next || a.target()+8>=code.size()) return false;
                       auto inv=decode(code,a.target(),true,true);
                       auto b=decode(code,inv.next,true,true);
                       if (inv.name!="s_andn2_b64" || inv.dst!=126 || inv.src[1]!=126 ||
                           b.name!="s_cbranch_execz" || b.target()<=b.next || b.target()+4>code.size()) return false;
                       auto reset=decode(code,b.target(),true,true);
                       auto parent=saved_mask(inv.src[0]);
                       if (!parent || parent->lane!=lane_active || parent->wave!=wave_active ||
                           reset.name!="s_mov_b64" || reset.dst!=126 || reset.src[0]!=inv.src[0]) return false;
                       auto left=gather_arm(a.next,a.target()),right=gather_arm(b.next,b.target());
                       if (!left || !right) return false;
                       for (auto r : right->inputs) if (left->writes.count(r)) return false;
                       for (auto r : {inv.src[0],inv.src[0]+1}) if (left->writes.count(r) || right->writes.count(r)) return false;
                       branch=Diamond{pc,a.target(),b.target(),save_edge(),{},true};
                       branch->scalar_clobbers=left->writes;
                       branch->scalar_clobbers.insert(right->writes.begin(),right->writes.end());
                       branch->scalar_clobbers.insert(128);
                       branch->lane_else=b.next;
                       auto take=alu.cmp("ne",alu.graphics_lane_mask(i,state,i.src[0],"unproven mesh gather mask"),"0");
                       ir.body<<"  br i1 "<<take<<", label %mesh_then"<<pc<<", label %mesh_else"<<pc
                              <<"\nmesh_then"<<pc<<":\n";
                       pc=a.next;
                       return true;
                   }()) {
            continue;
        } else if (exec_skip && (i.dst==126 || i.dst==127) &&
                   (i.enc==Encoding::Sop1 || i.enc==Encoding::Sop2 || i.enc==Encoding::Sopk) &&
                   !(i.dst==126 && ((i.name=="s_and_b64" && (i.src[0]==126 || i.src[1]==126)) ||
                                  (i.name=="s_andn2_b64" && i.src[0]==126) ||
                                  (i.name=="s_or_b64" && i.src[0]==126 && i.src[1]==126) ||
                                  (i.name=="s_mov_b64" && i.src[0]<=104 && !(i.src[0]&1))))) {
            // An open skip cannot execute a write for lanes outside its guard.
            refuse(pc,"mesh EXEC write inside a lane-skip block");
        } else if (branch && exec_skip && cmpx_children.count(pc) &&
                   saveexec_shapes.count(cmpx_children.at(pc)) && saveexec_shapes.at(cmpx_children.at(pc)).cmpx==pc) {
            // The CMPX of an EXEC copy region inside a SAVEEXEC then arm (match_cmpx_child): an if-only
            // diamond on the compare, nested in this arm, closed by the copy's restore.
            const auto start=cmpx_children.at(pc);
            const auto &shape=saveexec_shapes.at(start);
            const string name(i.name);
            const bool dword=name.size()>4 && (name.compare(name.size()-4,4,"_u32")==0 ||
                name.compare(name.size()-4,4,"_i32")==0 || name.compare(name.size()-4,4,"_f32")==0);
            const bool plain_vopc=i.enc==Encoding::Vopc && !i.wide && !i.subword && !i.dpp_control && dword;
            // The decoder normalizes VOP3 CMPX to Vopc with wide set. A
            // plain unsigned less-than has the same EXEC-only result there.
            if (i.name=="v_cmpx_lt_u32" ? !plain_cmpx_lt(i) : !plain_vopc)
                refuse(pc,"unsupported mesh CMPX in a SAVEEXEC then arm");
            if (full_exec || lane_active.empty() || !branch->masks)
                refuse(pc,"mesh CMPX region needs an exact enclosing arm");
            const auto mask=saved_mask(shape.saved);
            if (mask!=&saved_exec.at(start) || mask->full || mask->lane!=lane_active || mask->wave!=wave_active)
                refuse(pc,"mesh CMPX region lacks its copied EXEC");
            if (const auto edge=forward.upper_bound(pc); edge!=forward.end() && edge->first<shape.end)
                refuse(pc,"mesh scalar branch enters a SAVEEXEC region");
            const auto take=alu.comparison(i);
            const ExecMask parent{lane_active,wave_active,{exec_value[0],exec_value[1]}};
            // A CMPX publishes no lane mask register, so the arm's EXEC words stay unknown.
            ExecMask then_mask;
            then_mask.lane=ir.value("and i1 "+parent.lane+", "+take);
            mask_parent[then_mask.lane]=parent.lane;
            branch_parents.push_back(std::move(*branch));
            branch=Diamond{start,shape.alternate,shape.join,save_edge(),{},false,false,0};
            branch->masks=SaveExecMasks{parent,ExecMask{}};
            for (auto r : shape.then_writes) if (r<=107) branch->scalar_clobbers.insert(r);
            // The CMPX leaves SCC alone, but scalar work in the arm may not, and runs on one path only.
            branch->scalar_clobbers.insert(128);
            ir.body<<"  br i1 "<<take<<", label %mesh_then"<<start<<", label %mesh_else"<<start
                   <<"\nmesh_then"<<start<<":\n";
            apply_exec(then_mask);
            pc=shape.then_begin;
            continue;
        } else if (i.name=="s_and_saveexec_b64" && (exec_skip || saveexec_shapes.count(pc))) {
            if (exec_skip && (full_exec || lane_active.empty() || (branch && !branch->masks)))
                refuse(pc,"mesh SAVEEXEC diamond needs one open lane skip");
            if (exec_skip && !branch) validate_saveexec(i,match_saveexec(i,exec_skip->end,true));
            const auto shape_at=saveexec_shapes.find(pc);
            if (shape_at==saveexec_shapes.end())
                refuse(pc,"mesh SAVEEXEC is outside its enclosing then arm");
            const auto &shape=shape_at->second;
            if (const auto edge=forward.upper_bound(pc); edge!=forward.end() && edge->first<shape.end)
                refuse(pc,"mesh scalar branch enters a SAVEEXEC region");

            const auto bit=alu.graphics_lane_mask(i,state,i.src[0],"unproven mesh SAVEEXEC mask");
            const auto take=alu.cmp("ne",bit,"0");
            const ExecMask parent{lane_active,wave_active,
                {full_exec ? "4294967295" : exec_value[0],
                 full_exec ? (layout.wave32 ? "0" : "4294967295") : exec_value[1]},full_exec};
            std::optional<SaveExecMasks> masks;
            ExecMask then_mask;
            if (full_exec || branch || shape.contains_child || shape.needs_exact_exec) {
                // A nested save can observe the exact EXEC of its enclosing arm.
                // The DXIL branch chooses a lane path. The guest lanes and wave
                // words in that path still have to be intersected with parent EXEC.
                const auto proof=mask_uniform.find(bit);
                const auto narrow=[&](bool inverse) {
                    ExecMask mask;
                    const auto pred=inverse ? ir.value("xor i1 "+take+", true") : take;
                    mask.lane=parent.full ? pred : ir.value("and i1 "+parent.lane+", "+pred);
                    mask_parent[mask.lane]=parent.lane;
                    const auto src=i.src[0]==106 ? vcc_words : i.src[0];
                    for (unsigned j=0;j<2;++j) {
                        const auto word=alu.graphics_registers.find(src+j);
                        if (word!=alu.graphics_registers.end() && !word->second.empty() && !parent.words[j].empty()) {
                            const auto selected=inverse ? ir.binary("xor",word->second,"4294967295") : word->second;
                            mask.words[j]=ir.binary("and",parent.words[j],selected);
                        }
                    }
                    if (!mask.words[0].empty() && !mask.words[1].empty())
                        mask.wave=alu.cmp("ne",ir.binary("or",mask.words[0],mask.words[1]),"0");
                    else if (proof!=mask_uniform.end() && covered_by(parent.lane,proof->second.first) && exec_nonempty_known()) {
                        mask.wave=inverse ? ir.value("xor i1 "+proof->second.second+", true") : proof->second.second;
                        if (!parent.wave.empty()) mask.wave=ir.value("and i1 "+parent.wave+", "+mask.wave);
                    }
                    return mask;
                };
                then_mask=narrow(false);
                if (const auto limit=lane_limits.find(bit); limit!=lane_limits.end())
                    lane_limits.emplace(then_mask.lane,limit->second);
                masks=SaveExecMasks{parent,shape.else_begin ? narrow(true) : ExecMask{}};
            }
            // Read the mask before saving EXEC. The destination may alias it.
            saved_exec[pc]={parent.full,parent.lane,parent.wave,parent.words[0],parent.words[1],alu.graphics_registers,partial_writes};
            alu.write(i.dst,parent.words[0]); alu.write(i.dst+1,parent.words[1]);
            state[i.dst]={Symbol::Type::lane_mask,pc,0};
            state[i.dst+1]={Symbol::Type::lane_mask,pc,1};
            alu.write(1024+pc,parent.full ? "1" : ir.value("zext i1 "+parent.lane+" to i32"));
            alu.write(128,{});
            if (branch) branch_parents.push_back(std::move(*branch));
            branch=Diamond{pc,shape.alternate,shape.join,save_edge(),{},false,exec_skip && shape.join==exec_skip->end,shape.else_begin};
            branch->masks=std::move(masks);
            for (auto r : shape.then_writes) if (r<=107) branch->scalar_clobbers.insert(r);
            if (shape.then_writes.count(106) || shape.then_writes.count(107)) {
                branch->scalar_clobbers.insert(vcc_words);
                branch->scalar_clobbers.insert(vcc_words+1);
                branch->scalar_clobbers.insert(vcc_nonempty);
            }
            branch->scalar_clobbers.insert(128);
            ir.body<<"  br i1 "<<take<<", label %mesh_then"<<pc<<", label %mesh_else"<<pc
                   <<"\nmesh_then"<<pc<<":\n";
            if (branch->masks) {
                apply_exec(then_mask);
                if (!wave_active.empty()) alu.write(128,ir.value("zext i1 "+wave_active+" to i32"));
            }
            pc=shape.then_begin;
            continue;
        } else if (i.name=="s_and_saveexec_b64" && i.dst<=104 && !(i.dst&1) &&
                   !branch && !exec_skip && (full_exec || !lane_active.empty())) {
            const auto src=i.src[0];
            const auto bit=alu.graphics_lane_mask(i,state,src,"unproven mesh SAVEEXEC mask");
            const auto before=lane_active;
            const auto old_bit=full_exec ? "1" : ir.value("zext i1 "+before+" to i32");
            const std::array<string,2> old_words{
                full_exec ? "4294967295" : exec_value[0],
                full_exec ? (layout.wave32 ? "0" : "4294967295") : exec_value[1]};
            std::array<string,2> narrowed;
            for (unsigned j=0;j<2;++j) {
                const auto word=alu.graphics_registers.find((src==106 ? vcc_words : src)+j);
                if (word!=alu.graphics_registers.end() && !word->second.empty() && !old_words[j].empty())
                    narrowed[j]=ir.binary("and",old_words[j],word->second);
            }
            // Read the mask before saving EXEC. The destination may alias it.
            before_narrowing[before]=save_edge();
            saved_exec[pc]={full_exec,before,wave_active,old_words[0],old_words[1],alu.graphics_registers,partial_writes};
            alu.write(i.dst,old_words[0]); alu.write(i.dst+1,old_words[1]);
            state[i.dst]={Symbol::Type::lane_mask,pc,0};
            state[i.dst+1]={Symbol::Type::lane_mask,pc,1};
            alu.write(1024+pc,old_bit);
            full_exec=false;
            lane_active=alu.cmp("ne",ir.binary("and",old_bit,bit),"0");
            mask_parent[lane_active]=before;
            if (auto limit=lane_limits.find(bit); limit!=lane_limits.end())
                lane_limits.emplace(lane_active,limit->second);
            exec_value[0]=narrowed[0]; exec_value[1]=narrowed[1];
            wave_active=narrowed[0].empty() || narrowed[1].empty() ? string{} :
                alu.cmp("ne",ir.binary("or",narrowed[0],narrowed[1]),"0");
            if (before.empty() && exact_count_bits.count(bit))
                export_count_masks.emplace(lane_active,ExportCountMask{lane_limits.at(bit),wave_active});
            alu.write(128,wave_active.empty() ? string{} : ir.value("zext i1 "+wave_active+" to i32"));
        } else if ((i.name=="s_or_b64" || i.name=="s_and_b64" || i.name=="s_andn2_b64" ||
                    (i.name=="s_xor_b64" && i.dst==106)) &&
                   (i.dst<=106 || i.dst==126) && !(i.dst&1)) {
            auto mask_word=[&](unsigned src,unsigned j) -> string {
                if (src==126) return full_exec ? (j && layout.wave32 ? "0" : "4294967295") : exec_value[j];
                if (i.dst==106 && (src==128 || src==193)) return src==128 ? "0" : "4294967295";
                if (src==106) src=vcc_words;
                auto v=alu.graphics_registers.find(src+j);
                return v==alu.graphics_registers.end() ? string{} : v->second;
            };
            auto lane_bit=[&](unsigned src) {
                if (src==126 && (full_exec || !lane_active.empty()))
                    return full_exec ? string("1") : ir.value("zext i1 "+lane_active+" to i32");
                if (i.dst==106) {
                    if (src==128 || src==193) return string(src==128 ? "0" : "1");
                    if (src<=104 && !(src&1) && state[src].type!=Symbol::Type::lane_mask &&
                        state[src].type!=Symbol::Type::uniform_mask) {
                        const auto lo=mask_word(src,0), hi=mask_word(src,1);
                        if (!lo.empty() && !hi.empty() && uniform(lo)==lo && uniform(hi)==hi) {
                            const auto half=alu.select(alu.cmp("ult",wave_lane,"32"),lo,hi);
                            return ir.binary("and",ir.binary("lshr",half,ir.binary("and",wave_lane,"31")),"1");
                        }
                    }
                }
                return alu.graphics_lane_mask(i,state,src,"unproven mesh mask operand");
            };
            const auto a=lane_bit(i.src[0]),b=lane_bit(i.src[1]);
            auto combine=[&](const string &x,const string &y,bool lane) {
                if (x.empty() || y.empty()) return string{};
                return ir.binary(i.name=="s_or_b64" ? "or" : i.name=="s_xor_b64" ? "xor" : "and",x,i.name=="s_andn2_b64" ?
                                 ir.binary("xor",y,lane ? "1" : "4294967295") : y);
            };
            const auto lo=combine(mask_word(i.src[0],0),mask_word(i.src[1],0),false);
            const auto hi=combine(mask_word(i.src[0],1),mask_word(i.src[1],1),false);
            const auto bit=combine(a,b,true);
            if (i.name=="s_and_b64" || i.name=="s_andn2_b64") {
                auto limit=lane_limits.find(a);
                if (limit==lane_limits.end() && i.name=="s_and_b64") limit=lane_limits.find(b);
                if (limit!=lane_limits.end()) lane_limits.emplace(bit,limit->second);
            }
            string any;
            if (!lo.empty() && !hi.empty()) any=ir.binary("or",lo,hi);
            else if (((i.src[0]==126) || (i.src[1]==126 && i.name=="s_and_b64")) && (i.name=="s_andn2_b64" || i.name=="s_and_b64") && mask_uniform.count(i.src[0]==126 ? b : a) &&
                     covered_by(lane_active,mask_uniform.at(i.src[0]==126 ? b : a).first) &&
                     exec_nonempty_known()) {
                auto flag=mask_uniform.at(i.src[0]==126 ? b : a).second;
                if (i.name=="s_andn2_b64") flag=ir.value("xor i1 "+flag+", true");
                if (!wave_active.empty()) flag=ir.value("and i1 "+flag+", "+wave_active);
                any=ir.value("zext i1 "+flag+" to i32");
            }
            if (i.dst==126) {
                const auto before=lane_active;
                if (i.name=="s_and_b64" && (i.src[0]==126 || i.src[1]==126))
                    before_narrowing[before]=save_edge();
                // Adding lanes exposes raw narrowed writes in lanes that did not execute them.
                if (!((i.name=="s_and_b64" && (i.src[0]==126 || i.src[1]==126)) ||
                      (i.name=="s_andn2_b64" && i.src[0]==126) ||
                      (i.name=="s_or_b64" && i.src[0]==126 && i.src[1]==126))) {
                    remember_partial();
                    for (auto r : partial_writes) alu.write(r,{});
                    partial_writes.clear();
                }
                full_exec=false;
                lane_active=alu.cmp("ne",bit,"0");
                if (auto limit=lane_limits.find(bit); limit!=lane_limits.end())
                    lane_limits.emplace(lane_active,limit->second);
                if (i.name!="s_or_b64" && (i.src[0]==126 || (i.name=="s_and_b64" && i.src[1]==126))) mask_parent[lane_active]=before;
                wave_active=lo.empty() || hi.empty() ? string{} : alu.cmp("ne",ir.binary("or",lo,hi),"0");
                exec_value[0]=lo; exec_value[1]=hi;
            } else if (i.dst==106) {
                alu.write(106,bit);
                alu.write(vcc_words,lo); alu.write(vcc_words+1,hi);
                // VCCZ sees only VCC_LO in wave32. The B64 operation's
                // SCC still tests both words.
                alu.write(vcc_nonempty,layout.wave32 && !lo.empty() ? lo : any);
                state[106].type=lo.empty()?Symbol::Type::unbound:Symbol::Type::unknown;
                state[107].type=hi.empty()?Symbol::Type::unbound:Symbol::Type::unknown;
            } else {
                alu.write(i.dst,lo); alu.write(i.dst+1,hi);
                state[i.dst]={Symbol::Type::lane_mask,pc,0};
                state[i.dst+1]={Symbol::Type::lane_mask,pc,1};
                alu.write(1024+pc,bit);
                if (i.name=="s_or_b64") {
                    const auto left=mask_uniform.find(a), right=mask_uniform.find(b);
                    if (left!=mask_uniform.end() && right!=mask_uniform.end() &&
                        left->second.first==lane_active && right->second.first==lane_active)
                        mask_uniform[bit]={lane_active,ir.value("or i1 "+left->second.second+", "+right->second.second)};
                }
            }
            alu.write(128,any.empty() ? string{} : ir.value("zext i1 "+alu.cmp("ne",any,"0")+" to i32"));
        } else if ((i.name=="s_bitset0_b32" || i.name=="s_bitset1_b32") && i.dst<106) {
            auto bit=ir.binary("shl","1",ir.binary("and",alu.operand32(i,i.src[0]),"31"));
            const auto old=alu.operand32(i,i.dst);
            alu.write(i.dst,i.name=="s_bitset0_b32" ? ir.binary("and",old,ir.binary("xor",bit,"4294967295")) :
                      ir.binary("or",old,bit));
        } else if (descriptor_numeric(i)) {
            // The descriptor word was materialized from the runtime table.
        } else if (i.enc==Encoding::Sopk && iname.rfind("s_cmpk_",0)==0) {
            // SCC = S0 <op> SIMM16, with the immediate zero-extended for the u32 forms and
            // sign-extended for the i32 forms; S0 is unchanged. Only an SGPR is compared:
            // VCC, EXEC, M0 and the other special operands stay refused.
            if (i.dst>=106) refuse(pc,"mesh SOPK compare of a special register");
            scalar_arithmetic(i);
        } else if (i.name=="s_bitcmp0_b32" || i.name=="s_bitcmp1_b32" || i.name=="s_cmp_lt_u32" ||
                   i.name=="s_mulk_i32" || i.name=="s_addk_i32" || i.name=="s_mul_i32" || i.name=="s_add_u32" || i.name=="s_add_i32" || i.name=="s_max_u32" ||
                   i.name=="s_sub_i32" || i.name=="s_mul_hi_u32" || i.name=="s_lshl2_add_u32" ||
                   i.name=="s_cmp_gt_i32" || i.name=="s_cmp_lt_i32" || i.name=="s_cmp_ge_i32" || i.name=="s_cmp_eq_u32" || i.name=="s_cmp_eq_i32" || i.name=="s_cmp_lg_u32" || i.name=="s_cmp_ge_u32" || i.name=="s_cmp_lg_i32" || i.name=="s_cmp_gt_u32" || i.name=="s_cmp_le_u32" || i.name=="s_cselect_b32") {
            if (i.dst==126 || i.dst==127) refuse(pc,"mesh scalar write to EXEC");
            if (i.dst==106 || i.dst==107) refuse(pc,"mesh scalar write to VCC");
            scalar_arithmetic(i);
        } else if (raw==0xbefe04c1) {
            full_exec=true;
            export_limit.clear();
            remember_partial();
            keep_bounded_partials();
            wave_active.clear(); lane_active.clear();
            exec_value[0].clear(); exec_value[1].clear();
        } else if (i.name=="s_mov_b64" && i.dst==106 && i.src[0]==126 &&
                   (full_exec || !lane_active.empty())) {
            alu.write(106,full_exec ? "1" : ir.value("zext i1 "+lane_active+" to i32"));
            alu.write(vcc_words,full_exec ? "4294967295" : exec_value[0]);
            alu.write(vcc_words+1,full_exec ? (layout.wave32 ? "0" : "4294967295") : exec_value[1]);
            if (exec_nonempty_known())
                alu.write(vcc_nonempty,wave_active.empty() ? "1" : ir.value("zext i1 "+wave_active+" to i32"));
            state[106]={}; state[107]={};
        } else if (i.name=="s_mov_b64" && i.dst==106 && (i.src[0]==128 || i.src[0]==193)) {
            const bool set=i.src[0]==193;
            auto value=set ? "4294967295" : "0";
            alu.write(106,set ? "1" : "0"); alu.write(vcc_words,value); alu.write(vcc_words+1,value);
            alu.write(vcc_nonempty,value);
            state[106]=state[107]={Symbol::Type::constant,set ? ~0u : 0u};
            // Thread the known-zero predecessor through a mask test before
            // merging with paths that computed its optional buffer values.
            if (!set && i.next+8<=code.size() && !branch && gfx1013::probe_instruction(code,i.next).name=="s_and_b64") {
                auto test=decode(code,i.next,true,true);
                auto jump=decode(code,test.next,true,true);
                if (test.name=="s_and_b64" && test.dst<=104 && !(test.dst&1) &&
                    ((test.src[0]==106 && test.src[1]==126) || (test.src[0]==126 && test.src[1]==106)) &&
                    jump.name=="s_cbranch_scc0" && jump.target()>=jump.next && jump.target()<code.size() &&
                    (!exec_skip || jump.target()<=exec_skip->end)) {
                    alu.write(test.dst,"0"); alu.write(test.dst+1,"0"); alu.write(128,"0");
                    state[test.dst]={Symbol::Type::uniform_mask,test.pc,0};
                    state[test.dst+1]={Symbol::Type::uniform_mask,test.pc,1};
                    alu.write(1024+test.pc,"0");
                    ir.body<<"  br label %"<<arrive(jump.target())<<"\n";
                    live=false;
                }
            }
        } else if (i.name=="s_mov_b64" && i.dst==106 && i.src[0]<=104 && !(i.src[0]&1)) {
            const auto src=i.src[0];
            const auto old=state;
            const auto next=transfer(i, state, !layout.wave32, true, false, true);
            auto physical=[&](unsigned r) {
                auto it=alu.graphics_registers.find(r); return it==alu.graphics_registers.end() ? string{} : it->second;
            };
            const auto lo=physical(src), hi=physical(src+1);
            string bit;
            if (old[src].type==Symbol::Type::lane_mask || old[src].type==Symbol::Type::uniform_mask)
                bit=alu.graphics_lane_mask(i,old,src,"unproven mesh VCC move");
            else if (!lo.empty() && !hi.empty()) {
                auto half=alu.select(alu.cmp("ult",wave_lane,"32"),lo,hi);
                bit=ir.binary("and",ir.binary("lshr",half,ir.binary("and",wave_lane,"31")),"1");
            }
            alu.write(106,bit); alu.write(vcc_words,lo); alu.write(vcc_words+1,hi);
            alu.write(vcc_nonempty,layout.wave32 ? lo :
                      lo.empty() || hi.empty() ? string{} : ir.binary("or",lo,hi));
            state=next;
        } else if (i.name=="s_mov_b64" && i.dst<=104 && !(i.dst&1) && i.src[0]==126 &&
                   (full_exec || !lane_active.empty())) {
            alu.write(i.dst,full_exec ? "4294967295" : exec_value[0]);
            alu.write(i.dst+1,full_exec ? (layout.wave32 ? "0" : "4294967295") : exec_value[1]);
            state[i.dst]={Symbol::Type::lane_mask,pc,0}; state[i.dst+1]={Symbol::Type::lane_mask,pc,1};
            alu.write(1024+pc,full_exec ? "1" : ir.value("zext i1 "+lane_active+" to i32"));
            saved_exec[pc]={full_exec,lane_active,wave_active,exec_value[0],exec_value[1],alu.graphics_registers,partial_writes};
        } else if (i.name=="s_mov_b64" && i.dst==126 && i.src[0]<=104 && !(i.src[0]&1)) {
            const auto mask=saved_mask(i.src[0]);
            // The guard restored after one CMPX narrowed it inside the skip: each register is either
            // unchanged since that CMPX or merged per lane against its value then.
            const bool narrowed_restore=exec_skip && !branch && skip_narrowing && skip_narrowing->lane==lane_active &&
                skip_narrowing->skip==exec_skip->start &&
                mask && !mask->full && mask->lane==exec_skip->guard && mask->wave==exec_skip->wave_guard;
            if (exec_skip && !diamond_exec_restore && !narrowed_restore &&
                !((closed_nested_skip || after_diamond_join) && mask && !mask->full && mask->lane==exec_skip->guard &&
                  mask->wave==exec_skip->wave_guard))
                refuse(pc,"mesh EXEC write inside a lane-skip block");
            if (!mask) refuse(pc,"mesh EXEC restore lacks a still-valid reaching mask");
            // Nested CMPX skips that closed here carried the enclosing skip's guard (see close_skip):
            // each skip merged per lane, so every register is already exact for the restored lanes.
            const bool carried=closed_nested_skip && exec_skip && carried_at==pc && !carried_lane.empty() &&
                carried_lane==exec_skip->guard && mask->lane==carried_lane && mask->wave==exec_skip->wave_guard;
            if (narrowed_restore) {
                std::set<unsigned> remaining;
                for (auto r:partial_writes) {
                    const auto &now=alu.graphics_registers.at(r);
                    const auto at=skip_narrowing->regs.find(r);
                    const auto merged=skip_narrowing->merged.find(r);
                    if ((at!=skip_narrowing->regs.end() && !at->second.empty() && at->second==now) ||
                        (merged!=skip_narrowing->merged.end() && merged->second==now)) remaining.insert(r);
                    else alu.write(r,{});
                }
                partial_writes=std::move(remaining);
                skip_narrowing.reset();
            } else if (mask->lane!=lane_active && !carried) {
                auto at_narrow=before_narrowing.find(mask->lane);
                const auto &regs=at_narrow==before_narrowing.end() ? mask->regs : at_narrow->second.regs;
                const auto &valid=at_narrow==before_narrowing.end() ? mask->partial : at_narrow->second.partial;
                std::set<unsigned> remaining;
                for (auto r:partial_writes) {
                    if (value_limits.count(alu.graphics_registers.at(r))) continue;
                    auto at=regs.find(r);
                    if (at==regs.end() || at->second.empty() || at->second!=alu.graphics_registers.at(r))
                        alu.write(r,{});
                    else if (valid.count(r)) remaining.insert(r);
                }
                partial_writes=std::move(remaining);
            }
            full_exec=mask->full; lane_active=mask->lane; wave_active=mask->wave;
            exec_value[0]=mask->lo; exec_value[1]=mask->hi;
        } else if (i.name=="s_mov_b64" && i.dst<=104 && !(i.dst&1) && i.src[0]<=104 && !(i.src[0]&1)) {
            auto next=transfer(i, state, !layout.wave32, true, false, true);
            auto src=alu.graphics_registers.find(i.src[0]), high=alu.graphics_registers.find(i.src[0]+1);
            auto lo=src==alu.graphics_registers.end() ? string{} : src->second;
            auto hi=high==alu.graphics_registers.end() ? string{} : high->second;
            alu.write(i.dst,lo);
            alu.write(i.dst+1,hi);
            state=next;
        } else if (i.name=="s_mov_b64" && i.dst<=104 && !(i.dst&1) && i.src[0]>=128 && i.src[0]<=208) {
            auto next=transfer(i, state, !layout.wave32, true, false, true);
            alu.write(i.dst,to_string(next[i.dst].value)); alu.write(i.dst+1,to_string(next[i.dst+1].value));
            state=next;
        } else if (i.name=="s_mov_b32" && i.dst==125 && constant32(i,i.src[0])) {
            // NULL discards the scalar move; MOV does not write SCC.
        } else if (i.name=="s_mov_b32" && i.dst==124) {
            allocation_word=constant32(i,i.src[0]);
        } else if (i.name=="s_mov_b32" && (i.dst==106 || i.dst==107)) {
            // A partial write invalidates both representations of the pair.
            alu.write(106,{}); alu.write(107,{});
            state[106]={}; state[107]={};
        } else if (i.name=="s_movk_i32" && i.dst<106) {
            alu.arithmetic(i,state);
            state=transfer(i, state, !layout.wave32, true, false, true);
            known_words[alu.read(i.dst)]=static_cast<unsigned>(static_cast<std::int16_t>(i.a));
        } else if (i.name=="s_mov_b32" && i.dst<106) {
            const auto provenance=source(i,i.src[0],state);
            if (auto value=constant32(i,i.src[0])) {
                alu.write(i.dst,to_string(*value));
                known_words[alu.read(i.dst)]=*value;
            }
            else if (i.src[0]<=107) {
                const auto source=alu.graphics_registers.find(i.src[0]<106 ? i.src[0] : vcc_words+i.src[0]-106);
                alu.write(i.dst,source==alu.graphics_registers.end() ? string{} : source->second);
            } else if (i.src[0]==253) alu.write(i.dst,alu.read(128));
            else refuse(pc,"unsupported scalar mesh entry operand");
            state[i.dst]=provenance;
        } else if (const auto entry_wave_bits=entry_wave_info(i); !entry_wave_bits.empty()) {
            alu.write(i.dst,entry_wave_bits);
            alu.write(128,ir.value("zext i1 "+alu.cmp("ne",entry_wave_bits,"0")+" to i32"));
        } else if (i.name=="s_bcnt1_i32_b64" && i.src[0]<=104 && !(i.src[0]&1) && i.dst<106) {
            auto pop=[&](unsigned r) {
                return ir.invoke("i32","unaryBits.i32",31,{{"i32",alu.read(r)}},"nounwind readnone");
            };
            const auto lo=pop(i.src[0]), hi=pop(i.src[0]+1);
            const auto sum=ir.binary("add",lo,hi);
            alu.write(i.dst,sum);
            alu.write(128,ir.value("zext i1 "+alu.cmp("ne",sum,"0")+" to i32"));
        } else if (i.name=="s_bfe_u32" || i.name=="s_min_u32" || i.name=="s_bfe_i32" ||
                   i.name=="s_not_b32" || i.name=="s_brev_b32" || i.name=="s_bcnt0_i32_b32" || i.name=="s_bcnt1_i32_b32") {
            // The shared scalar ALU lowers each one, SCC included (s_brev_b32 leaves it unchanged;
            // s_bcnt0/1_i32_b32 set it to D != 0).
            if (i.dst==126 || i.dst==127) refuse(pc,"mesh scalar write to EXEC");
            if (i.dst==106 || i.dst==107) refuse(pc,"mesh scalar write to VCC");
            // A lane-mask word (VCC, EXEC) or another special operand is not a counted scalar here.
            if ((i.name=="s_bcnt0_i32_b32" || i.name=="s_bcnt1_i32_b32") && i.src[0]>=106 && !constant32(i,i.src[0]))
                refuse(pc,"mesh scalar bit count of a special register");
            scalar_arithmetic(i);
        } else if (i.name=="v_readfirstlane_b32" && i.dst<106 && i.src[0]==261 && !exchanged_group.empty() && full_exec) {
            alu.write(i.dst,exchanged_group);
        } else if (i.name=="v_readfirstlane_b32" && i.dst<106 && i.src[0]>=256 && i.src[0]<512 &&
                   !i.dpp_control && !i.subword && (full_exec || !lane_active.empty())) {
            const auto source=alu.read(i.src[0]);
            const auto proven=uniform(source);
            const bool nonempty=full_exec || (exec_skip && exec_skip->guard==lane_active);
            // Empty EXEC can select lane zero, so an active-lanes-only value is insufficient.
            const bool complete_source=!partial_writes.count(i.src[0]) && !value_limits.count(source);
            if (full_exec && root_values.count(source)) alu.write(i.dst,source);
            else if (!proven.empty() && (nonempty || (complete_source && proven==source))) alu.write(i.dst,proven);
            else {
                // Full EXEC is converged once every arm and skip has closed,
                // even if a wave-varying scalar branch cleared group_flow.
                // Narrowed EXEC still needs the group-flow proof. A whole-wave
                // skip can supply it only in a single wave with no per-lane parent.
                const bool barrier_safe=full_exec ? !exec_skip : group_flow &&
                    (!exec_skip || (layout.threads<=width && !exec_skip->per_lane &&
                        std::none_of(skip_parents.begin(),skip_parents.end(),[](const Skip &skip) { return skip.per_lane; })));
                if (branch || !forward.empty() || !barrier_safe || (!nonempty && !complete_source))
                    refuse(pc,"unsupported mesh instruction or EXEC state: "+iname);
                const auto tag=to_string(pc);
                const auto name="meshReadFirstLane"+tag;
                const unsigned waves=(layout.threads+width-1)/width;
                // A separate slot per instruction prevents a later store racing an earlier load.
                declare_shared(pc,name,waves);
                const auto slot=alu.shared_address(name,waves,wave_number);
                auto leader=alu.cmp("eq",wave_lane,"0");
                if (!full_exec) {
                    const auto min_name="meshFirstActiveLane"+tag;
                    declare_shared(pc,min_name,waves);
                    const auto min_slot=alu.shared_address(min_name,waves,wave_number);
                    ir.body<<"  br i1 "<<leader<<", label %mesh_init_lane"<<tag<<", label %mesh_rank_lanes"<<tag
                           <<"\nmesh_init_lane"<<tag<<":\n  store i32 "<<width<<", i32 addrspace(3)* "<<min_slot<<", align 4\n"
                           <<"  br label %mesh_rank_lanes"<<tag<<"\nmesh_rank_lanes"<<tag<<":\n";
                    alu.barrier();
                    ir.body<<"  br i1 "<<lane_active<<", label %mesh_offer_lane"<<tag<<", label %mesh_pick_lane"<<tag
                           <<"\nmesh_offer_lane"<<tag<<":\n";
                    ir.value("atomicrmw umin i32 addrspace(3)* "+min_slot+", i32 "+wave_lane+" monotonic");
                    ir.body<<"  br label %mesh_pick_lane"<<tag<<"\nmesh_pick_lane"<<tag<<":\n";
                    alu.barrier();
                    const auto first=ir.value("load i32, i32 addrspace(3)* "+min_slot+", align 4");
                    // The sentinel survives an empty EXEC. RDNA 2 reads lane zero in that case.
                    const auto index=alu.select(alu.cmp("eq",first,to_string(width)),"0",first);
                    leader=alu.cmp("eq",wave_lane,index);
                }
                ir.body<<"  br i1 "<<leader<<", label %mesh_publish"<<tag<<", label %mesh_broadcast"<<tag
                       <<"\nmesh_publish"<<tag<<":\n  store i32 "<<source<<", i32 addrspace(3)* "<<slot<<", align 4\n"
                       <<"  br label %mesh_broadcast"<<tag<<"\nmesh_broadcast"<<tag<<":\n";
                alu.barrier();
                alu.write(i.dst,ir.value("load i32, i32 addrspace(3)* "+slot+", align 4"));
                // remember_scalar records wave uniformity. One guest wave also proves group uniformity.
                uniform_inputs=waves==1;
            }
            state[i.dst]={};
        } else if (i.name=="s_pack_ll_b32_b16" || i.name=="s_pack_hh_b32_b16") {
            if (i.dst==126 || i.dst==127) refuse(pc,"mesh scalar write to EXEC");
            if (i.dst==106 || i.dst==107) refuse(pc,"mesh scalar write to VCC");
            const auto a=alu.operand32(i,i.src[0]),b=alu.operand32(i,i.src[1]);
            const bool high=i.name=="s_pack_hh_b32_b16";
            alu.write(i.dst,ir.binary("or",high ? ir.binary("lshr",a,"16") : ir.binary("and",a,"65535"),
                         high ? ir.binary("and",b,"4294901760") : ir.binary("shl",b,"16")));
        } else if (i.enc==Encoding::Sop2 && i.dst<106 && (i.name=="s_lshr_b32" || i.name=="s_lshl_b32" ||
                   i.name=="s_or_b32" || i.name=="s_and_b32" || i.name=="s_xor_b32")) {
            const auto known=[&](unsigned r) {
                return constant32(i,r).has_value() ||
                    (alu.graphics_registers.count(r) && !alu.graphics_registers.at(r).empty());
            };
            if (known(i.src[0]) && known(i.src[1])) {
                const auto a=alu.operand32(i,i.src[0]), b=alu.operand32(i,i.src[1]);
                const bool shift=i.name=="s_lshl_b32" || i.name=="s_lshr_b32";
                const auto value=ir.binary(i.name=="s_lshl_b32" ? "shl" : i.name=="s_lshr_b32" ? "lshr" :
                                           i.name=="s_or_b32" ? "or" : i.name=="s_xor_b32" ? "xor" : "and",
                                           a,shift ? ir.binary("and",b,"31") : b);
                const auto av=constant_word(a);
                const auto bv=constant_word(b);
                if (av && bv) {
                    if (i.name=="s_and_b32") known_words[value]=*av & *bv;
                    if (i.name=="s_or_b32") known_words[value]=*av | *bv;
                    if (i.name=="s_xor_b32") known_words[value]=*av ^ *bv;
                    if (i.name=="s_lshl_b32") known_words[value]=*av << (*bv & 31);
                    if (i.name=="s_lshr_b32") known_words[value]=*av >> (*bv & 31);
                }
                if (i.name=="s_lshl_b32" && a==wave_number && constant32(i,i.src[1])==(layout.wave32 ? 5u : 6u))
                    wave_bases.insert(value);
                const auto imm=constant32(i,i.src[1]);
                if (i.name=="s_lshl_b32" && imm && *imm>=5 && *imm<32)
                    heap_entry_offsets.insert(value);
                if (const auto bits=root_bits(i)) root_values.emplace(value,*bits);
                const auto next=transfer(i, state, !layout.wave32, true, false, true);
                alu.write(i.dst,value);
                state[i.dst]=next[i.dst];
                alu.write(128,ir.value("zext i1 "+alu.cmp("ne",value,"0")+" to i32"));
            }
            else {
                alu.write(i.dst,{});
                alu.write(128,{});
            }
        } else if (full_exec && (i.name=="v_mbcnt_lo_u32_b32" || i.name=="v_mbcnt_hi_u32_b32") && i.src[0]==193) {
            const auto add=i.name=="v_mbcnt_lo_u32_b32" ? alu.select(alu.cmp("ult",wave_lane,"32"),wave_lane,"32") :
                alu.select(alu.cmp("ult",wave_lane,"32"),"0",ir.binary("sub",wave_lane,"32"));
            const auto base=alu.operand32(i,i.src[1]);
            const auto value=ir.binary("add",base,add);
            if (i.name=="v_mbcnt_lo_u32_b32") {
                if (base=="0") low_lane.insert(value);
                if (wave_bases.count(base)) low_group.insert(value);
            } else {
                if (low_lane.count(base)) whole_lane.insert(value);
                if (low_group.count(base)) linear_threads.insert(value);
            }
            alu.write(i.dst,value);
        } else if (i.name=="v_perm_b32" && !i.abs && !i.neg && !i.clamp && !i.scale && !i.subword &&
                   !i.dpp_control && vector_exec) {
            // RDNA V_PERM_B32: selectors 0..3 index src1, 4..7 index src0,
            // 8..11 replicate the sign of each halfword; 12 zero-fills.
            const auto selectors=constant32(i,i.src[2]);
            if (!selectors) refuse(pc,"dynamic mesh byte permutation");
            const auto a=alu.operand32(i,i.src[0]), b=alu.operand32(i,i.src[1]);
            string result="0";
            for (unsigned j=0;j<4;++j) {
                const unsigned sel=(*selectors>>(j*8))&255;
                string byte;
                if (sel<8) byte=ir.binary("and",ir.binary("lshr",sel<4 ? b : a,to_string((sel&3)*8)),"255");
                else if (sel<12) {
                    const auto bit=ir.binary("and",ir.binary("lshr",sel<10 ? b : a,to_string((sel&1)*16+15)),"1");
                    byte=alu.select(alu.cmp("ne",bit,"0"),"255","0");
                } else byte=sel==12 ? "0" : "255";
                result=ir.binary("or",result,ir.binary("shl",byte,to_string(j*8)));
            }
            alu.write(i.dst,result);
            if (!full_exec) partial_writes.insert(i.dst);
        } else if ((i.name=="v_min_f32" || i.name=="v_bfi_b32" || i.name=="v_med3_f32" || i.name=="v_exp_f32") &&
                   (i.dpp_control || i.subword || (i.wide && (i.a&0x7800)) || i.clamp || i.scale)) {
            // Only the plain e32/e64 forms: DPP, SDWA, op_sel, clamp and omod stay refused.
            // v_min_f32 abs/neg are sign-bit operations in the shared float ALU; v_bfi_b32
            // takes no float modifiers there.
            refuse(pc,"unsupported mesh "+iname+" operand modifiers");
        } else if (i.name=="v_exp_f32" && i.wide && (i.src[1] || i.src[2] || ((i.abs|i.neg)&6))) {
            refuse(pc,"unsupported mesh v_exp_f32 unused operands");
        } else if (vector_exec && (i.name=="v_trunc_f32" || i.name=="v_floor_f32" ||
                    i.name=="v_ceil_f32" || i.name=="v_rndne_f32" || i.name=="v_fract_f32" ||
                    i.name=="v_cvt_u32_f32" || i.name=="v_cvt_i32_f32" || i.name=="v_mul_u32_u24" || i.name=="v_lshl_or_b32" ||
                    i.name=="v_add_lshl_u32" || i.name=="v_lshrrev_b64" || i.name=="v_lshlrev_b64" || i.name=="v_mad_legacy_f32" ||
                    i.name=="v_mad_f32" ||
                    i.name=="v_mul_lo_u32" || i.name=="v_mul_hi_u32" || i.name=="v_mac_f32" || i.name=="v_mul_legacy_f32" || i.name=="v_sub_f32" ||
                    i.name=="v_subrev_f32" || i.name=="v_fmac_f32" || i.name=="v_fmamk_f32" || i.name=="v_fmaak_f32" ||
                    i.name=="v_rsq_f32" || i.name=="v_rcp_f32" || i.name=="v_rcp_iflag_f32" || i.name=="v_sqrt_f32" ||
                    i.name=="v_ashrrev_i32" || i.name=="v_fma_mixlo_f16" || i.name=="v_fma_mixhi_f16" || i.name=="v_fma_mix_f32" || i.name=="v_pack_b32_f16" ||
                    i.name=="v_exp_f32" || i.name=="v_log_f32" || i.name=="v_sin_f32" || i.name=="v_cos_f32" ||
                    i.name.substr(0,15)=="v_cvt_f32_ubyte" || i.name=="v_min_u32" || i.name=="v_max_f32" ||
                    i.name=="v_min_f32" || i.name=="v_med3_f32" || i.name=="v_bfi_b32" ||
                    i.name=="v_mad_u32_u24" || i.name=="v_add3_u32" || i.name=="v_xad_u32" || i.name=="v_bfe_u32" || i.name=="v_mov_b32" || i.name=="v_add_nc_u32" || i.name=="v_sub_nc_u32" || i.name=="v_subrev_nc_u32" || i.name=="v_add_co_ci_u32" || i.name=="v_lshlrev_b32" ||
                    i.name=="v_sub_co_u32" || i.name=="v_subrev_co_u32" ||
                    i.name=="v_lshrrev_b32" || i.name=="v_or_b32" || i.name=="v_or3_b32" || i.name=="v_and_or_b32" ||
                    i.name=="v_and_b32" ||
                    i.name=="v_xor_b32" || i.name=="v_lshl_add_u32" || i.name=="v_cvt_f32_u32" || i.name=="v_cvt_f32_i32" ||
                    i.name=="v_cvt_f16_f32" ||
                    i.name=="v_mul_f32" || i.name=="v_add_f32" || i.name=="v_fma_f32" || i.name=="v_bfm_b32" ||
                    i.name=="v_bcnt_u32_b32")) {
            const bool flat=i.name=="v_lshl_add_u32" && alu.operand32(i,i.src[0])==wave_number &&
                            constant32(i,i.src[1])==(layout.wave32 ? 5u : 6u) &&
                            whole_lane.count(alu.operand32(i,i.src[2]));
            const bool pair=i.name=="v_lshrrev_b64" || i.name=="v_lshlrev_b64";
            const bool accumulator=i.name=="v_mac_f32" || i.name=="v_fmac_f32";
            const auto rule=alu_rules.find(i.name);
            // Both VOP2 literal FMAs read src[0] and src[1]. K is in i.literal.
            const bool literal_fma=i.name=="v_fmamk_f32" || i.name=="v_fmaak_f32";
            if (literal_fma && i.wide) refuse(pc,"mesh literal FMA requires a VOP2 encoding");
            const unsigned sources=accumulator || literal_fma ? 2 :
                rule!=alu_rules.end() ? rule->second.arity :
                i.name=="v_mad_legacy_f32" || i.name=="v_mad_f32" || i.name=="v_mad_u32_u24" || i.name=="v_add3_u32" ? 3 :
                pair || i.name=="v_mul_legacy_f32" || i.name=="v_bfm_b32" || i.name=="v_bcnt_u32_b32" ||
                i.name=="v_pack_b32_f16" ? 2 :
                i.name=="v_trunc_f32" || i.name=="v_fract_f32" || i.name=="v_cos_f32" ||
                i.name.substr(0,15)=="v_cvt_f32_ubyte" ? 1 : 0;
            // v_cvt_f16_f32 keeps the destination's high half, so its single
            // source cannot prove the merged word uniform on its own.
            const auto uniform_alu_source=[&](unsigned r) {
                if (r==106 || r==107 || r==126 || r==127 || r==251 || r==252) return false;
                if (constant32(i,r)) return true;
                const auto it=alu.graphics_registers.find(r==253 ? 128 : r);
                if (it==alu.graphics_registers.end()) return false;
                const auto &v=it->second;
                // The shared ALU consumes the reaching value, so an alternate
                // expression valid only under the active mask cannot prove it.
                return !v.empty() && uniform(v)==v && v!=thread && v!=wave_lane &&
                    !low_lane.count(v) && !whole_lane.count(v) && !low_group.count(v) && !linear_threads.count(v);
            };
            const unsigned pair_src=i.src[1];
            const bool register_pair=pair_src<=104 || (pair_src>=256 && pair_src<511);
            // A narrowed write only proves uniformity for its active lanes.
            // The subsequent select keeps the previous value elsewhere.
            const bool uniform_result=whole_wave_execution() && !branch && sources &&
                i.dst>=256 && i.dst<512 && !i.dpp_control && !i.subword &&
                std::all_of(i.src.begin(),i.src.begin()+sources,uniform_alu_source) &&
                (!accumulator || uniform_alu_source(i.dst)) && (!pair || !register_pair || uniform_alu_source(pair_src+1));
            const auto bits=full_exec && i.dst>=256 && i.dst<512 && !i.dpp_control &&
                !(i.wide && (i.a&0x7800)) && !i.subword && !i.abs && !i.neg && !i.scale &&
                !i.clamp ? root_bits(i) : std::nullopt;
            alu.arithmetic(i,state);
            if (bits) root_values.emplace(alu.read(i.dst),*bits);
            if (flat) linear_threads.insert(alu.read(i.dst));
            // Proofs belong to reaching SSA values. A later VGPR write
            // replaces the value read by readfirstlane.
            if (uniform_result) {
                for (unsigned j=0;j<(pair ? 2u : 1u);++j) {
                    const auto value=alu.read(i.dst+j);
                    if (full_exec) uniform_values.insert(value);
                    else active_uniform[value]={lane_active,value};
                }
            }
            if (!full_exec) {
                partial_writes.insert(i.dst);
                if (pair) partial_writes.insert(i.dst+1);
            }
        } else {
            if (raw==0xbefe0481)
                refuse(pc,"mesh group-index exchange shape or entry state is not covered", "mesh57_group_index");
            // A barrier alone does not identify the count exchange. Its
            // next word compares the candidate wave SGPR against zero.
            if (raw==0xbf8a0000 && code.size()-pc>=8 && (word(code,pc+4)&0xffffff80u)==0xbf008000)
                refuse(pc,"mesh count exchange shape or entry state is not covered");
            if (op.name=="s_barrier" || (op.name.substr(0,3)=="ds_" &&
                    op.name!="ds_swizzle_b32" && op.name!="ds_permute_b32" && op.name!="ds_bpermute_b32"))
                refuse(pc,"mesh group memory outside a proven exchange");
            refuse(pc,"unsupported mesh instruction or EXEC state: "+string(op.name));
        }
        for (unsigned j=0;j<vec_count;++j) {
            if (!before_vec[j].empty() && !before_partial[j] && !value_limits.count(before_vec[j]) &&
                partial_writes.count(vec_dst+j)) {
                auto &value=alu.graphics_registers.at(vec_dst+j);
                auto u=uniform(value);
                const auto bits=alu.graphics_bits(value)&alu.graphics_bits(before_vec[j]);
                value=alu.select(lane_active,value,before_vec[j]);
                alu.record_graphics_bits(value,bits);
                if (!u.empty()) active_uniform[value]={lane_active,u};
                partial_writes.erase(vec_dst+j);
            } else if (skip_narrowing && skip_narrowing->lane==lane_active && exec_skip && !branch &&
                       skip_narrowing->skip==exec_skip->start &&
                       !before_vec[j].empty() && before_partial[j] && !value_limits.count(before_vec[j]) &&
                       alu.graphics_registers.at(vec_dst+j)!=before_vec[j] &&
                       [&] {
                           const auto merged=skip_narrowing->merged.find(vec_dst+j);
                           if (merged!=skip_narrowing->merged.end() && merged->second==before_vec[j]) return true;
                           const auto at=skip_narrowing->regs.find(vec_dst+j);
                           return at!=skip_narrowing->regs.end() && at->second==before_vec[j];
                       }()) {
                // The old value is exact for the guard's lanes, so the merge is too; it stays partial
                // against full EXEC.
                auto &value=alu.graphics_registers.at(vec_dst+j);
                auto u=uniform(value);
                const auto bits=alu.graphics_bits(value)&alu.graphics_bits(before_vec[j]);
                value=alu.select(lane_active,value,before_vec[j]);
                alu.record_graphics_bits(value,bits);
                if (!u.empty()) active_uniform[value]={lane_active,u};
                skip_narrowing->merged[vec_dst+j]=value;
            }
        }
        // A skip opened under the narrowed mask ends the straight-line region; its close is not a merge.
        if (iname=="s_cbranch_execz") skip_narrowing.reset();
        // A CMPX narrowing the open skip's guard starts a region the restore above can close.
        if (iname.rfind("v_cmpx",0)==0 && exec_skip && !branch && lane_at_start==exec_skip->guard &&
            lane_active!=lane_at_start) {
            const auto parent=mask_parent.find(lane_active);
            if (parent!=mask_parent.end() && parent->second==lane_at_start)
                skip_narrowing=SkipNarrowing{exec_skip->start,lane_active,alu.graphics_registers,{}};
        }
        if (result_bound && *result_bound<UINT32_MAX && i.dst<106) {
            auto it=alu.graphics_registers.find(i.dst);
            if (it!=alu.graphics_registers.end() && !it->second.empty()) upper_bound[it->second]=*result_bound;
        }
        if (i.dst<106 && i.enc!=Encoding::Smem) remember_scalar(i.dst);
        if (i.name=="v_mov_b32" && i.src[0]<106) remember_scalar(i.src[0]);
        if (uniform_inputs) {
            // Only values this instruction produced: an unchanged register keeps its own provenance.
            for (unsigned j=0;j<scalar_count && j<16;++j)
                if (auto it=alu.graphics_registers.find(uniform_dst+j); it!=alu.graphics_registers.end() &&
                    !it->second.empty() && it->second!=before_scalar[j]) {
                    group_uniform.insert(it->second);
                    if (table_format_load) uniform_values.insert(it->second);
                }
            if (i.enc==Encoding::Smem) uniform_descriptor_defs.insert(pc);
            if (auto it=alu.graphics_registers.find(128); it!=alu.graphics_registers.end() &&
                !it->second.empty() && it->second!=before_scalar[16]) group_uniform.insert(it->second);
        }
        // s_cselect_b32 d, 0, x (or d, x, 0) is 0 or x; s_min_u32 is at most either source.
        if ((iname=="s_cselect_b32" || iname=="s_min_u32") && i.dst<106) {
            const bool zero_select=iname=="s_min_u32" || constant32(i,i.src[0])==0u || constant32(i,i.src[1])==0u;
            auto it=alu.graphics_registers.find(i.dst);
            if (zero_select && it!=alu.graphics_registers.end() && !it->second.empty())
                for (const auto &x : bound_operands) if (!x.empty() && x!=it->second) at_most[it->second].insert(x);
        }
        if ((i.enc==Encoding::Mubuf || i.enc==Encoding::Image) &&
            (iname.find("store")!=string::npos || iname.find("atomic")!=string::npos)) memory_stored=true;
        if (i.dst==261 || (i.enc==Encoding::Mubuf && i.dst==5) ||
            (table_format_load && i.dst<5 && i.dst+format_width>5)) exchanged_group.clear();
        last_name=iname; last_end=i.next;
        pc=i.next;
    }
    refuse(pc,"unterminated mesh shader");
}
