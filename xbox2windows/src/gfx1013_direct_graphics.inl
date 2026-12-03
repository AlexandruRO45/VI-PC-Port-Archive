// Graphics stages share decoded operands, scalar provenance,
// vector arithmetic, memory operations and binary resource declarations with CS.
// Signature rows describe how native exports meet the desktop rasterizer.
struct GraphicsStage {
    const GuestShaderStage &stage;
    DirectCompute &alu;
    bool pixel;
    std::map<unsigned, unsigned> exported;
    unsigned pc = 0;

    struct Interpolation {
        unsigned attribute, channel, source, mode;
        bool half = false;
    };
    std::map<unsigned, Interpolation> partial;
    std::set<unsigned> overwritten_inputs;
    std::map<unsigned, string> branch_inputs;
    // SPI_PS_INPUT_ADDR order and DXIL interpolation modes, following
    // victory-shader (9376fd6), io.rs and emit/lower.rs::barycentric.
    static constexpr unsigned bary_modes[] = {6, 2, 3, 0, 7, 4, 5};
    const string &incoming_input(unsigned reg) {
        auto [it, new_value] = branch_inputs.try_emplace(reg);
        if (!new_value || reg < 256 || reg >= 512)
            return it->second;
        // An input untouched on one predecessor still has its entry value.
        // Its load must dominate every edge of the phi at the join.
        alu.ir.setup.swap(alu.ir.body);
        struct RestoreBody {
            DxilModule &ir;
            ~RestoreBody() { ir.setup.swap(ir.body); }
        } restore{alu.ir};
        try {
            it->second = input(reg);
        } catch (const UnsupportedComputeShader &error) {
            if (error.code)
                throw;
            // A temporary may legitimately be undefined on a dead edge.
            // A subsequent read of this merged register reports the refusal.
        }
        return it->second;
    }
    void interpolate(Word w) {
        unsigned op = (w >> 16) & 3, attr = (w >> 10) & 63, channel = (w >> 8) & 3, src = w & 255,
                 dest = 256 + ((w >> 18) & 255);
        if (!pixel)
            refuse(pc, "interpolation outside pixel stage");
        const auto it = std::find_if(stage.attributes.begin(), stage.attributes.end(),
                                     [&](auto &a) { return a.location == attr && (a.mask & (1u << channel)); });
        if (it == stage.attributes.end() || it->usage != 6 || (it->flags & 0x18))
            refuse(pc, "missing or packed interpolation attribute");
        if (stage.pixel_interpolant_count && attr >= *stage.pixel_interpolant_count)
            refuse(pc, "raw and reflected interpolation inputs disagree");
        unsigned mode = 1;
        if (op == 2) {
            if (src != 2 || !(it->flags & 1))
                refuse(pc, "unsupported provoking vertex or smooth flat fetch");
        } else {
            unsigned base = 0, first = UINT_MAX;
            for (unsigned bit = 0; bit < 7; ++bit)
                if (stage.pixel_input_address & (1u << bit)) {
                    if ((stage.pixel_input_enable & (1u << bit)) && src == base + (op == 1)) {
                        mode = bary_modes[bit];
                        first = base;
                        break;
                    }
                    base += bit == 3 ? 3 : 2;
                }
            if (op > 1 || !mode || first == UINT_MAX || (it->flags & 1) || overwritten_inputs.count(256 + src))
                refuse(pc, "interpolation barycentric source is not an entry register");
            if (op == 0) {
                partial[dest] = {attr, channel, src, mode};
                alu.graphics_registers.erase(dest);
                alu.guarded_ij.erase(dest);
                overwritten_inputs.insert(dest);
                return;
            }
            const auto prev = partial.find(dest);
            if (prev == partial.end() || prev->second.half || prev->second.attribute != attr || prev->second.channel != channel ||
                prev->second.source != first || prev->second.mode != mode)
                refuse(pc, "unmatched interpolation pair");
        }
        partial.erase(dest);
        alu.write(dest, load(generic(true, it->row, channel, mode), channel));
        overwritten_inputs.insert(dest);
    }
    void interpolate_half(const Inst &i) {
        const bool first=i.name=="v_interp_p1ll_f16";
        const unsigned attr=i.src[0]&63, channel=(i.src[0]>>6)&3;
        const unsigned half=i.src[0]>>8, src=i.src[1];
        const auto attribute=std::find_if(stage.attributes.begin(),stage.attributes.end(),[&](const auto &a) {
            return a.location==attr;
        });
        if (attribute==stage.attributes.end() || attribute->usage!=6 || (attribute->flags&0x19)!=0x18 ||
            attribute->second_row<=attribute->row || i.abs || i.neg || i.clamp || i.scale ||
            (i.a&0x3800) || (first && ((i.a&0x4000) || i.src[2])) || src<256 ||
            overwritten_inputs.count(src) || !alu.graphics_predicate.empty())
            refuse(pc,"unsupported packed FP16 interpolation operands");
        unsigned mode=0, base=256;
        for (unsigned bit=0;bit<7;++bit)
            if (stage.pixel_input_address&(1u<<bit)) {
                if ((stage.pixel_input_enable&(1u<<bit)) && src==base+!first) {
                    mode=bary_modes[bit];
                    break;
                }
                base+=bit==3 ? 3 : 2;
            }
        if (!mode) refuse(pc,"packed FP16 interpolation requires entry barycentrics");
        if (first) {
            alu.write(i.dst,{});
            partial[i.dst]={attr,2*channel+half,src,mode,true};
            return;
        }
        const auto p1=partial.find(i.src[2]);
        if (p1==partial.end() || !p1->second.half || p1->second.attribute!=attr ||
            p1->second.channel!=2*channel+half || p1->second.source+1!=src || p1->second.mode!=mode)
            refuse(pc,"unmatched packed FP16 interpolation pair");
        auto signature=[&](unsigned reg) -> const ShaderSemantic& {
            const ShaderSemantic *found=nullptr;
            for (const auto &s:stage.input_signature)
                if (s.row==reg) {
                    if (found || s.system || s.component!=6 ||
                        (s.mask!=1 && s.mask!=3 && s.mask!=7 && s.mask!=15))
                        refuse(pc,"ambiguous packed FP16 input signature");
                    found=&s;
                }
            if (!found) refuse(pc,"missing packed FP16 input signature row");
            return *found;
        };
        const auto &leading=signature(attribute->row);
        unsigned width=0;
        while (leading.mask&(1u<<width)) ++width;
        const unsigned boundary=(width+1)&~1u;
        unsigned component=2*channel+half;
        const auto &s=component<boundary ? leading : signature(attribute->second_row);
        if (component>=boundary) component-=boundary;
        if (!(s.mask&(1u<<component))) refuse(pc,"packed FP16 interpolation selects padding");
        const auto interpolated=load(row(true,s.name,s.index,0,9,s.row,s.mask,mode),component);
        auto value=alu.packed_half_rtz(interpolated);
        const bool upper=(i.a&0x4000)!=0;
        const Word written=upper ? 0xffff0000u : 0xffffu;
        Word keep=0;
        if (const auto previous=alu.graphics_registers.find(i.dst);
            previous!=alu.graphics_registers.end() && !previous->second.empty())
            keep=alu.graphics_bits(previous->second)&~written;
        if (upper) value=alu.ir.binary("shl",value,"16");
        if (keep) value=alu.ir.binary("or",value,
            alu.ir.binary("and",alu.read_storage(i.dst,keep),to_string(keep)));
        alu.record_graphics_bits(value,written|keep);
        partial.erase(p1);
        alu.write(i.dst,value);
    }
    unsigned system(const string &name) {
        if (name == "SV_Position")
            return 3;
        if (name == "SV_VertexID")
            return 1;
        if (name == "SV_InstanceID")
            return 2;
        if (name == "SV_Target")
            return 16;
        if (name.rfind("SV_", 0) == 0)
            refuse(pc, "unsupported graphics system semantic " + name);
        return 0;
    }
    unsigned row(bool input, const string &name, unsigned index, unsigned kind, unsigned component, unsigned reg,
                 unsigned mask, unsigned interpolation) {
        auto &rows = input ? alu.ir.inputs : alu.ir.outputs;
        const bool unpacked = pixel && reg == UINT_MAX && (input ? kind == 28 && mask == 7 : mask == 1);
        if ((reg >= 32 && !unpacked) || !mask || mask > 15)
            refuse(pc, "invalid signature register or component mask");
        unsigned first = 0, width = 0;
        while (!(mask & (1u << first)))
            ++first;
        while (mask & (1u << (first + width)))
            ++width;
        if (mask != ((1u << width) - 1) << first)
            refuse(pc, "noncontiguous signature channels");
        for (unsigned j = 0; j < rows.size(); ++j) {
            const auto &r = rows[j];
            if (r.name == name && r.semantic_index == index) {
                if (r.row != reg || r.first != first || r.width != width || r.interpolation != interpolation ||
                    r.component != component || r.kind != kind)
                    refuse(pc, "inconsistent graphics signature row");
                return j;
            }
            if (reg != UINT_MAX && r.row == reg && mask & (((1u << r.width) - 1) << r.first))
                refuse(pc, "overlapping graphics signature rows");
        }
        rows.push_back({name, index, kind, component, reg, first, width, interpolation});
        return static_cast<unsigned>(rows.size() - 1);
    }
    unsigned generic(bool input, unsigned reg, unsigned channel, unsigned interpolation) {
        const auto &signature = input ? stage.input_signature : stage.output_signature;
        for (const auto &s : signature) {
            if (s.row != reg || !(s.mask & (1u << channel)) || s.system)
                continue;
            unsigned component = s.component == 1 ? 5 : s.component == 2 ? 4 : s.component == 3 ? 9 : 0;
            if (!component)
                refuse(pc, "unknown signature component");
            // A DXIL signature row has one interpolation mode, and integers are
            // constant, so a float packed beside an integer output is constant too.
            const bool flat = !input && std::any_of(signature.begin(), signature.end(), [&](const auto &o) {
                return o.row == s.row && !o.system && o.component != 3;
            });
            return row(input, s.name, s.index, system(s.name), component, s.row, s.mask, flat ? 1 : interpolation);
        }
        refuse(pc, "missing generic graphics signature row");
    }
    string load(unsigned id, unsigned channel) {
        auto &s = alu.ir.inputs.at(id);
        const unsigned col = channel - s.first;
        const bool fp = s.component == 9;
        auto v = alu.ir.invoke(fp ? "float" : "i32", fp ? "loadInput.f32" : "loadInput.i32", 4,
                               {{"i32", to_string(id)}, {"i32", "0"}, {"i8", to_string(col)}, {"i32", "undef"}},
                               "nounwind readnone");
        alu.ir.dependencies[v].set(s.row == UINT_MAX ? 128 : s.row * 4 + channel);
        s.used |= 1u << col;
        return fp ? alu.ir.value("bitcast float " + v + " to i32") : v;
    }
    string input(unsigned reg) {
        if (partial.count(reg))
            refuse(pc, "intermediate interpolation value used outside its pair");
        if (reg < 256)
            refuse(pc, "undefined graphics register " + to_string(reg));
        unsigned vgpr = reg - 256;
        if (pixel) {
            // SPI_PS_INPUT_ADDR allocates enabled inputs consecutively. The
            // pull-model barycentrics consume three VGPRs and line stipple one.
            unsigned first = 0;
            for (unsigned bit = 0; bit < 16; ++bit) {
                if (!(stage.pixel_input_address & (1u << bit)))
                    continue;
                const unsigned width = bit == 3 ? 3 : bit < 7 ? 2 : 1;
                if (vgpr >= first && vgpr < first + width) {
                    if (!(stage.pixel_input_enable & (1u << bit)))
                        break;
                    if (bit < 7 && bary_modes[bit]) {
                        // I/J weight vertices one and two. Distinct guest
                        // pairs may need distinct host system-value elements.
                        const unsigned mode = bary_modes[bit];
                        auto perspective = [](unsigned m) { return m == 2 || m == 3 || m == 6; };
                        unsigned index = 0;
                        for (const auto &r : alu.ir.inputs) {
                            if (r.kind != 28) continue;
                            if (r.interpolation == mode) {
                                index = r.semantic_index;
                                break;
                            }
                            if (perspective(r.interpolation) == perspective(mode))
                                refuse(pc, "two barycentric locations in the same perspective mode");
                            ++index;
                        }
                        alu.ir.features |= 1u << 22;
                        auto id = row(true, "SV_Barycentrics", index, 28, 9, UINT_MAX, 7, mode);
                        return load(id, 1 + vgpr - first);
                    }
                    if (bit == 15) {
                        for (const auto &s : stage.input_signature) {
                            if (s.system != D3D_NAME_POSITION || s.component != 3 || (s.mask & 3) != 3)
                                continue;
                            auto id = row(true,"SV_Position",0,3,9,s.row,s.mask,4);
                            auto coord = [&](unsigned axis) {
                                auto fp = alu.ir.value("bitcast i32 " + load(id,axis) + " to float");
                                return alu.ir.value("fptoui float " + fp + " to i32");
                            };
                            auto x=coord(0), y=coord(1);
                            return alu.ir.binary("or", alu.ir.binary("and",x,"65535"), alu.ir.binary("shl",y,"16"));
                        }
                        refuse(pc,"packed position requires screen XY");
                    }
                    if (bit == 12) {
                        for (const auto &s : stage.input_signature)
                            if (s.system == D3D_NAME_IS_FRONT_FACE && s.mask == 1 && s.component == 1)
                                return load(row(true, "SV_IsFrontFace", 0, 13, 5, s.row, 1, 1), 0);
                        refuse(pc, "front face absent from pixel signature");
                    }
                    if (bit < 8 || bit > 11)
                        break;
                    unsigned channel = bit - 8;
                    for (const auto &signature : stage.input_signature) {
                        if (signature.system != 1 || signature.component != 3 || !(signature.mask & (1u << channel)))
                            continue;
                        if (stage.pixel_input_address & 0x11)
                            refuse(pc, "sample-frequency position input");
                        const bool conservative = std::any_of(stage.output_signature.begin(),
                                                              stage.output_signature.end(), [](const auto &out) {
                                                                  return out.system == D3D_NAME_DEPTH_GREATER_EQUAL ||
                                                                         out.system == D3D_NAME_DEPTH_LESS_EQUAL;
                                                              });
                        return load(
                            row(true, "SV_Position", 0, 3, 9, signature.row, signature.mask, conservative ? 5 : 4),
                            channel);
                    }
                    refuse(pc, "position absent from pixel input signature");
                }
                first += width;
            }
            refuse(pc, "unsupported pixel entry VGPR " + to_string(vgpr));
        }
        if (alu.analysis.result.vertex_fetch)
            for (const auto &a : stage.attributes) {
                if (vgpr < a.location || vgpr - a.location > a.last_component)
                    continue;
                if (a.usage != 6)
                    refuse(pc, "unsupported vertex fetch semantic");
                unsigned channel = vgpr - a.location;
                return load(generic(true, a.row, channel, 0), channel);
            }
        if (vgpr != 0 && vgpr != 3)
            refuse(pc, "unbound vertex VGPR " + to_string(vgpr));
        string name = vgpr ? "SV_InstanceID" : "SV_VertexID";
        unsigned free = 0;
        for (const auto &s : stage.input_signature) {
            if (s.name == name)
                return load(row(true, name, 0, system(name), 5, s.row, 1, 0), 0);
            free = (std::max)(free, s.row + 1);
        }
        for (unsigned id = 0; id < alu.ir.inputs.size(); ++id) {
            const auto &s = alu.ir.inputs[id];
            if (s.name == name && !s.semantic_index && s.kind == system(name))
                return load(id, 0);
            free = (std::max)(free, s.row + 1);
        }
        return load(row(true, name, 0, system(name), 5, free, 1, 0), 0);
    }
    string quad_source(const Inst &i) {
        const unsigned perm = *i.dpp_control;
        string word = alu.operand32(i, i.src[0]);
        if (perm == 0xe4)
            return word;
        alu.ir.uses_wave = true;
        auto pick = [&](unsigned n) {
            return alu.ir.invoke("i32", "quadReadLaneAt.i32", 122, {{"i32", word}, {"i32", to_string(n)}}, "nounwind");
        };
        if (perm == (perm & 3) * 0x55u)
            return pick(perm & 3);
        if (perm == 0xb1 || perm == 0x4e || perm == 0x1b)
            return alu.ir.invoke("i32", "quadOp.i32", 123,
                                 {{"i32", word},
                                  {"i8", perm == 0xb1   ? "0"
                                         : perm == 0x4e ? "1"
                                                        : "2"}},
                                 "nounwind");
        for (const auto &s : stage.input_signature) {
            if (s.system != D3D_NAME_POSITION || s.component != 3 || (s.mask & 3) != 3)
                continue;
            const bool conservative =
                std::any_of(stage.output_signature.begin(), stage.output_signature.end(), [](const auto &out) {
                    return out.system == D3D_NAME_DEPTH_GREATER_EQUAL || out.system == D3D_NAME_DEPTH_LESS_EQUAL;
                });
            auto id = row(true, "SV_Position", 0, 3, 9, s.row, s.mask, conservative ? 5 : 4);
            auto parity = [&](unsigned channel) {
                auto pos = alu.ir.value("bitcast i32 " + load(id, channel) + " to float");
                auto pixel_coord = alu.ir.invoke("float", "unary.f32", 27, {{"float", pos}}, "nounwind readnone");
                return alu.ir.binary("and", alu.ir.value("fptosi float " + pixel_coord + " to i32"), "1");
            };
            auto x = parity(0), y = parity(1);
            auto lane = alu.ir.binary("or", x, alu.ir.binary("shl", y, "1"));
            std::array<string, 4> picked;
            for (unsigned j = 0; j < 4; ++j) {
                unsigned source = (perm >> (2 * j)) & 3;
                if (picked[source].empty())
                    picked[source] = pick(source);
            }
            auto result = picked[(perm >> 6) & 3];
            for (int j = 2; j >= 0; --j)
                result = alu.select(alu.cmp("eq", lane, to_string(j)), picked[(perm >> (2 * j)) & 3], result);
            return result;
        }
        refuse(i.pc, "general pixel quad permutation requires position XY");
    }
    unsigned output(unsigned target, unsigned &channel) {
        if (pixel && target < 8) {
            // An RTV variant types the target by its format. A signature that says otherwise is not reinterpreted.
            const unsigned asked = stage.target_components[target];
            for (const auto &s : stage.output_signature) {
                if (s.system != D3D_NAME_TARGET || s.index != target)
                    continue;
                if (s.row != target || !(s.mask & (1u << channel)) || !s.component || s.component > 3)
                    refuse(pc, "color export incompatible with pixel signature");
                const unsigned component = s.component == 3 ? 9 : s.component == 2 ? 4 : 5;
                if (asked && asked != component)
                    refuse(pc, "RTV variant format disagrees with the pixel signature of target " + to_string(target));
                return row(false, "SV_Target", target, 16, component, s.row, s.mask, 0);
            }
            if (!stage.output_signature.empty())
                refuse(pc, "color target absent from pixel signature");
            return row(false, "SV_Target", target, 16, asked ? asked : 9, target, 15, 0);
        }
        if (pixel && target == 8) {
            for (const auto &s : stage.output_signature) {
                unsigned kind = 0;
                if (!channel && s.system == D3D_NAME_DEPTH)
                    kind = 17;
                if (!channel && s.system == D3D_NAME_DEPTH_LESS_EQUAL)
                    kind = 18;
                if (!channel && s.system == D3D_NAME_DEPTH_GREATER_EQUAL)
                    kind = 19;
                if (channel == 1 && s.system == D3D_NAME_STENCIL_REF)
                    kind = 20;
                if (channel == 2 && s.system == D3D_NAME_COVERAGE)
                    kind = 14;
                if (!kind)
                    continue;
                if (s.row != UINT_MAX || s.mask != 1 || s.index || s.component != (channel ? 1u : 3u))
                    refuse(pc, "invalid depth, stencil or coverage signature");
                if (kind == 20)
                    alu.ir.features |= 2048;
                return row(false, s.name, 0, kind, channel ? 5 : 9, UINT_MAX, 1, 0);
            }
            refuse(pc, "unmapped depth, stencil or coverage export");
        }
        if (!pixel && target == 12) {
            for (const auto &s : stage.output_signature)
                if (s.system == 1 || s.name == "SV_Position")
                    return row(false, "SV_Position", 0, 3, 9, s.row, s.mask, 4);
            if (!stage.outputs.empty())
                refuse(pc, "missing position register");
            return row(false, "SV_Position", 0, 3, 9, 0, 15, 4);
        }
        if (!pixel && (target == 13 || target == 14)) {
            // With no misc position vector, POS1 and POS2 pack clip distances
            // followed by cull distances, in semantic index/component order.
            std::vector<const ShaderSemantic *> distances;
            for (const auto &s : stage.output_signature) {
                if (s.system == D3D_NAME_RENDER_TARGET_ARRAY_INDEX || s.system == D3D_NAME_VIEWPORT_ARRAY_INDEX ||
                    s.name == "PSIZE")
                    refuse(pc, "ambiguous clip/cull position export");
                if (s.system == D3D_NAME_CLIP_DISTANCE || s.system == D3D_NAME_CULL_DISTANCE)
                    distances.push_back(&s);
            }
            std::sort(distances.begin(), distances.end(), [](const auto *a, const auto *b) {
                return std::pair{a->system, a->index} < std::pair{b->system, b->index};
            });
            unsigned index = (target - 13) * 4 + channel;
            for (const auto *s : distances) {
                if (s->component != 3)
                    refuse(pc, "non-float clip/cull distance");
                for (unsigned c = 0; c < 4; ++c)
                    if (s->mask & (1u << c)) {
                        if (index == 0) {
                            channel = c;
                            return row(false, s->name, s->index, s->system == D3D_NAME_CLIP_DISTANCE ? 6 : 7, 9, s->row,
                                       s->mask, 2);
                        }
                        --index;
                    }
            }
            refuse(pc, "unmapped position export channel");
        }
        if (!pixel && target >= 32)
            for (const auto &a : stage.outputs)
                if (a.location == target - 32 && (!a.mask || (a.mask & (1u << channel)))) {
                    if (a.usage != 6 || (a.flags & 3))
                        refuse(pc, "unsupported packed vertex export");
                    return generic(false, a.row, channel, 2);
                }
        refuse(pc, "unmapped graphics export");
    }
    void emit_export(Word first, Word sources) {
        const unsigned target = (first >> 4) & 63, mask = first & 15;
        const bool compressed = (first & 0x400) != 0;
        if ((first & 0x03ffe000) || (compressed && (!pixel || target >= 8 || (mask != 3 && mask != 12 && mask != 15))) ||
            !exported.emplace(target, mask).second)
            refuse(pc, "unsupported graphics export mask or repeated target");
        if (target == 9 || (!pixel && target == 32 && stage.outputs.empty() &&
                            std::none_of(stage.output_signature.begin(), stage.output_signature.end(),
                                         [](const auto &s) { return !s.system; })))
            return;
        if (!mask)
            refuse(pc, "empty enabled graphics export");
        unsigned signature_mask = 15;
        if (!pixel && target >= 32) {
            // PARAM exports have four hardware lanes, including padding when
            // the logical signature row is narrower. Preserve packed semantics
            // belonging to the same row and let stage linkage check all PS reads.
            unsigned channels = 0;
            for (const auto &a : stage.outputs) {
                if (a.location != target - 32 || a.usage != 6 || (a.flags & 3)) continue;
                unsigned declared = 0;
                for (const auto &s : stage.output_signature)
                    if (s.row == a.row && !s.system) declared |= s.mask;
                if (!declared) refuse(pc, "vertex parameter has no output signature");
                channels |= declared;
            }
            if (channels) signature_mask = channels;
        }
        if (pixel && target < 8)
            alu.analysis.result.pixel_writes[target] = mask;
        for (unsigned c = 0; c < 4; ++c)
            if (mask & signature_mask & (1u << c)) {
                auto bits = alu.read(256 + ((sources >> (8 * (compressed ? c / 2 : c))) & 255));
                unsigned channel = c;
                auto id = output(target, channel);
                auto &s = alu.ir.outputs[id];
                if (s.row == UINT_MAX)
                    channel = 0;
                if (channel < s.first || channel >= s.first + s.width)
                    refuse(pc, "export outside signature");
                const bool fp = s.component == 9;
                if (compressed) {
                    if (!fp) refuse(pc, "packed color export requires floating target");
                    auto half = alu.subword(bits, 4 + (c & 1), false);
                    auto value = alu.ir.invoke("float", "legacyF16ToF32", 131, {{"i32",half}}, "nounwind readnone");
                    bits = alu.ir.value("bitcast float " + value + " to i32");
                }
                auto v = fp ? alu.ir.value("bitcast i32 " + bits + " to float") : bits;
                alu.ir.invoke("void", fp ? "storeOutput.f32" : "storeOutput.i32", 5,
                              {{"i32", to_string(id)},
                               {"i32", "0"},
                               {"i8", to_string(channel - s.first)},
                               {fp ? "float" : "i32", v}},
                              "nounwind");
                s.used |= 1u << (channel - s.first);
                if (s.row == UINT_MAX)
                    continue;
                if (alu.ir.loop_dependencies)
                    alu.ir.output_values[s.row * 4 + channel].push_back(v);
                if (auto d = alu.ir.dependencies.find(v); d != alu.ir.dependencies.end())
                    alu.ir.output_dependencies[s.row * 4 + channel] |= d->second;
            }
    }
};

// Acyclic scalar branches preserve the rasterizer's per-invocation SSA values.
// An SGPR comparison can select a path without introducing a guest EXEC mask.
struct GraphicsBlock {
    size_t begin, end;
    std::vector<unsigned> successors;
    unsigned predecessors = 0;
};
// An EXECZ skip over lane-local ALU with an exact restore has a per-lane
// equivalent. Mark that region before building the scalar CFG so the merge
// is a select on each VGPR, including the old value of inactive lanes.
struct GraphicsMaskRegions {
    std::set<unsigned> saves, complements, restores;
    std::set<unsigned> sample_begins, sample_ends;
    std::set<unsigned> compares, cmpx_starts, unions, intersections, inner_saves, inner_restores;
    std::map<unsigned, std::set<unsigned>> expired;
    std::map<unsigned, unsigned> enclosing_mask;
    std::map<unsigned, unsigned> branch_saves;
    std::map<unsigned, std::pair<unsigned,bool>> lane_branches;
    std::set<unsigned> pixel_readonly_branches;
    std::vector<std::pair<unsigned, unsigned>> pixel_readonly_exec_spans;
    std::multimap<unsigned, unsigned> branch_merges;
    std::set<unsigned> pixel_arms, pixel_cmpx_starts, pixel_cmpx_ends;
    std::multimap<unsigned, std::pair<unsigned, unsigned>> pixel_restore_skips;
    std::set<unsigned> exec_markers, pixel_nonempty_tests;
    bool structured_pixel = false;
    struct MaskCapture { unsigned skip, value; };
    std::map<unsigned, MaskCapture> captures;
    std::set<unsigned> vertex_anchors, local_partitions;
    std::map<unsigned,unsigned> mask_inputs;
    std::map<unsigned,unsigned> inverted_compare;
    std::set<unsigned> vertex_mask_compares, uniform_mask_tests;
    std::set<unsigned> scalar_mask_selects;
    std::map<unsigned,unsigned> then_fallthroughs;
    std::map<unsigned,unsigned> inner_skips;
    std::set<unsigned> pixel_arm_boundaries;
    std::set<unsigned> scalar_tail_merges;
    // One-armed pixel CMPX restores that return EXEC to the coverage saved before s_wqm_b64.
    std::set<unsigned> coverage_restores;
    // One invocation's bit of a 64-bit lane mask combined from compare
    // bits: '~' inverts a, '&', '|' and '-' (a & ~b) combine a and b.
    // Operands name the bit registers (1024 + defining pc).
    struct MaskOp { char kind; unsigned a, b; };
    std::map<unsigned, MaskOp> mask_ops;
    std::set<unsigned> exec_mask_reads;
    struct WqmArm {
        unsigned parent;
        bool save_at_mask, two_arms, move_first;
    };
    std::map<unsigned, WqmArm> wqm_arm_starts;
    std::map<unsigned, unsigned> wqm_arm_joins; // WQM instruction -> narrowing instruction
    std::set<unsigned> wqm_arm_anchors, wqm_arm_moves;
    static unsigned scalar_width(const Inst &i) {
        if (i.enc == Encoding::Smem) return memory_count(i);
        if (i.enc == Encoding::Vopc) return 2;
        if (i.enc == Encoding::Sop1 || i.enc == Encoding::Sop2 || i.enc == Encoding::Sopk)
            return i.name.find("64") == Name::npos ? 1 : 2;
        return i.name == "v_readfirstlane_b32" || i.name == "v_readlane_b32" ? 1 : 0;
    }
    // Track pairs equal to the initial EXEC, on every path. An inner save
    // followed by a restore may preserve the value even across nested skips.
    static bool preserves_exec(const Program &p, size_t begin, size_t end, unsigned parent = 126,
                               bool wave32 = false) {
        using Pairs = std::bitset<128>;
        std::vector<std::optional<Pairs>> incoming(end-begin+1);
        incoming.front().emplace().set(126).set(parent);
        for (size_t j = begin; j < end; ++j) {
            const auto &at = incoming[j-begin];
            if (!at) continue;
            auto known = *at;
            const auto &i = p.code[j];
            const bool was_exec = known[126];
            const bool copy = i.name == (wave32 ? "s_mov_b32" : "s_mov_b64") &&
                i.src[0] < 128 && known[i.src[0]];
            auto clobber = [&](unsigned dst,unsigned count) {
                for (unsigned n = dst; n < dst + count && n < 128; ++n)
                    known.reset(wave32 ? n : n & ~1u);
            };
            clobber(i.dst, scalar_width(i));
            if (auto carry = carry_destination(i)) clobber(*carry,2);
            if (i.name.find("saveexec") != Name::npos) {
                known[126] = false;
                if (i.dst < 106)
                    known[i.dst] = was_exec;
            } else if (i.name.find("wrexec") != Name::npos) {
                known[126] = false;
            } else if (copy) known[i.dst] = true;
            auto edge = [&](size_t target) {
                if (target <= j) return false;
                if (target > end) return parent != 126;
                auto &destination = incoming[target-begin];
                if (destination) *destination &= known;
                else destination = known;
                return true;
            };
            if (i.name == "s_endpgm") continue;
            if (i.branch() && !edge(p.at.at(i.target()))) return false;
            if ((!i.branch() || i.op != 2) && !edge(j+1)) return false;
        }
        return incoming.back() && (*incoming.back())[126] && (*incoming.back())[parent];
    }
    using BranchEntries = std::multimap<unsigned, unsigned>;
    // Find a dominating copy that establishes the relation on all paths,
    // including paths that bypass the region without writing its save slot.
    static std::optional<unsigned> exec_anchor(const Program &p, const BranchEntries &entries,
                                               size_t point, unsigned parent, bool wave32) {
        const auto &code = p.code;
        for (size_t j = point; j;) {
            const auto &i = code[--j];
            if (i.name != (wave32 ? "s_mov_b32" : "s_mov_b64") ||
                !((i.dst == parent && i.src[0] == 126) || (i.dst == 126 && i.src[0] == parent))) continue;
            bool dominates = true;
            for (auto it = entries.upper_bound(i.pc); it != entries.end() && it->first <= code[point].pc; ++it)
                if (it->second < i.pc || it->second >= it->first) {
                    dominates = false;
                    break;
                }
            if (dominates && preserves_exec(p,j+1,point,parent,wave32)) return i.pc;
        }
        return std::nullopt;
    }
    bool outer_restore_skip(unsigned src, unsigned restore, unsigned parent) const {
        auto [first,last] = pixel_restore_skips.equal_range(restore);
        return std::any_of(first,last,[&](const auto &edge) {
            return edge.second == std::pair{src,parent};
        });
    }
    bool pixel_restore_edge(const Program &p, const BranchEntries &entries, unsigned src,
                            unsigned restore, unsigned parent, bool wave32) {
        if (outer_restore_skip(src,restore,parent)) return true;
        const auto &branch = p.code[p.at.at(src)];
        // An EXECZ within a proven lane arm cannot be taken by any
        // invocation that reaches it: the arm already has this lane active.
        const bool nonempty = branch.op == 8 && pixel_arms.count(src);
        if (!nonempty && branch.op != 2 && (branch.op < 4 || branch.op > 7)) return false;
        auto anchor = exec_anchor(p,entries,p.at.at(src),parent,wave32);
        if (!anchor) return false;
        const auto &copy = p.code[p.at.at(*anchor)];
        if (copy.dst == parent) vertex_anchors.insert(*anchor);
        if (nonempty) pixel_nonempty_tests.insert(src);
        return true;
    }
    // Keep the original single-arm CMPX rule independent of the structured
    // pixel analysis. The read-only and WQM passes also handle legacy shapes.
    static bool plain_pixel_cmpx(const Program &p, size_t k, size_t join) {
        const auto &code = p.code;
        return code[join].name == "s_mov_b64" && code[join].dst == 126 &&
            std::none_of(code.begin(),code.begin()+k,[](const Inst &i) {
                return i.branch() || i.name.find("wqm") != Name::npos;
            }) && preserves_exec(p,0,k) &&
            std::all_of(code.begin()+k+2,code.begin()+join,[](const Inst &i) {
                return local_alu(i) || (i.enc == Encoding::Image && i.op == 0) ||
                    (i.enc == Encoding::Smem && i.dst + memory_count(i) <= 106) ||
                    (i.enc == Encoding::Vopc && i.dst == 106 && i.name.substr(0,6) == "v_cmp_") ||
                    i.name == "s_waitcnt" || i.name == "s_nop";
            }) && std::all_of(code.begin()+join+1,code.end(),[](const Inst &i) {
                return local_alu(i) || (i.enc == Encoding::Export && ((i.a >> 4) & 63) < 8) ||
                    i.name == "s_waitcnt" || i.name == "s_endpgm";
            });
    }
    static bool local_alu(const Inst &i) {
        return (i.enc == Encoding::Vop1 || i.enc == Encoding::Vop2 || i.enc == Encoding::Vop3) &&
            i.dst >= 256 && !i.dpp_control && i.name.find("lane") == Name::npos &&
            i.name.find("mbcnt") == Name::npos && i.name.find("_co_") == Name::npos;
    }
    // Scalar work that runs once per wave whatever EXEC holds: a scalar load
    // (the decoder admits only loads) or SALU on ordinary SGPRs and constants.
    // Nothing reads or writes EXEC, VCC, M0 or the PC, or indexes registers.
    // A call, fork or join writes the PC and stays out.
    static bool wave_scalar(const Inst &i) {
        if (i.enc == Encoding::Smem) return i.dst + memory_count(i) <= 106;
        if (i.enc != Encoding::Sop1 && i.enc != Encoding::Sop2 && i.enc != Encoding::Sopk && i.enc != Encoding::Sopc)
            return false;
        for (const char *special : {"exec", "movrel", "pc", "reg", "wqm", "rfe", "loop", "vskip", "waitcnt",
                                    "call", "branch", "fork", "join"})
            if (i.name.find(special) != Name::npos) return false;
        const bool wide = i.name.find("64") != Name::npos;
        auto data = [wide](unsigned r) {
            return (r <= 105 && !(wide && r == 105)) || (r >= 128 && r <= 248) || r == 255;
        };
        const unsigned width = scalar_width(i);
        return (i.enc == Encoding::Sopc || (width && i.dst + width <= 106)) &&
            (i.enc == Encoding::Sopk || (data(i.src[0]) && (i.enc == Encoding::Sop1 || data(i.src[1]))));
    }
    static void skip_proven(Inst &skip) {
        skip.enc = Encoding::Sopp;
        skip.op = 0;
        skip.name = "s_nop"; // VGPR writes use the corresponding lane predicate.
    }
    // Both arms start with disjoint subsets of WQM and end at entry coverage.
    // Flatten the two EXECZ shortcuts so implicit samples still see all four
    // coordinate values. Select the old VGPR bits for lanes outside each EXEC.
    void pixel_wqm_arms(Program &p, const std::multimap<unsigned, unsigned> &entries) {
        auto &code = p.code;
        auto pair = [](unsigned reg) { return reg <= 104 && !(reg & 1); };
        auto save_exec = [&](const Inst &op) {
            return op.name == "s_mov_b64" && op.src[0] == 126 && pair(op.dst);
        };
        auto clobbers_pair = [](const Inst &op, unsigned reg) {
            const auto width = scalar_width(op);
            const auto carry = carry_destination(op);
            return (width && op.dst < reg + 2 && reg < op.dst + width) ||
                   (carry && *carry < reg + 2 && reg < *carry + 2);
        };
        auto sample = [](const Inst &op, const State &state) {
            if (op.enc != Encoding::Image || (op.op != 0x20 && op.op != 0x27)) return false;
            const auto &texture = state[((op.b >> 16) & 31) * 4];
            const auto &sampler = state[((op.b >> 21) & 31) * 4];
            return texture.type == Symbol::Type::descriptor && texture.value < 16 &&
                   sampler.type == Symbol::Type::constant;
        };
        auto scalar_load = [](const Inst &op, const State &state) {
            // Speculative reads may only use fixed offsets in the regular
            // table and buffer bindings that the emitter validates.
            if (op.enc != Encoding::Smem || (op.b >> 25) != 125 || (op.b & 0x100003)) return false;
            const auto &base = state[op.src[0]];
            if (base.value >= 16) return false;
            if (op.op <= 4) return base.type == Symbol::Type::table;
            return op.op >= 8 && op.op <= 12 && base.type == Symbol::Type::descriptor;
        };
        for (size_t k = 1; k + 1 < code.size(); ++k) {
            const auto &save = code[k - 1], &cmp = code[k];
            auto &skip = code[k + 1];
            if (!save_exec(save) || cmp.enc != Encoding::Vopc || cmp.dst != 126 ||
                cmp.name.substr(0, 7) != "v_cmpx_" || cmp.name.find("class") != Name::npos ||
                cmp.subword || cmp.scale || cmp.clamp || cmp.abs || cmp.neg || cmp.dpp_control ||
                !skip.branch() || skip.op != 8 || skip.target() <= skip.next) continue;
            const size_t middle = p.at.at(skip.target());
            if (middle + 1 >= code.size()) continue;
            const auto &inverse = code[middle];
            auto &skip_else = code[middle + 1];
            if (inverse.name != "s_andn2_b64" || inverse.dst != 126 || inverse.src[0] != save.dst ||
                inverse.src[1] != 126 || !skip_else.branch() || skip_else.op != 8 ||
                skip_else.target() <= skip_else.next) continue;
            const size_t end = p.at.at(skip_else.target());
            const auto &restore = code[end];
            const unsigned coverage = restore.src[0];
            if (restore.name != "s_mov_b64" || restore.dst != 126 || !pair(coverage) || coverage == save.dst)
                continue;
            if (!std::all_of(code.begin() + end + 1, code.end(), [](const Inst &op) {
                return (local_alu(op) && !op.dpp8_selectors) || op.name == "s_waitcnt" || op.name == "s_endpgm" ||
                       (op.enc == Encoding::Export && ((op.a >> 4) & 63) < 8);
            })) continue;

            // The entry save must dominate both arms. Every later EXEC write
            // is either one of the partition instructions or a local sample window.
            bool wqm = false, prefix_ok = true;
            for (size_t j = 0; prefix_ok && j < k - 1; ++j) {
                const auto &op = code[j];
                if (!wqm && save_exec(op) && op.dst == coverage && j + 1 < k - 1 &&
                    code[j + 1].name == "s_wqm_b64" && code[j + 1].dst == 126 && code[j + 1].src[0] == 126) {
                    wqm = true;
                    ++j;
                    continue;
                }
                prefix_ok = !op.branch() && !clobbers_pair(op, 126) &&
                    op.name.find("saveexec") == Name::npos && op.name.find("wrexec") == Name::npos &&
                    (!wqm || !clobbers_pair(op, coverage));
            }
            if (!wqm || !prefix_ok) continue;

            std::set<unsigned> first_writes{128}, second_writes{128}, sample_saves, sample_restores;
            auto recognize_arm = [&](size_t begin, size_t limit, bool second_arm, std::set<unsigned> &writes) {
                unsigned saved = UINT_MAX;
                for (size_t j = begin; j < limit; ++j) {
                    const auto &op = code[j];
                    if (clobbers_pair(op, coverage) || (!second_arm && clobbers_pair(op, save.dst)) ||
                        carry_destination(op))
                        return false;
                    if (op.branch()) {
                        if (!second_arm || saved != UINT_MAX || (op.op != 2 && op.op != 4 && op.op != 5) ||
                            op.target() <= op.pc || op.target() >= code[limit].pc) return false;
                        continue;
                    }
                    if (saved != UINT_MAX) {
                        if (entries.count(op.pc)) return false;
                        if (op.name == "s_or_saveexec_b64" && op.src[0] == saved && pair(op.dst)) {
                            saved = UINT_MAX;
                            sample_restores.insert(op.pc);
                        } else if (sample(op, p.before[j]) || op.name == "s_waitcnt" || op.name == "s_clause" ||
                                   op.name == "s_nop") continue;
                        else return false;
                    } else if (op.name == "s_and_saveexec_b64" && op.src[0] == coverage && pair(op.dst)) {
                        saved = op.dst;
                        sample_saves.insert(op.pc);
                    } else if ((local_alu(op) && !op.dpp8_selectors) || op.enc == Encoding::Mix || op.name == "s_waitcnt" ||
                               op.name == "s_clause" || op.name == "s_nop" ||
                               (op.enc == Encoding::Sopc && op.name.substr(0, 6) == "s_cmp_")) {
                        continue;
                    } else if (!(scalar_load(op, p.before[j]) ||
                                 op.name == "s_mov_b32" || op.name == "s_mov_b64" || op.name == "s_movk_i32" ||
                                 op.name == "s_bfm_b32")) return false;

                    const unsigned width = scalar_width(op);
                    if (!width || op.dst + width > 106) return false;
                    for (unsigned r = op.dst; r < op.dst + width; ++r) writes.insert(r);
                }
                return saved == UINT_MAX;
            };
            if (!recognize_arm(k + 2, middle, false, first_writes) ||
                !recognize_arm(middle + 2, end, true, second_writes)) continue;

            cmpx_starts.insert(cmp.pc);
            enclosing_mask.emplace(cmp.pc, save.dst);
            local_partitions.insert(cmp.pc);
            complements.insert(inverse.pc);
            restores.insert(restore.pc);
            inner_saves.insert(sample_saves.begin(), sample_saves.end());
            inner_restores.insert(sample_restores.begin(), sample_restores.end());
            expired[inverse.pc].insert(first_writes.begin(), first_writes.end());
            expired[restore.pc].insert(first_writes.begin(), first_writes.end());
            expired[restore.pc].insert(second_writes.begin(), second_writes.end());
            skip_proven(skip);
            skip_proven(skip_else);
            return;
        }
    }
    // A material flag is tested with a CLASS mask, then the compare bits
    // are complemented before selecting an optional read. All active lanes
    // take exactly one arm. Require a reaching save of the enclosing EXEC,
    // side-effect-free bodies and a join that restores precisely that mask.
    void pixel_class_arms(const Program &p,const std::multimap<unsigned,unsigned> &entries) {
        const auto &code=p.code;
        for (size_t k=0;k+5<code.size();++k) {
            const auto &cmp=code[k], &invert=code[k+1], &narrow=code[k+2], &skip=code[k+3];
            if ((cmp.name!="v_cmp_class_f32" && cmp.name!="v_cmp_class_f16") || cmp.dst>104 || (cmp.dst&1) ||
                invert.name!="s_not_b64" || invert.dst!=cmp.dst || invert.src[0]!=cmp.dst ||
                narrow.name!="s_and_b64" || narrow.dst!=126 || narrow.src[0]!=cmp.dst || narrow.src[1]!=126 ||
                !skip.branch() || skip.op!=8 || skip.target()<=skip.next) continue;
            const size_t middle=p.at.at(skip.target());
            const auto &otherwise=code[middle];
            const auto parent=otherwise.src[0];
            if (otherwise.name!="s_andn2_b64" || otherwise.dst!=126 || parent>104 || (parent&1) ||
                parent==cmp.dst || otherwise.src[1]!=126) continue;
            auto pure=[](const Inst &i) {
                return (local_alu(i) && !carry_destination(i)) || i.name=="s_waitcnt" || i.name=="s_nop" ||
                    (i.enc==Encoding::Mubuf && i.name=="buffer_load_dword");
            };
            size_t end=middle+1;
            while (end<code.size() && pure(code[end])) ++end;
            if (end==code.size() || end==middle+1 || code[end].name!="s_mov_b64" ||
                code[end].dst!=126 || code[end].src[0]!=parent ||
                !std::all_of(code.begin()+k+4,code.begin()+middle,pure)) continue;
            bool external=false;
            for (auto it=entries.upper_bound(cmp.pc);it!=entries.end() && it->first<=code[end].pc;++it)
                if (it->second!=skip.pc) external=true;
            if (external) continue;
            bool saved=false;
            for (size_t j=k;j && !entries.count(code[j].pc);) {
                const auto &prev=code[--j];
                if (prev.name=="s_mov_b64" && ((prev.dst==126 && prev.src[0]==parent) ||
                    (prev.dst==parent && prev.src[0]==126))) {saved=true; break;}
                const auto w=scalar_width(prev);
                if (prev.branch() || prev.name.find("exec")!=Name::npos || carry_destination(prev) ||
                    (w && ((prev.dst<parent+2 && parent<prev.dst+w) || prev.dst+w>126))) break;
            }
            if (!saved) continue;
            inverted_compare[invert.pc]=1024+cmp.pc;
            mask_inputs[narrow.pc]=1024+invert.pc;
            const unsigned predicate=1024+narrow.pc;
            branch_saves[narrow.pc]=predicate;
            lane_branches.emplace(skip.pc,std::make_pair(predicate,false));
            branch_merges.emplace(otherwise.pc,predicate);
            branch_merges.emplace(code[end].pc,predicate);
            then_fallthroughs[code[middle-1].pc]=code[end].pc;
            expired[otherwise.pc].insert(128);
            expired[code[end].pc].insert(128);
        }
    }
    // The pixel SAVEEXEC source may be a lane-mask expression: an "if not"
    // (s_xor_b64 -1 or s_not_b64) of a compare, or AND, OR and ANDN2 of two
    // such masks. Each operand's reaching definition must be a full 64-bit
    // write by a plain v_cmp_* or by another accepted operation. Only the
    // inline -1 sign-extends to all 64 lanes. The bits stand for the guest
    // pairs only under one EXEC, so straight_mask_chain checks the run.
    struct MaskChain {
        std::map<unsigned, MaskOp> ops;
        std::set<unsigned> compares;
        std::set<unsigned> exec_reads;
        size_t first;
    };
    static bool exec_mask_copy(const Inst &i) {
        return i.name == "s_mov_b64" && i.dst <= 104 && !(i.dst & 1) && i.src[0] == 126;
    }
    static bool exec_mask_select(const Inst &i) {
        return i.name == "s_cselect_b64" && i.dst <= 104 && !(i.dst & 1) &&
            i.src[0] == 126 && i.src[1] == 128;
    }
    static bool lane_compare(const Inst &op) {
        return op.enc==Encoding::Vopc && op.name.substr(0,6)=="v_cmp_" && op.name.find("class")==Name::npos &&
            !op.subword && !op.scale && !op.clamp && !op.dpp_control && !op.dpp8_selectors;
    }
    static bool writes_pair(const Inst &op, unsigned reg) {
        const unsigned width=scalar_width(op);
        const auto carry=carry_destination(op);
        return (width && op.dst<reg+2 && reg<op.dst+width) || (carry && *carry<reg+2 && reg<*carry+2) ||
            op.name.rfind("v_div_scale",0)==0; // VOP3B writes an SGPR pair not modelled above.
    }
    static std::optional<unsigned> mask_source(const Program &p, const std::multimap<unsigned,unsigned> &entries,
                                               size_t at, unsigned reg, MaskChain &chain, unsigned depth, bool allow_exec) {
        if (depth>8 || (reg!=106 && (reg>104 || (reg&1)))) return std::nullopt;
        const auto &code=p.code;
        size_t j=at;
        for (;;) {
            if (!j) return std::nullopt;
            const auto &op=code[--j];
            if (writes_pair(op,reg)) break;
            if (op.branch() || entries.count(op.pc)) return std::nullopt;
        }
        const auto &def=code[j];
        if (j<chain.first) chain.first=j;
        if (lane_compare(def) && def.dst==reg) {
            // VCC keeps its own value. The generic compare also records its bit.
            if (reg!=106) chain.compares.insert(def.pc);
            return 1024+def.pc;
        }
        if (reg==106 || def.dst!=reg || scalar_width(def)!=2 || carry_destination(def)) return std::nullopt;
        if (allow_exec && (exec_mask_copy(def) || exec_mask_select(def))) {
            chain.exec_reads.insert(def.pc);
            return 1024+def.pc;
        }
        MaskOp op{};
        if (def.name=="s_not_b64" || (def.name=="s_xor_b64" && (def.src[0]==193)!=(def.src[1]==193))) {
            const unsigned source=def.name=="s_not_b64" || def.src[1]==193 ? def.src[0] : def.src[1];
            const auto a=mask_source(p,entries,j,source,chain,depth+1,false);
            if (!a) return std::nullopt;
            op={'~',*a,0};
        } else if (def.name=="s_and_b64" || def.name=="s_or_b64" || def.name=="s_andn2_b64") {
            const bool allow_exec_operand = allow_exec && def.name == "s_and_b64";
            const auto a=mask_source(p,entries,j,def.src[0],chain,depth+1,allow_exec_operand);
            const auto b=a ? mask_source(p,entries,j,def.src[1],chain,depth+1,allow_exec_operand) : std::nullopt;
            if (!b) return std::nullopt;
            // s_andn2_b64 is S0 & ~S1. The operand order is kept.
            op={def.name=="s_and_b64" ? '&' : def.name=="s_or_b64" ? '|' : '-',*a,*b};
        } else {
            return std::nullopt;
        }
        chain.ops[def.pc]=op;
        return 1024+def.pc;
    }
    // From the earliest definition to the SAVEEXEC: one block, the same EXEC.
    static bool straight_mask_chain(const Program &p, const std::multimap<unsigned,unsigned> &entries,
                                    size_t first, size_t save) {
        for (size_t j=first;j<save;++j) {
            const auto &op=p.code[j];
            if ((j>first && entries.count(op.pc)) || op.branch() || writes_pair(op,126) ||
                op.name.find("exec")!=Name::npos || op.name.find("pc_b64")!=Name::npos || op.name=="s_endpgm")
                return false;
        }
        return true;
    }

    // Recognize the two adjacent instructions of a split WQM restore.
    static bool wqm_move_pair(const Inst &first, const Inst &second, bool wave32) {
        const auto mov = wave32 ? "s_mov_b32" : "s_mov_b64";
        const auto wqm = wave32 ? "s_wqm_b32" : "s_wqm_b64";
        return first.next == second.pc &&
            ((first.name == mov && first.dst == 126 && second.name == wqm &&
              second.dst == 126 && second.src[0] == 126) ||
             (first.name == wqm && first.dst <= (wave32 ? 105u : 104u) &&
              (wave32 || !(first.dst & 1)) && second.name == mov &&
              second.dst == 126 && second.src[0] == first.dst));
    }

    static bool pixel_scalar_load(const Inst &i) {
        return i.enc == Encoding::Smem && (i.op <= 4 || (i.op >= 8 && i.op <= 12)) &&
            i.dst + memory_count(i) <= 106;
    }

    // A forward EXECZ shortcut over read-only work can become a lane-local
    // arm when its scalar outputs are unavailable after the restore. This
    // also keeps helper lanes in the original quad at reconvergence. A CMPX
    // if/else takes the same rules in both arms, split on the compare bit.
    static bool pixel_cmpx(const Inst &i) {
        return i.enc == Encoding::Vopc && i.dst == 126 && i.name.substr(0,7) == "v_cmpx_" &&
            !i.scale && !i.clamp && !i.subword && !i.dpp_control && i.name.find("class") == Name::npos;
    }
    static bool pixel_restore(const Inst &i, unsigned parent) {
        return i.dst == 126 && ((i.name == "s_mov_b64" && i.src[0] == parent) ||
            (i.name == "s_or_b64" && ((i.src[0] == 126 && i.src[1] == parent) ||
                                     (i.src[1] == 126 && i.src[0] == parent))));
    }
    static bool pixel_arm_scalar(const Inst &i) {
        if (i.enc == Encoding::Smem)
            return (i.op <= 4 || (i.op >= 8 && i.op <= 12)) && i.dst + memory_count(i) <= 106;
        if (i.name == "v_readfirstlane_b32") return i.dst <= 105;
        if (i.enc == Encoding::Vopc)
            return i.dst <= 106 && !(i.dst & 1) && i.name.substr(0,6) == "v_cmp_";
        if (i.dst > 105) return false;
        const auto data = [&](unsigned r) { return r <= 105 || r == 253 || constant32(i,r).has_value(); };
        if (i.name == "s_movk_i32") return true;
        if (!data(i.src[0]) || !data(i.src[1])) return false;
        if (i.enc == Encoding::Sopc) return i.op <= 11;
        constexpr Name ops[] = {"s_mov_b32", "s_add_u32", "s_sub_u32", "s_and_b32", "s_or_b32", "s_xor_b32",
                                "s_lshl_b32", "s_lshr_b32", "s_ashr_i32", "s_mul_i32", "s_bfe_u32",
                                "s_bfe_i32", "s_cselect_b32"};
        return std::find(std::begin(ops),std::end(ops),i.name) != std::end(ops);
    }
    static bool pixel_arm_read(const Inst &i) {
        if (i.enc == Encoding::Mubuf)
            return i.name == "buffer_load_dword" || i.name == "buffer_load_format";
        if (i.enc != Encoding::Image) return false;
        switch (i.op) {
        case 0: case 1: case 0x0e: case 0x22: case 0x24: case 0x27: case 0x2f: case 0x47: case 0x4f:
            return true;
        default:
            return false;
        }
    }
    struct PixelInnerMask {
        unsigned pair, mask, anchor;
        unsigned restore = 0;
        std::set<unsigned> writes{128};
    };
    static bool pixel_arm(const Program &p, size_t begin, size_t end, unsigned parent,
                          std::vector<PixelInnerMask> &masks, std::set<unsigned> &writes) {
        // Index the open masks so vector growth cannot invalidate them.
        std::vector<size_t> active;
        const auto &code = p.code;
        for (size_t j = begin; j < end; ++j) {
            const auto &i = code[j];
            if (i.next != code[j+1].pc || i.branch() || i.dpp_control || carry_destination(i)) return false;
            if (!active.empty() && pixel_restore(i,masks[active.back()].pair)) {
                auto &mask = masks[active.back()];
                if (p.at.at(mask.mask) + 1 == j) return false;
                mask.restore = i.pc;
                active.pop_back();
                continue;
            }
            const auto width = scalar_width(i);
            const auto overlaps = [&](unsigned r) { return width && i.dst < r+2 && r < i.dst+width; };
            if (overlaps(parent) || std::any_of(active.begin(),active.end(),[&](size_t n) {
                    return overlaps(masks[n].pair);
                })) return false;
            const bool exec_save = i.dst <= 104 && !(i.dst & 1) && i.src[0] == 126 && i.name == "s_mov_b64" &&
                j+1 < end && pixel_cmpx(code[j+1]);
            const bool saveexec = i.dst <= 104 && !(i.dst & 1) && i.src[0] == 106 && i.name == "s_and_saveexec_b64";
            const auto reads_exec = [](const Inst &op) {
                return std::any_of(op.src.begin(),op.src.end(),[](unsigned r) { return r == 126 || r == 127 || r == 252; });
            };
            const bool scalar = pixel_arm_scalar(i);
            if (exec_save || saveexec || scalar) {
                for (unsigned r = i.dst; r < i.dst + width; ++r) {
                    writes.insert(r);
                    for (size_t n : active) masks[n].writes.insert(r);
                }
            }
            if (exec_save || saveexec) {
                if (exec_save && (reads_exec(code[j+1]) || code[j+1].next != code[j+2].pc)) return false;
                active.push_back(masks.size());
                masks.push_back({i.dst, exec_save ? code[j+1].pc : i.pc, exec_save ? i.pc : UINT_MAX});
                if (exec_save) ++j;
                continue;
            }
            if (reads_exec(i) || !(scalar || local_alu(i) || i.enc == Encoding::Mix || pixel_arm_read(i) ||
                i.name == "s_waitcnt" || i.name == "s_nop" || i.name == "s_clause")) return false;
        }
        return active.empty();
    }
    enum class PixelReadonlyArms { plain_join, cmpx_else, wqm_join };
    void pixel_readonly_arms(Program &p,const std::multimap<unsigned,unsigned> &entries,
                            PixelReadonlyArms mode = PixelReadonlyArms::plain_join, bool wave32 = false) {
        const auto &code=p.code;
        const bool wqm_join_only = mode == PixelReadonlyArms::wqm_join;
        const bool acyclic = std::none_of(entries.begin(), entries.end(), [](const auto &entry) {
            return entry.first <= entry.second;
        });
        const auto mov = wave32 ? "s_mov_b32" : "s_mov_b64";
        const auto wqm = wave32 ? "s_wqm_b32" : "s_wqm_b64";
        const auto and_op = wave32 ? "s_and_b32" : "s_and_b64";
        const auto andn_op = wave32 ? "s_andn2_b32" : "s_andn2_b64";
        const auto save_op = wave32 ? "s_and_saveexec_b32" : "s_and_saveexec_b64";
        const unsigned mask_width = wave32 ? 1 : 2;
        auto sgpr_mask = [&](unsigned r) { return r <= 106 - mask_width && (wave32 || !(r & 1)); };
        for (size_t k=0;k+2<code.size();++k) {
            const auto &mask=code[k];
            const auto &skip=code[k+1];
            if (mask.next!=skip.pc || !skip.branch() || skip.op!=8 || skip.target()<=skip.next ||
                lane_branches.count(skip.pc)) continue;
            // The skip may land on an ELSE arm, EXEC = parent & ~EXEC.
            const size_t middle=p.at.at(skip.target());
            const auto &inverse=code[middle];
            const bool cmpx=pixel_cmpx(mask);
            const bool two_arms=inverse.name==andn_op && inverse.dst==126 && inverse.src[1]==126;
            if (mode == PixelReadonlyArms::cmpx_else && (!cmpx || !two_arms)) continue;
            const Inst *else_skip=nullptr;
            if (two_arms &&
                middle+1<code.size() && code[middle+1].branch() && code[middle+1].op==8 &&
                code[middle+1].target()>code[middle+1].next && !lane_branches.count(code[middle+1].pc))
                else_skip=&code[middle+1];
            const bool direct_else=!wqm_join_only && cmpx && two_arms && !else_skip;
            const size_t join=else_skip ? p.at.at(else_skip->target()) : middle;
            size_t end=join;
            if (direct_else) {
                for (++end; end<code.size() && !pixel_restore(code[end],inverse.src[0]); ++end)
                    if (code[end].branch() || code[end].name=="s_endpgm") break;
                if (end==middle+1) continue;
            } else if (!wqm_join_only && !else_skip) {
                // Scalar work after a one-armed skip runs on both paths.
                while (end<code.size() && (wave_scalar(code[end]) || code[end].name=="s_waitcnt" ||
                       code[end].name=="s_nop" || code[end].name=="s_clause")) ++end;
            }
            if (end==code.size()) continue;
            const auto &restore=code[end];
            const bool move_pair = end+1 < code.size() && wqm_move_pair(restore,code[end+1],wave32);
            const bool move_first = move_pair && restore.name == mov;
            const bool wqm_join = move_pair || (restore.name == wqm && restore.dst == 126);
            if (wqm_join != wqm_join_only) continue;
            // EXEC | parent is the parent too: no arm adds a lane outside it.
            const bool merge_or=!wqm_join && (!else_skip || (cmpx && two_arms)) && restore.name=="s_or_b64" &&
                (restore.src[0]==126)!=(restore.src[1]==126);
            const unsigned parent=!wqm_join && (else_skip || direct_else) ? inverse.src[0] :
                restore.src[merge_or && restore.src[0]==126 ? 1 : 0];
            if (!sgpr_mask(parent)) continue;
            if (wqm_join) {
                if (else_skip && inverse.src[0]!=parent) continue;
            } else if (!pixel_restore(restore,parent) || (restore.name!=mov && !merge_or)) continue;
            const bool save_exec=mask.name==save_op && sgpr_mask(mask.dst) && (wqm_join || mask.dst==parent);
            const bool saved=save_exec && mask.dst==parent;
            const bool split=wqm_join && mask.name==and_op && mask.dst==126 &&
                ((mask.src[0]==126 && mask.src[1]==106) || (mask.src[0]==106 && mask.src[1]==126));
            if ((!cmpx && !save_exec && !split) || (!wqm_join && !cmpx && (end!=join || merge_or))) continue;
            auto clobbers=[&](const Inst &op,unsigned reg) {
                const unsigned width=scalar_width(op);
                return width && op.dst<reg+mask_width && reg<op.dst+width;
            };
            MaskChain chain{{},{},{},k};
            std::optional<unsigned> chain_bit;
            if (save_exec && mask.src[0]!=106) {
                const bool allow_exec = acyclic && !wqm_join && !two_arms;
                if (wave32 || entries.count(mask.pc) || !(chain_bit=mask_source(p,entries,k,mask.src[0],chain,0,allow_exec)) ||
                    !straight_mask_chain(p,entries,chain.first,k)) continue;
            }
            unsigned record_anchor=UINT_MAX;
            // A plain CMPX join can also restore the coverage saved before WQM.
            // Without an ELSE, helpers agree through the THEN arm until that restore.
            bool to_coverage=false;
            if (wqm_join) {
                // No path may bypass the narrowing or enter between the two
                // halves of a restore. Mode changes then dominate the suffix.
                const unsigned last = code[move_pair ? end+1 : end].pc;
                if (std::any_of(entries.begin(), entries.end(), [&](const auto &entry) {
                    const auto [to,from] = entry;
                    return to <= from || (from < mask.pc && to >= mask.pc) ||
                        (to <= last && to >= mask.pc && from != skip.pc &&
                         (!else_skip || from != else_skip->pc));
                })) continue;
                if (!saved) {
                    for (size_t j=k;j && !entries.count(code[j].pc);) {
                        const auto &op=code[--j];
                        if (op.name==mov && op.src[0]==126 && op.dst==parent) {
                            record_anchor=op.pc;
                            break;
                        }
                        if (op.branch() || clobbers(op,parent) || carry_destination(op)) break;
                    }
                    if (record_anchor==UINT_MAX) continue;
                }
            } else if (cmpx) {
                size_t anchor=k;
                while (anchor && !entries.count(code[anchor].pc)) {
                    const auto &op=code[--anchor];
                    if ((op.name=="s_mov_b64" && op.src[0]==126 && op.dst==parent) ||
                        (op.name=="s_mov_b64" && op.src[0]==parent && op.dst==126)) break;
                    if (!else_skip && !merge_or && op.name=="s_wqm_b64" && op.dst==126 && op.src[0]==126 && anchor &&
                        !entries.count(op.pc) &&
                        code[anchor-1].name=="s_mov_b64" && code[anchor-1].dst==parent &&
                        code[anchor-1].src[0]==126) {
                        --anchor;
                        to_coverage=true;
                        break;
                    }
                    if (op.branch() || clobbers(op,126) || clobbers(op,parent) || carry_destination(op) ||
                        op.name.find("exec")!=Name::npos) {
                        anchor=k;
                        break;
                    }
                }
                const auto &op=code[anchor];
                if (op.name!="s_mov_b64" || !((op.src[0]==126 && op.dst==parent) ||
                    (op.src[0]==parent && op.dst==126))) continue;
                // The coverage save keeps its entry tag; the restore proves it when lowered.
                if (op.dst==parent && !to_coverage) record_anchor=op.pc;
            }
            bool closed=true;
            for (auto it=entries.upper_bound(mask.pc);it!=entries.end() && it->first<=restore.pc;++it)
                if (it->second!=skip.pc && !(else_skip && it->second==else_skip->pc && it->first==restore.pc))
                    closed=false;
            if (!closed) continue;
            if (!wqm_join && cmpx && two_arms) {
                std::vector<PixelInnerMask> inner;
                std::set<unsigned> then_writes{128}, else_writes{128};
                if (!pixel_arm(p,k+2,middle,parent,inner,then_writes) ||
                    !pixel_arm(p,middle+(else_skip ? 2 : 1),end,parent,inner,else_writes)) continue;
                const auto predicate=1024+mask.pc;
                if (record_anchor!=UINT_MAX) vertex_anchors.insert(record_anchor);
                branch_saves.emplace(mask.pc,predicate);
                lane_branches.emplace(skip.pc,std::make_pair(predicate,false));
                pixel_readonly_branches.insert(skip.pc);
                branch_merges.emplace(inverse.pc,predicate);
                branch_merges.emplace(restore.pc,predicate);
                if (else_skip) {
                    lane_branches.emplace(else_skip->pc,std::make_pair(predicate,true));
                    pixel_readonly_branches.insert(else_skip->pc);
                } else {
                    then_fallthroughs.emplace(code[middle-1].pc,restore.pc);
                }
                auto expire = [&](unsigned pc,const std::set<unsigned> &regs) {
                    expired[pc].insert(regs.begin(),regs.end());
                    pixel_arm_boundaries.insert(pc);
                };
                expire(inverse.pc,then_writes);
                then_writes.merge(else_writes);
                expire(restore.pc,then_writes);
                for (const auto &nested : inner) {
                    // A lane outside the inner mask skips its reads and carries
                    // the old VGPRs into the restore's phi inputs.
                    const auto bit=1024+nested.mask;
                    if (nested.anchor!=UINT_MAX) vertex_anchors.insert(nested.anchor);
                    branch_saves.emplace(nested.mask,bit);
                    lane_branches.emplace(nested.mask,std::make_pair(bit,false));
                    pixel_readonly_branches.insert(nested.mask);
                    inner_skips.emplace(nested.mask,nested.restore);
                    branch_merges.emplace(nested.restore,bit);
                    // The standalone CMPX recognizer may have claimed a local
                    // pair earlier. Its predicated restore has no role in this CFG.
                    restores.erase(nested.restore);
                    expire(nested.restore,nested.writes);
                    expire(nested.restore,{nested.pair,nested.pair+1});
                }
                pixel_readonly_exec_spans.emplace_back(mask.pc, restore.pc);
                k=end;
                continue;
            }
            std::set<unsigned> dead{128}, then_dead;
            unsigned inner=UINT_MAX, inner_begin=0, inner_else=0;
            for (size_t j=k+2;closed && j<join;++j) {
                if (else_skip && j==middle) {
                    // The THEN arm's scalar results are not available to ELSE lanes.
                    then_dead=dead;
                    ++j;
                    continue;
                }
                const auto &op=code[j];
                if (op.branch() || carry_destination(op) || clobbers(op,parent)) {
                    closed=false;
                    continue;
                }
                if (!wqm_join && op.name=="s_and_saveexec_b64" && j==k+2 && op.src[0]==106 &&
                    op.dst<=104 && !(op.dst&1)) {
                    inner=op.dst;
                    inner_begin=op.pc;
                    dead.insert(inner); dead.insert(inner+1);
                    continue;
                }
                if (inner!=UINT_MAX && op.name=="s_andn2_b64" && op.dst==126 &&
                    op.src[0]==inner && op.src[1]==126) {
                    inner_else=op.pc;
                    inner=UINT_MAX;
                    continue;
                }
                if (inner!=UINT_MAX && clobbers(op,inner)) {
                    closed=false;
                    continue;
                }
                const auto width=scalar_width(op);
                // A readfirstlane stays only if its source is proven wave-uniform when lowered.
                const bool scalar=(wqm_join ? pixel_scalar_load(op) : wave_scalar(op)) ||
                    (op.name=="s_mov_b32" && op.dst<=105 && op.src[0]!=126 && op.src[0]!=127) ||
                    (wqm_join && op.name=="s_add_u32" && op.dst<=105) ||
                    (op.name=="v_readfirstlane_b32" && op.dst<=105 && !op.dpp_control) ||
                    (op.enc==Encoding::Vopc && op.dst<=106 && !op.dpp_control && op.name.substr(0,6)=="v_cmp_");
                closed=(scalar && !inner_begin) || local_alu(op) || op.enc==Encoding::Mix ||
                    (op.enc==Encoding::Image && (op.op==0 || op.op==0x27)) ||
                    op.name=="s_waitcnt" || op.name=="s_nop" || op.name=="s_clause";
                if (scalar)
                    for (unsigned r=op.dst;r<op.dst+width;++r) dead.insert(r);
            }
            // The tail must leave the saved pair intact for the restore.
            for (size_t j=join;closed && j<end;++j)
                closed=!clobbers(code[j],parent);
            if (!closed || inner!=UINT_MAX || (inner_begin && (else_skip || to_coverage || end!=join || merge_or))) continue;
            if (wqm_join) {
                wqm_arm_starts.emplace(mask.pc,WqmArm{parent,saved,else_skip!=nullptr,move_first});
                wqm_arm_joins.emplace(move_first ? code[end+1].pc : restore.pc,mask.pc);
                if (record_anchor!=UINT_MAX) wqm_arm_anchors.insert(record_anchor);
                if (move_pair) wqm_arm_moves.insert(move_first ? restore.pc : code[end+1].pc);
            } else if (record_anchor!=UINT_MAX) vertex_anchors.insert(record_anchor);
            if (to_coverage) coverage_restores.insert(restore.pc);
            if (chain_bit) {
                vertex_mask_compares.insert(chain.compares.begin(),chain.compares.end());
                mask_ops.insert(chain.ops.begin(),chain.ops.end());
                exec_mask_reads.insert(chain.exec_reads.begin(),chain.exec_reads.end());
                mask_inputs.emplace(mask.pc,*chain_bit);
            }
            if (inner_begin) {
                saves.insert(inner_begin);
                complements.insert(inner_else);
                restores.insert(restore.pc);
            }
            const unsigned predicate=1024+mask.pc;
            branch_saves.emplace(mask.pc,predicate);
            lane_branches.emplace(skip.pc,std::make_pair(predicate,false));
            pixel_readonly_branches.insert(skip.pc);
            if (else_skip) {
                // A lane that ran THEN leaves at the ELSE skip; the others run ELSE.
                lane_branches.emplace(else_skip->pc,std::make_pair(predicate,true));
                pixel_readonly_branches.insert(else_skip->pc);
                branch_merges.emplace(code[middle].pc,predicate);
                expired[code[middle].pc].insert(then_dead.begin(),then_dead.end());
            }
            // Scalars the arm wrote are undefined from the join. The tail's own
            // loads and SALU results then stay live past the restore.
            branch_merges.emplace(code[join].pc,predicate);
            expired[code[join].pc].insert(dead.begin(),dead.end());
            if (end!=join) {
                scalar_tail_merges.insert(code[join].pc);
                branch_merges.emplace(restore.pc,predicate);
            }
            if (merge_or) expired[restore.pc].insert(128);
            pixel_readonly_exec_spans.emplace_back(mask.pc, move_pair ? code[end+1].pc : restore.pc);
        }
    }
    void vertex_scalar_tails(const Program &p, const std::multimap<unsigned,unsigned> &entries) {
        const auto &code = p.code;
        for (size_t k=0; k+2<code.size(); ++k) {
            const auto &mask=code[k], &skip=code[k+1];
            if (!skip.branch() || skip.op != 8 || skip.target() <= skip.next || lane_branches.count(skip.pc)) continue;
            const bool cmpx = mask.enc == Encoding::Vopc && mask.dst == 126 && mask.name.substr(0,7) == "v_cmpx_" &&
                !mask.scale && !mask.clamp && !mask.subword && mask.name.find("class") == Name::npos;
            if (!cmpx && !(mask.name == "s_and_b64" && mask.dst == 126 &&
                ((mask.src[0] == 106 && mask.src[1] == 126) || (mask.src[0] == 126 && mask.src[1] == 106)))) continue;
            const size_t join = p.at.at(skip.target());
            const auto &inv = code[join];
            const bool has_else = inv.name == "s_andn2_b64" && inv.dst == 126 && inv.src[1] == 126;
            size_t tail = join + has_else;
            if (has_else) while (tail < code.size() && local_alu(code[tail])) ++tail;
            size_t end = tail;
            while (end < code.size() && (code[end].enc == Encoding::Smem ||
                code[end].name == "s_waitcnt" || code[end].name == "s_nop")) ++end;
            if (end == code.size() || (!has_else && end == tail)) continue;
            const auto &restore = code[end];
            const unsigned parent = restore.src[0];
            if (restore.name != "s_mov_b64" || restore.dst != 126 || parent > 104 || (parent & 1) ||
                (has_else && inv.src[0] != parent)) continue;
            // An earlier restore may dominate across a uniform diamond.
            // Exclude outside entries and prove that both EXEC and the saved
            // pair retain the anchor's value on all paths reaching the mask.
            size_t anchor = k;
            bool anchored = false;
            while (anchor) {
                const auto &a = code[--anchor];
                if (a.name != "s_mov_b64" || !((a.dst == 126 && a.src[0] == parent) ||
                    (a.dst == parent && a.src[0] == 126))) continue;
                auto entry = entries.upper_bound(a.pc);
                for (; entry != entries.end() && entry->first <= mask.pc; ++entry)
                    if (entry->second < a.pc || entry->second >= mask.pc) break;
                anchored = (entry == entries.end() || entry->first > mask.pc) && preserves_exec(p,anchor+1,k,parent);
                break;
            }
            if (!anchored) continue;
            for (auto entry=entries.upper_bound(mask.pc); entry!=entries.end() && entry->first<=restore.pc; ++entry)
                if (entry->second != skip.pc)
                    refuse(entry->first,"branch enters a vertex EXEC scalar-tail region");
            std::set<unsigned> modified{106,107,128};
            for (size_t j=k+2; j<end; ++j) {
                const auto &op=code[j];
                if (has_else && j==join) continue;
                const bool scalar = op.enc == Encoding::Smem || op.enc == Encoding::Sopc ||
                    ((op.enc == Encoding::Sop1 || op.enc == Encoding::Sop2 || op.enc == Encoding::Sopk) && op.dst<106);
                if (op.name.find("exec") != Name::npos || !(local_alu(op) || scalar || op.name=="s_waitcnt" || op.name=="s_nop" ||
                    (op.enc==Encoding::Mubuf && op.name.find("load")!=Name::npos) ||
                    (op.enc==Encoding::Image && (op.op==0 || op.op==1 || op.op==36 || op.op==39))))
                    refuse(op.pc,"unsupported operation inside a vertex EXEC scalar-tail region");
                const unsigned width = scalar_width(op);
                if (width && op.dst < parent+2 && parent < op.dst+width)
                    refuse(op.pc,"vertex scalar-tail region overwrites its saved EXEC");
                if (j<join)
                    for (unsigned r=op.dst; r<op.dst+width && r<128; ++r) modified.insert(r);
            }
            const unsigned condition = 1024 + mask.pc;
            branch_saves.emplace(mask.pc,condition);
            lane_branches.emplace(skip.pc,std::make_pair(condition,false));
            if (code[anchor].dst == parent && !branch_saves.count(code[anchor].pc) && !saves.count(code[anchor].pc))
                vertex_anchors.insert(code[anchor].pc);
            if (has_else) {
                // Only the vector prefix obeys complementary EXEC. The wave
                // runs the scalar tail even when all ELSE lanes are disabled.
                then_fallthroughs.emplace(code[join-1].pc,code[tail].pc);
                branch_merges.emplace(inv.pc,condition);
                expired[inv.pc].insert(modified.begin(),modified.end());
            }
            branch_merges.emplace(code[tail].pc,condition);
            if (tail != end) scalar_tail_merges.insert(code[tail].pc);
            expired[code[tail].pc].insert(modified.begin(),modified.end());
            branch_merges.emplace(restore.pc,condition);
        }
    }
    explicit GraphicsMaskRegions(Program &program, bool wave32, bool vertex) {
        BranchEntries entries;
        for (const auto &i : program.code)
            if (i.branch()) entries.emplace(i.target(), i.pc);
        if (!vertex) pixel_readonly_arms(program,entries,PixelReadonlyArms::wqm_join,wave32);
        auto flattened_op = [&](size_t index, unsigned saved, std::set<unsigned> &writes) {
            const auto &i = program.code[index];
            const auto &state = program.before[index];
            if (i.dpp_control || i.dpp8_selectors || carry_destination(i)) return false;
            if (local_alu(i) || i.name == "s_waitcnt" || i.name == "s_nop" || i.name == "s_clause")
                return true;
            if (vertex) return false;
            if (i.enc == Encoding::Mix)
                return i.name == "v_fma_mix_f32" || i.name == "v_fma_mixlo_f16" || i.name == "v_fma_mixhi_f16";
            if (i.enc == Encoding::Image) {
                // Explicit LOD/gradients and texel loads do not observe the other lanes.
                // Speculation must also use a fixed resource and sampler binding.
                const auto &texture = state[((i.b >> 16) & 31) * 4];
                if (texture.type != Symbol::Type::descriptor || texture.value >= 16) return false;
                if (i.op == 0 || i.op == 1) return true;
                return (i.op == 0x22 || i.op == 0x24 || i.op == 0x27 || i.op == 0x2f) &&
                       state[((i.b >> 21) & 31) * 4].type == Symbol::Type::constant;
            }
            if (i.enc == Encoding::Mubuf) {
                const auto &buffer = state[((i.b >> 16) & 31) * 4];
                return (i.name == "buffer_load_dword" || i.name == "buffer_load_format") &&
                       buffer.type == Symbol::Type::descriptor && buffer.value < 16;
            }
            if (i.enc == Encoding::Vopc && i.dst == 106 && i.name.substr(0,6) == "v_cmp_" &&
                !i.clamp && !i.scale && !i.subword && i.name.find("class") == Name::npos) {
                // Only CNDMASK can consume this invocation bit in the arm.
                writes.insert(106);
                if (!wave32) writes.insert(107);
                return true;
            }
            unsigned width = 1;
            if (i.enc == Encoding::Smem) {
                const auto &buffer = state[i.src[0]];
                // Fixed-offset scalar buffer reads carry a minimum view size
                // in the binding. Their results are numeric, not descriptors.
                if (i.op < 8 || i.op > 12 || (i.b >> 25) != 125 || (i.b & 0x100003) ||
                    buffer.type != Symbol::Type::descriptor || buffer.value >= 16) return false;
                width = memory_count(i);
            } else {
                auto numeric = [&](unsigned src) {
                    if (src >= 106) return constant32(i, src).has_value();
                    const auto type = state[src].type;
                    return type == Symbol::Type::unknown || type == Symbol::Type::constant || type == Symbol::Type::masked;
                };
                const bool sets_scc = i.name == "s_add_u32" || i.name == "s_lshl_b32";
                const bool binary = sets_scc || i.name == "s_cselect_b32";
                if (i.name != "s_movk_i32" && !((binary || i.name == "s_mov_b32") &&
                    numeric(i.src[0]) && (!binary || numeric(i.src[1])))) return false;
                if (sets_scc) writes.insert(128);
            }
            if (i.dst + width > 106) return false;
            if (i.dst < saved + (wave32 ? 1u : 2u) && saved < i.dst + width)
                refuse(i.pc, "masked graphics arm overwrites its saved EXEC");
            for (unsigned r = i.dst; r < i.dst + width; ++r) writes.insert(r);
            return true;
        };
        auto expire_arms = [&](unsigned middle, unsigned end, const std::set<unsigned> &first,
                               const std::set<unsigned> &second) {
            // A skipped wave may never have made these definitions. For VCC
            // only the invocation bit of an active lane was available.
            if (middle != end) expired[middle].insert(first.begin(), first.end());
            expired[end].insert(first.begin(), first.end());
            expired[end].insert(second.begin(), second.end());
        };
        // Only carry SCC into a full numeric mask if its reaching producer
        // compares ordinary scalar operands, with no join or intervening
        // scalar writer. Per-lane predicates cannot establish those 64 bits.
        bool scalar_test = false;
        auto scalar_data = [](unsigned r) { return r <= 105 || (r >= 128 && r <= 248) || r == 255; };
        for (const auto &i : program.code) {
            if (entries.count(i.pc)) scalar_test = false;
            if (i.name == "s_cselect_b64" && scalar_test) scalar_mask_selects.insert(i.pc);
            if (i.enc == Encoding::Sopc)
                scalar_test = (i.name.substr(0,6) == "s_cmp_" || i.name.substr(0,8) == "s_bitcmp") &&
                    scalar_data(i.src[0]) && scalar_data(i.src[1]);
            else if (i.branch() || i.enc == Encoding::Sop1 || i.enc == Encoding::Sop2 || i.enc == Encoding::Sopk)
                scalar_test = false;
        }
        // Follow the selected lane's bit from a compare into an explicit
        // SGPR pair, through VCC intersections, up to its AND_SAVEEXEC.
        // Restrict the chain to one block and the same reaching EXEC.
        if (vertex && !wave32) {
            const auto &code = program.code;
            for (size_t j=0; j<code.size(); ++j) {
                const auto &cmp = code[j];
                if (cmp.enc != Encoding::Vopc || cmp.dst > 104 || (cmp.dst & 1) ||
                    cmp.name.substr(0,6) != "v_cmp_" || cmp.name.find("class") != Name::npos ||
                    cmp.clamp || cmp.scale || cmp.subword) continue;
                unsigned bit = 1024 + cmp.pc;
                std::map<unsigned,unsigned> chain;
                for (size_t k=j+1; k<code.size() && !entries.count(code[k].pc); ++k) {
                    const auto &op = code[k];
                    if (op.name == "s_and_b64" && op.dst == cmp.dst &&
                        op.src[0] == 106 && op.src[1] == cmp.dst) {
                        chain[op.pc] = bit;
                        bit = 1024 + op.pc;
                        continue;
                    }
                    if (op.name == "s_and_saveexec_b64" && op.src[0] == cmp.dst) {
                        vertex_mask_compares.insert(cmp.pc);
                        chain[op.pc] = bit;
                        mask_inputs.insert(chain.begin(),chain.end());
                        break;
                    }
                    const auto width = scalar_width(op);
                    auto clobbers = [&](unsigned r) {return width && op.dst < r+2 && r < op.dst+width;};
                    if (op.branch() || clobbers(126) || clobbers(cmp.dst) || carry_destination(op) ||
                        op.name.find("saveexec") != Name::npos) break;
                }
            }
        }
        // Claim proven CMPX if/else before flattening nested masked arms.
        if (!vertex && !wave32) pixel_readonly_arms(program,entries,PixelReadonlyArms::cmpx_else);
        for (size_t k = 0; k + 2 < program.code.size(); ++k) {
            auto save = program.code[k];
            if (exec_markers.count(save.pc)) continue;
            const auto mov = wave32 ? "s_mov_b32" : "s_mov_b64";
            const auto &narrow = program.code[k + 1];
            const bool split = save.name == mov && save.src[0] == 126 &&
                narrow.name == (wave32 ? "s_and_b32" : "s_and_b64") && narrow.dst == 126 &&
                ((narrow.src[0] == 126 && narrow.src[1] == 106) || (narrow.src[0] == 106 && narrow.src[1] == 126));
            const bool cmpx = !wave32 && save.enc == Encoding::Vopc &&
                save.name.substr(0,7) == "v_cmpx_" && save.dst == 126 && !save.subword && !save.scale &&
                !save.clamp && save.name.find("class") == Name::npos;
            // Input is an individual bit proven by an earlier scalar mask
            // intersection. Its numeric SGPR pair remains inaccessible.
            const bool from_mask = mask_inputs.count(save.pc) && save.dst == 126;
            const bool saved_mask = mask_inputs.count(save.pc) && save.name == "s_and_saveexec_b64";
            bool refilter = false;
            std::optional<unsigned> refilter_anchor;
            if (!vertex && !from_mask && save.name==(wave32 ? "s_and_b32" : "s_and_b64") && save.dst==126 &&
                ((save.src[0]==106 && save.src[1]==126) || (save.src[0]==126 && save.src[1]==106)) &&
                narrow.branch() && narrow.op==8 && narrow.target()>narrow.next) {
                // A material lookup can reuse an earlier saved EXEC across
                // independent arithmetic, including reads of other SGPRs.
                const auto &other=program.code[program.at.at(narrow.target())];
                if ((other.name==mov || (other.name==(wave32 ? "s_andn2_b32" : "s_andn2_b64") && other.src[1]==126)) &&
                    other.dst==126 &&
                    other.src[0]<=(wave32 ? 105u : 104u) && (wave32 || !(other.src[0]&1))) {
                    refilter_anchor = exec_anchor(program,entries,k,other.src[0],wave32);
                    if (refilter_anchor) {
                        save.dst=other.src[0];
                        refilter=true;
                    }
                }
            }
            if (!cmpx && !from_mask && !saved_mask && !split && !refilter && (save.name != (wave32 ? "s_and_saveexec_b32" : "s_and_saveexec_b64") ||
                           save.src[0] != 106)) continue;
            auto &skip = program.code[k + 1 + split];
            if (!skip.branch() || skip.op != 8 || skip.target() <= skip.next || lane_branches.count(skip.pc)) continue;
            const auto join = program.at.at(skip.target());
            const auto &capture = program.code[join];
            const bool captured = cmpx && capture.name == "s_and_b64" && capture.dst <= 104 && !(capture.dst & 1) &&
                ((capture.src[0] == 106 && capture.src[1] == 126) || (capture.src[0] == 126 && capture.src[1] == 106));
            if (!vertex && captured) continue;
            const auto middle = join + captured;
            if (middle >= program.code.size()) continue;
            const auto &inverse = program.code[middle];
            std::optional<unsigned> cmpx_anchor;
            if (cmpx || from_mask) {
                if ((inverse.name != "s_andn2_b64" && inverse.name != mov) || inverse.dst != 126 ||
                    inverse.src[0] > 104 || (inverse.src[0] & 1)) continue;
                save.dst = inverse.src[0];
                // A dominating save or restore with no subsequent writer
                // identifies the exact parent of this CMPX, including nested
                // regions where the currently executing lane is already active.
                bool parent = !vertex && inverse.name == mov && pixel_arms.count(save.pc) &&
                    [&] {
                        auto [first,last] = pixel_restore_skips.equal_range(inverse.pc);
                        return std::any_of(first,last,[&](const auto &edge) {
                            return edge.second.first < save.pc && edge.second.second == save.dst;
                        });
                    }();
                if (!vertex) {
                    cmpx_anchor = exec_anchor(program,entries,k,save.dst,wave32);
                    parent |= cmpx_anchor.has_value();
                }
                for (size_t back = k; vertex && back && !entries.count(program.code[back].pc);) {
                    const auto &prev = program.code[--back];
                    if (prev.name == mov && ((prev.dst == 126 && prev.src[0] == save.dst) ||
                        (prev.dst == save.dst && prev.src[0] == 126))) {
                        parent = true;
                        if (prev.src[0] == 126) vertex_anchors.insert(prev.pc);
                        break;
                    }
                    const unsigned width = scalar_width(prev);
                    auto overlaps = [&](unsigned r) {return width && prev.dst < r+2 && r < prev.dst+width;};
                    if (prev.branch() || overlaps(126) || overlaps(save.dst) || carry_destination(prev) ||
                        prev.name.find("saveexec") != Name::npos) break;
                }
                if (!parent || (captured && capture.dst == save.dst)) continue;
            }
            if (save.dst > (wave32 ? 105u : 104u) || (!wave32 && (save.dst & 1))) continue;
            const bool two_arms = inverse.name == (wave32 ? "s_andn2_b32" : "s_andn2_b64") &&
                inverse.dst == 126 && inverse.src[0] == save.dst && inverse.src[1] == 126;
            if (two_arms && middle + 1 >= program.code.size()) continue;
            auto &else_skip = program.code[two_arms ? middle + 1 : middle];
            if (two_arms && (!else_skip.branch() || else_skip.op != 8 || else_skip.target() <= else_skip.next)) continue;
            const auto end = two_arms ? program.at.at(else_skip.target()) : middle;
            const auto &restore = program.code[end];
            if (restore.name != mov || restore.dst != 126 || restore.src[0] != save.dst) continue;
            if (!vertex && end+1 < program.code.size() && wqm_move_pair(restore,program.code[end+1],wave32))
                continue;
            const auto begin = k + 2 + split;
            // A branched arm guards reads. Scalar definitions made there
            // cannot escape: the guest can execute them if any lane enters.
            // A pixel material selection can load different scalar records on the
            // two sides of SAVEEXEC. The loads are read-only, and each invocation
            // needs only the VGPR values selected by its own bit after reconvergence.
            bool pixel_records = !vertex && two_arms && !cmpx && !from_mask && !saved_mask && !split;
            bool has_scalar_load = false;
            for (size_t j=begin; pixel_records && j<end; ++j) {
                if (j==middle || j==middle+1) continue;
                const auto &v=program.code[j];
                const bool load=v.enc==Encoding::Smem && v.op>=8 && v.dst+memory_count(v)<=106;
                has_scalar_load |= load;
                pixel_records = load || local_alu(v) || v.name=="s_waitcnt" || v.name=="s_nop" || v.name=="s_clause" ||
                    (v.name=="s_add_u32" && v.dst<=105) ||
                    (v.enc==Encoding::Vopc && v.dst<=106 && !(v.dst&1) && v.name.substr(0,6)=="v_cmp_" &&
                     !v.subword && !v.scale && !v.clamp && !v.dpp_control);
            }
            const bool inner_branch = std::any_of(program.code.begin()+begin,program.code.begin()+end,
                [&](const Inst &i) {return i.branch() && (!two_arms || i.pc != else_skip.pc);});
            const auto [restore_first,restore_last] = entries.equal_range(restore.pc);
            const bool shared = !vertex && std::any_of(restore_first,restore_last,[&](const auto &edge) {
                return edge.second < save.pc;
            });
            const bool nested_cmpx = !vertex && std::any_of(program.code.begin()+begin,program.code.begin()+end,
                [](const Inst &i) {return i.enc == Encoding::Vopc && i.dst == 126;});
            const bool pixel_cfg = !vertex && (inner_branch || shared || nested_cmpx ||
                                               (cmpx && pixel_arms.count(save.pc)));
            if (!vertex && cmpx && !pixel_cfg && !plain_pixel_cmpx(program,k,join)) continue;
            const bool branched = pixel_cfg || (pixel_records && has_scalar_load) || cmpx || from_mask ||
                saved_mask || (vertex && inner_branch);
            if (refilter && !branched) continue;
            if (branched) {
                if (cmpx_anchor && program.code[program.at.at(*cmpx_anchor)].dst == save.dst)
                    vertex_anchors.insert(*cmpx_anchor);
                for (auto it = entries.upper_bound(save.pc); it != entries.end() && it->first <= restore.pc; ++it) {
                    const unsigned dst = it->first, src = it->second;
                    if (src == skip.pc || (two_arms && src == else_skip.pc)) continue;
                    const unsigned start = two_arms && src >= else_skip.next ? else_skip.next : skip.next;
                    const unsigned limit = two_arms && src < inverse.pc ? capture.pc : restore.pc;
                    if (pixel_cfg && dst == restore.pc && src < save.pc &&
                        pixel_restore_edge(program,entries,src,restore.pc,save.dst,wave32)) continue;
                    if (src < start || src >= limit || dst < start || dst > limit || dst <= src) {
                        if (pixel_cfg)
                            refuse(dst,cmpx ? "branch enters a CMPX region" :
                                             "branch enters or crosses a masked graphics region");
                        refuse(dst, "branch enters or crosses a masked vertex arm");
                    }
                }
                const std::set<unsigned> implicit_writes = !pixel_cfg && pixel_records && has_scalar_load ?
                    std::set<unsigned>{128} : std::set<unsigned>{106,107,128};
                auto first_writes = implicit_writes, second_writes = implicit_writes;
                for (size_t j=begin; j<end; ++j) {
                    const auto &v=program.code[j];
                    if (two_arms && (j == middle || j == middle+1)) continue;
                    if (pixel_cfg) {
                        pixel_arms.insert(v.pc);
                        if (v.branch() && v.op != 2 && v.target() == v.next)
                            refuse(v.pc,"graphics branch on a wave mask or degenerate masked arm branch");
                    }
                    if ((v.branch() && (v.target() < skip.next || v.target() > restore.pc)) ||
                        v.name == "s_endpgm" || v.enc == Encoding::Export || v.enc == Encoding::Lds ||
                        v.enc == Encoding::Fetch || v.enc == Encoding::FixedFetch ||
                        (v.enc == Encoding::Image && v.op != 0 && v.op != 1 && v.op != 14 &&
                         v.op != 34 && v.op != 36 && v.op != 39 && v.op != 47 && v.op != 71) ||
                        (v.enc == Encoding::Mubuf && v.name.find("load") == Name::npos) ||
                        (pixel_cfg && (v.dpp_control || v.dpp8_selectors || v.enc == Encoding::FixedSetup ||
                                       v.enc == Encoding::QuadCompare || v.name.find("mbcnt") != Name::npos)))
                        refuse(v.pc,pixel_cfg ? "masked pixel arm has an unsupported exit or memory effect" :
                                                "masked vertex arm has an unsupported exit or memory effect");
                    auto &writes = two_arms && j > middle ? second_writes : first_writes;
                    auto record = [&](unsigned dst,unsigned width) {
                        if (width && dst < save.dst + (wave32 ? 1u : 2u) && save.dst < dst + width)
                            // Name the instruction and both ranges: without them the census cannot
                            // tell a real overwrite from a pair that is dead after the restore (#3898).
                            refuse(v.pc,std::string(pixel_cfg ? "masked pixel arm overwrites its saved EXEC: " :
                                                                "masked vertex arm overwrites its saved EXEC: ") +
                                std::string(v.name) + " writes s" + std::to_string(dst) +
                                (width > 1 ? "-" + std::to_string(dst + width - 1) : std::string()) +
                                ", saved EXEC is s" + std::to_string(save.dst) +
                                (wave32 ? "" : "-" + std::to_string(save.dst + 1)));
                        for (unsigned x = dst; x < dst + width && x < 128; ++x) writes.insert(x);
                    };
                    record(v.dst,scalar_width(v));
                    if (auto carry = carry_destination(v)) record(*carry,2);
                    const auto arm_start = two_arms && j > middle ? middle+2 : begin;
                    if (!wave32 && v.name == "s_and_b64" && v.dst <= 104 && v.src[0] == v.dst &&
                        v.src[1] == 126 && j > arm_start) {
                        const auto &cmp = program.code[j-1];
                        auto uniform_source = [](unsigned s) {
                            return s <= 105 || (s >= 128 && s <= 248) || s == 255;
                        };
                        if (cmp.enc == Encoding::Vopc && cmp.dst == v.dst && cmp.name.substr(0,6) == "v_cmp_" &&
                            cmp.name.find("class") == Name::npos && !cmp.subword && !cmp.clamp && !cmp.scale &&
                            uniform_source(cmp.src[0]) && uniform_source(cmp.src[1]) && !entries.count(v.pc) &&
                            preserves_exec(program,arm_start,j-1)) {
                            vertex_mask_compares.insert(cmp.pc);
                            mask_inputs[v.pc] = 1024 + cmp.pc;
                            uniform_mask_tests.insert(v.pc);
                        }
                    }
                }
                if (two_arms && !preserves_exec(program,begin,join,126,wave32))
                    refuse(capture.pc, captured ? "VCC capture requires the reaching CMPX mask on every path" :
                          pixel_cfg ? "pixel ELSE requires its THEN mask on every path" :
                                      "vertex ELSE requires its THEN mask on every path");
                if (captured) {
                    if (!two_arms) refuse(capture.pc,"VCC capture requires a matching ELSE and restore");
                    const unsigned bit = 1024 + capture.pc;
                    captures.emplace(capture.pc, MaskCapture{skip.pc,bit});
                    // Captured pair is numeric poison. A following AND with
                    // VCC may feed another EXEC-only arm through its bit.
                    branch_merges.emplace(capture.pc,1024 + save.pc);
                    if (end+3 < program.code.size() && !second_writes.count(capture.dst) &&
                        !second_writes.count(capture.dst+1)) {
                        const auto &cmp = program.code[end+1], &andv = program.code[end+2], &act = program.code[end+3];
                        if (cmp.enc == Encoding::Vopc && cmp.dst == 106 && andv.name == "s_and_b64" &&
                            andv.dst == capture.dst && andv.src[0] == 106 && andv.src[1] == capture.dst &&
                            act.name == "s_and_b64" && act.dst == 126 && act.src[0] == capture.dst &&
                            act.src[1] == 126 && !entries.count(cmp.pc) && !entries.count(andv.pc) && !entries.count(act.pc)) {
                            mask_inputs[andv.pc] = bit;
                            mask_inputs[act.pc] = 1024 + andv.pc;
                        }
                    }
                }
                // Unique virtual register; no guest write aliases it.
                const unsigned condition = 1024 + save.pc;
                branch_saves.emplace(save.pc,condition);
                lane_branches.emplace(skip.pc,std::make_pair(condition,false));
                if (pixel_cfg) {
                    structured_pixel = true;
                    if (refilter_anchor && program.code[program.at.at(*refilter_anchor)].dst == save.dst)
                        vertex_anchors.insert(*refilter_anchor);
                    exec_markers.insert(restore.pc);
                    if (two_arms) exec_markers.insert(inverse.pc);
                    pixel_restore_skips.emplace(restore.pc,std::pair{two_arms ? else_skip.pc : skip.pc,save.dst});
                }
                if (split) exec_markers.insert(narrow.pc);
                if (two_arms) {
                    branch_merges.emplace(inverse.pc, condition);
                    if (!pixel_cfg && pixel_records && has_scalar_load) {
                        // These two straight-line arms partition exactly the saved
                        // coverage. A lane completing THEN goes straight to the
                        // join. A lane entering ELSE must execute its record load.
                        then_fallthroughs.emplace(program.code[middle-1].pc,restore.pc);
                        skip_proven(else_skip);
                    } else {
                        lane_branches.emplace(else_skip.pc,std::make_pair(condition,true));
                    }
                    expired[inverse.pc].insert(first_writes.begin(),first_writes.end());
                }
                branch_merges.emplace(restore.pc, condition);
                expired[restore.pc].insert(first_writes.begin(),first_writes.end());
                expired[restore.pc].insert(second_writes.begin(),second_writes.end());
                continue; // inner structured regions still need classification
            }
            for (auto it = entries.upper_bound(save.pc); it != entries.end() && it->first <= restore.pc; ++it)
                if (it->second != skip.pc && (!two_arms || it->second != else_skip.pc))
                    refuse(it->first, "branch enters a masked graphics region");
            std::set<unsigned> first_writes, second_writes;
            for (size_t j = begin; j < end; ++j) {
                const auto &body = program.code[j];
                if (two_arms && (j == middle || j == middle + 1)) continue;
                auto &writes = two_arms && j > middle ? second_writes : first_writes;
                if (body.pc != program.code[j - 1].next || body.next != program.code[j + 1].pc ||
                    !(flattened_op(j, save.dst, writes) ||
                      (body.enc == Encoding::Image && body.op == 0x27) ||
                      (!vertex && body.name == "buffer_atomic_add" && !(body.a & 0x2000))))
                    refuse(body.pc, "masked graphics region requires lane-local vector arithmetic");
            }
            expire_arms(inverse.pc, restore.pc, first_writes, second_writes);
            saves.insert(save.pc);
            restores.insert(restore.pc);
            if (split) exec_markers.insert(narrow.pc);
            skip_proven(skip);
            if (two_arms) {
                complements.insert(inverse.pc);
                skip_proven(else_skip);
            }
            k = end;
        }
        // Without EXECZ, CMPX can use an inline predicate for straight-line
        // local work. A shared restore requires the same bypass proof.
        auto &code = program.code;
        for (size_t k = 0; k < code.size(); ++k) {
            const auto &start = code[k];
            auto restore_mask = [wave32](const Inst &i) {
                return i.dst == 126 && ((wave32 && i.name == "s_mov_b32" && i.src[0] <= 105) ||
                    (i.name == "s_mov_b64" && i.src[0] <= 104 && !(i.src[0] & 1)));
            };
            if (!restore_mask(start)) continue;
            size_t end = k + 1;
            bool sampled = false;
            for (; end < code.size(); ++end) {
                const auto &i = code[end];
                if (i.enc == Encoding::Image && (i.op == 0 || (i.op >= 0x20 && i.op <= 0x3f))) sampled = true;
                else if (i.name != "s_waitcnt" && i.name != "s_nop") break;
            }
            if (!sampled || end == code.size() || !restore_mask(code[end]) || code[end].src[0] == start.src[0]) continue;
            auto entry = entries.upper_bound(start.pc);
            if (entry != entries.end() && entry->first <= code[end].pc) continue;
            sample_begins.insert(start.pc);
            sample_ends.insert(code[end].pc);
            k = end;
        }
        for (size_t k = 0; !wave32 && k < code.size(); ++k) {
            const auto &cmp = code[k];
            if (cmp.enc != Encoding::Vopc || cmp.name.substr(0,7) != "v_cmpx_" ||
                cmp.dst != 126 || cmp.scale || cmp.clamp || cmp.subword || branch_saves.count(cmp.pc)) continue;
            std::set<unsigned> first_writes, second_writes;
            auto local = [&](size_t j, std::set<unsigned> &writes) {
                const auto &i = code[j];
                if (!vertex) return flattened_op(j, 126, writes);
                return (local_alu(i) && !i.dpp8_selectors) || (i.enc == Encoding::Vopc && i.dst == 106 &&
                    i.name.substr(0,6) == "v_cmp_" && !i.clamp && !i.scale && !i.subword &&
                    !i.dpp_control && !i.dpp8_selectors && i.name.find("class") == Name::npos) ||
                    (!vertex && (i.name == "s_waitcnt" || i.name == "s_nop" || i.name == "s_clause"));
            };
            size_t mid = k + 1;
            while (mid < code.size() && local(mid, first_writes)) ++mid;
            if (mid == code.size()) continue;
            const auto &inverse = code[mid];
            const bool two_arms=inverse.name=="s_andn2_b64" && inverse.src[1]==126;
            const bool one_arm=!vertex && inverse.name=="s_mov_b64";
            if ((!two_arms && !one_arm) || inverse.dst!=126 || inverse.src[0]>104 || (inverse.src[0]&1)) continue;
            size_t end=mid;
            if (two_arms) {
                ++end;
                while (end < code.size() && local(end, second_writes)) ++end;
            }
            if (end == code.size()) continue;
            const auto &restore = code[end];
            if (restore.name != "s_mov_b64" || restore.dst != 126 || restore.src[0] != inverse.src[0]) continue;
            auto expire_cmpx_arms = [&] {
                if (first_writes.count(inverse.src[0]) || first_writes.count(inverse.src[0]+1) ||
                    second_writes.count(inverse.src[0]) || second_writes.count(inverse.src[0]+1))
                    refuse(cmp.pc, "masked graphics arm overwrites its saved EXEC");
                expire_arms(inverse.pc, restore.pc, first_writes, second_writes);
            };
            const bool nested = !vertex && pixel_arms.count(cmp.pc);
            const auto [first,last] = entries.equal_range(restore.pc);
            const bool shared = !vertex && first != last;
            if ((nested || shared) && cmp.name.find("class") == Name::npos) {
                bool outer_restore = false;
                for (auto entry = entries.upper_bound(cmp.pc); entry != entries.end() && entry->first <= restore.pc; ++entry) {
                    if (entry->first != restore.pc || entry->second >= cmp.pc ||
                        !pixel_restore_edge(program,entries,entry->second,restore.pc,restore.src[0],false))
                        refuse(entry->first,"branch enters a CMPX region");
                    outer_restore |= nested && one_arm &&
                        outer_restore_skip(entry->second,restore.pc,restore.src[0]);
                }
                auto anchor = exec_anchor(program,entries,k,restore.src[0],false);
                if (!anchor && !outer_restore) refuse(cmp.pc,"unproven parent EXEC for a CMPX region");
                if (nested && !pixel_arms.count(code[end-1].pc))
                    refuse(restore.pc,"CMPX region crosses a masked pixel arm");
                if (anchor && code[program.at.at(*anchor)].dst == restore.src[0])
                    vertex_anchors.insert(*anchor);
                structured_pixel = true;
                pixel_cmpx_starts.insert(cmp.pc);
                // Reset the inline predicate on the predecessor. The restore
                // is a plain PHI join and may also have a bypass predecessor.
                pixel_cmpx_ends.insert(code[end-1].pc);
                if (two_arms) {
                    complements.insert(inverse.pc);
                    expired[inverse.pc].insert({106,107,128});
                }
                exec_markers.insert(restore.pc);
                expired[restore.pc].insert({106,107,128});
                expire_cmpx_arms();
                k = end;
                continue;
            }
            auto entry = entries.upper_bound(cmp.pc);
            if (entry != entries.end() && entry->first <= restore.pc)
                refuse(entry->first,"branch enters a CMPX region");
            // A scalar EXEC save can be scheduled before independent vector
            // work. The same save still governs both of the following arms.
            size_t anchor = k;
            while (anchor && (local_alu(code[anchor-1]) || code[anchor-1].name=="s_waitcnt" ||
                              code[anchor-1].name=="s_nop"))
                --anchor;
            bool local_save = false;
            if (anchor) {
                const auto &save = code[anchor-1];
                const auto entrant = entries.upper_bound(save.pc);
                local_save = save.name=="s_mov_b64" && save.src[0]==126 && save.dst==inverse.src[0] &&
                    (entrant==entries.end() || entrant->first>cmp.pc);
                if (local_save) {
                    vertex_anchors.insert(save.pc);
                    local_partitions.insert(cmp.pc);
                }
            }
            if ((vertex || one_arm) && !local_save) continue;
            expire_cmpx_arms();
            cmpx_starts.insert(cmp.pc);
            enclosing_mask.emplace(cmp.pc,inverse.src[0]);
            if (two_arms) complements.insert(inverse.pc);
            restores.insert(restore.pc);
            k = end;
        }
        // A second compare may target an SGPR mask and be ORed with VCC.
        // Each arm is a straight-line region. Conditional SMEM results are
        // usable within their arm only; poison them before lowering its join.
        for (size_t k = 0; k + 4 < program.code.size(); ++k) {
            const auto &cmp = code[k], &combine = code[k+1], &active = code[k+2];
            auto &skip = code[k+3];
            if (wave32 || cmp.enc != Encoding::Vopc || cmp.name.substr(0,6) != "v_cmp_" ||
                cmp.dst > 104 || (cmp.dst & 1) || cmp.subword || cmp.clamp || cmp.scale ||
                combine.name != "s_or_b64" || combine.src[0] != 106 || combine.src[1] != cmp.dst ||
                combine.dst != cmp.dst || active.name != "s_and_b64" || active.dst != 126 ||
                active.src[0] != cmp.dst || active.src[1] != 126 || !skip.branch() || skip.op != 8 ||
                skip.target() <= skip.next) continue;
            const size_t mid = program.at.at(skip.target());
            if (mid + 1 >= code.size()) continue;
            const auto &inverse = code[mid];
            auto &skip_else = code[mid+1];
            if (inverse.name != "s_andn2_b64" || inverse.dst != 126 || inverse.src[0] > 104 ||
                (inverse.src[0] & 1) || inverse.src[1] != 126 || !skip_else.branch() ||
                skip_else.op != 8 || skip_else.target() <= skip_else.next) continue;
            const size_t end = program.at.at(skip_else.target());
            const auto &restore = code[end];
            if (restore.name != "s_mov_b64" || restore.dst != 126 || restore.src[0] != inverse.src[0]) continue;
            for (auto it = entries.upper_bound(cmp.pc); it != entries.end() && it->first <= restore.pc; ++it)
                if (it->second != skip.pc && it->second != skip_else.pc)
                    refuse(it->first, "branch enters a partitioned EXEC region");
            for (auto [begin, limit] : {std::pair{k+4,mid}, std::pair{mid+2,end}}) {
                unsigned saved = UINT_MAX;
                auto &dead = expired[code[limit].pc];
                for (size_t j = begin; j < limit; ++j) {
                    const auto &i = code[j];
                    if (i.next != code[j+1].pc) refuse(i.pc,"noncontiguous EXEC region");
                    if (local_alu(i) || i.name == "s_waitcnt" || i.name == "s_nop" ||
                        (i.enc == Encoding::Image && i.op == 0x27)) continue;
                    unsigned width = 0;
                    if (i.enc == Encoding::Smem) {
                        width = memory_count(i);
                    } else if (i.name == "s_and_saveexec_b64" && saved == UINT_MAX &&
                               i.src[0] <= 104 && !(i.src[0] & 1) && !(i.dst & 1)) {
                        saved = i.dst; inner_saves.insert(i.pc); width = 2;
                    } else if (i.name == "s_or_saveexec_b64" && i.src[0] == saved && !(i.dst & 1)) {
                        saved = UINT_MAX; inner_restores.insert(i.pc); width = 2;
                    } else refuse(i.pc,"unsupported operation inside partitioned EXEC");
                    if (i.dst + width > 106 ||
                        (i.dst < inverse.src[0]+2 && inverse.src[0] < i.dst+width) ||
                        (saved != UINT_MAX && i.enc == Encoding::Smem && i.dst < saved+2 && saved < i.dst+width))
                        refuse(i.pc,"clobbered enclosing EXEC mask");
                    for (unsigned r = i.dst; r < i.dst + width; ++r) dead.insert(r);
                }
                if (saved != UINT_MAX) refuse(code[limit].pc, "unbalanced inner EXEC");
            }
            compares.insert(cmp.pc); unions.insert(combine.pc); intersections.insert(active.pc);
            enclosing_mask.emplace(active.pc,inverse.src[0]);
            complements.insert(inverse.pc); restores.insert(restore.pc);
            skip_proven(skip); skip_proven(skip_else);
            k = end;
        }
        if (vertex && !wave32) vertex_scalar_tails(program,entries);
        if (!vertex && !wave32) {
            pixel_class_arms(program,entries);
            pixel_readonly_arms(program,entries);
            pixel_wqm_arms(program,entries);
        }
        for (const auto &i : program.code) {
            if (!pixel_arms.count(i.pc)) continue;
            const auto width = scalar_width(i);
            const auto carry = carry_destination(i);
            const bool writes_exec = (width && i.dst < 128 && i.dst + width > 126) ||
                (carry && *carry >= 125 && *carry < 128) || i.name.find("saveexec") != Name::npos ||
                i.name.find("wrexec") != Name::npos;
            const bool readonly_join = pixel_arm_boundaries.count(i.pc) && branch_merges.count(i.pc);
            if (writes_exec && !readonly_join && !branch_saves.count(i.pc) && !exec_markers.count(i.pc) &&
                !pixel_cmpx_starts.count(i.pc) && !complements.count(i.pc) &&
                !restores.count(i.pc) && !saves.count(i.pc))
                refuse(i.pc,"unproven EXEC write in a masked pixel arm");
        }
    }
};
// A wave64 pixel CMPX outside every recognised EXEC region is an alpha-test kill when no later
// EXEC write can return its lanes. The lowering discards a failing lane where the compare stands.
// In DXIL that lane stays a helper; the guest lane stops. They agree while nothing later reads
// another lane (derivatives, DPP, LDS, lane and wave operations), stores, reads EXEC as a value
// or writes EXEC other than by narrowing it or restoring a pair saved after the kill. An export
// before the kill has already delivered its lane. Every rule here only accepts or ignores a
// shape; an ignored CMPX or skip keeps its existing refusal.
struct PixelLaneKills {
    std::set<unsigned> kills, uncut;
    // Sample and gather forms whose level of detail comes from the quad's coordinates.
    static bool implicit_lod(const Inst &i) {
        if (i.enc != Encoding::Image || i.op < 0x20) return false;
        if (i.op >= 0x60) return true;
        const unsigned form = i.op & 7; // 0 plain, 1 CL, 5 B, 6 B_CL; 2/3 D, 4 L and 7 LZ are explicit
        return form == 0 || form == 1 || form == 5 || form == 6;
    }
    static bool cmpx(const Inst &i) {
        return i.enc == Encoding::Vopc && i.dst == 126 && i.name.substr(0,7) == "v_cmpx_";
    }
    void find(Program &p, const GraphicsMaskRegions &regions, const std::set<unsigned> &claimed) {
        auto &code = p.code;
        // A loop could carry a killed lane back above its compare.
        if (std::any_of(code.begin(), code.end(), [](const Inst &i) { return i.branch() && i.target() <= i.pc; }))
            return;
        std::multimap<unsigned, unsigned> entries;
        for (const auto &i : code)
            if (i.branch()) entries.emplace(i.target(), i.pc);
        auto entered = [&](unsigned after, unsigned through) {
            auto e = entries.upper_bound(after);
            return e != entries.end() && e->first <= through;
        };
        auto overlaps = [](const Inst &op, unsigned reg) {
            const unsigned width = GraphicsMaskRegions::scalar_width(op);
            const auto carry = carry_destination(op);
            return (width && op.dst < reg + 2 && reg < op.dst + width) || (carry && *carry < reg + 2 && reg < *carry + 2);
        };
        // The pair's only reaching definition is a save of EXEC made after the kill.
        auto saved_after = [&](size_t kill, size_t at, unsigned reg) {
            if (reg > 104 || (reg & 1)) return false;
            for (size_t j = at; j-- > kill + 1;) {
                const auto &op = code[j];
                if (!overlaps(op, reg)) continue;
                if (op.dst != reg || !((op.name == "s_mov_b64" && op.src[0] == 126) || op.name == "s_and_saveexec_b64"))
                    return false;
                for (auto e = entries.upper_bound(op.pc); e != entries.end() && e->first <= code[at].pc; ++e)
                    if (e->second < op.pc) return false;
                return true;
            }
            return false;
        };
        auto lane_local_after = [&](size_t k) {
            for (size_t j = k + 1; j < code.size(); ++j) {
                const auto &op = code[j];
                if (op.branch()) continue; // the CFG refuses a branch it cannot structure
                if (op.dpp_control || op.dpp8_selectors || op.enc == Encoding::Lds || op.enc == Encoding::QuadCompare ||
                    (op.enc == Encoding::Image && op.op >= 0x08 && op.op < 0x20) ||
                    implicit_lod(op) || (op.name.find("lane") != Name::npos && op.name != "v_readfirstlane_b32") ||
                    op.name.find("mbcnt") != Name::npos || op.name.find("wqm") != Name::npos ||
                    op.name.find("quadmask") != Name::npos ||
                    op.name.find("store") != Name::npos || op.name.find("sendmsg") != Name::npos ||
                    op.name.find("barrier") != Name::npos ||
                    (op.name.find("atomic") != Name::npos && op.name != "buffer_atomic_add"))
                    return false;
                const bool reads = std::any_of(op.src.begin(), op.src.end(),
                                               [](unsigned r) { return r == 126 || r == 127 || r == 252; });
                if (!reads && !overlaps(op, 126) && op.name.find("exec") == Name::npos) continue;
                // Narrowing EXEC never returns a lane.
                if (cmpx(op) || op.name == "s_and_saveexec_b64" ||
                    (op.name == "s_and_b64" && op.dst == 126 && (op.src[0] == 126) != (op.src[1] == 126)))
                    continue;
                // A save that only anchors a recognised arm is never read as a number.
                if (op.name == "s_mov_b64" && op.src[0] == 126 && regions.vertex_anchors.count(op.pc)) continue;
                if (op.dst == 126 && (op.name == "s_mov_b64" || (op.name == "s_andn2_b64" && op.src[1] == 126)) &&
                    saved_after(k, j, op.src[0]))
                    continue;
                return false;
            }
            return true;
        };
        auto quiet = [](const Inst &op) {
            return GraphicsMaskRegions::local_alu(op) || op.name == "s_waitcnt" || op.name == "s_nop" ||
                op.name == "s_clause" || (op.enc == Encoding::Smem && op.dst + memory_count(op) <= 106) ||
                (op.enc == Encoding::Vopc && op.dst <= 106 && op.name.substr(0,6) == "v_cmp_" && !op.dpp_control);
        };
        std::vector<size_t> candidates, null_skips;
        const size_t null = code.size() >= 3 ? code.size() - 2 : 0;
        const bool null_block = null && code[null].enc == Encoding::Export && (code[null].a & 0x1fff) == 0x1890 &&
            code[null - 1].name == "s_endpgm" && code.back().name == "s_endpgm";
        for (size_t k = 0; k < code.size(); ++k) {
            const auto &cmp = code[k];
            if (!cmpx(cmp) || cmp.name.find("class") != Name::npos || cmp.subword || cmp.scale || cmp.clamp ||
                cmp.dpp_control || claimed.count(cmp.pc) || regions.cmpx_starts.count(cmp.pc) ||
                regions.branch_saves.count(cmp.pc) || regions.mask_inputs.count(cmp.pc) ||
                std::any_of(code.begin(), code.begin() + k, [](const Inst &i) { return i.enc == Encoding::Export; }) ||
                !lane_local_after(k))
                continue;
            candidates.push_back(k);
            // EXEC at a following EXECZ is the surviving lanes. The guest takes it only when none
            // of its lanes survive, and every DXIL lane that is still covered falls through.
            size_t s = k + 1;
            while (s < code.size() && quiet(code[s])) ++s;
            if (s == code.size() || !code[s].branch() || code[s].op != 8 || code[s].target() <= code[s].next ||
                entered(cmp.pc, code[s].pc))
                continue;
            const size_t target = p.at.at(code[s].target());
            if (null_block && target == null) {
                null_skips.push_back(s);
            } else if (code[target - 1].name != "s_endpgm" && !(code[target - 1].branch() && code[target - 1].op == 2)) {
                GraphicsMaskRegions::skip_proven(code[s]);
            }
        }
        // The EXP_NULL block goes only if every branch to it is such a skip.
        if (!null_skips.empty()) {
            const unsigned output = code[null].pc;
            const auto into = std::count_if(code.begin(), code.end(), [&](const Inst &i) {
                return i.branch() && i.target() == output;
            });
            if (static_cast<size_t>(into) == null_skips.size()) {
                for (auto s : null_skips) GraphicsMaskRegions::skip_proven(code[s]);
                p.at.erase(output);
                p.at.erase(code.back().pc);
                code.resize(null);
            }
        }
        // The discard must lie on every path to the code after it: no remaining branch may cross
        // the compare, and no earlier block may end the program.
        for (auto k : candidates) {
            const unsigned pc = code[k].pc;
            const bool cut = std::none_of(code.begin(), code.end(), [&](const Inst &i) {
                return i.branch() && i.pc < pc && i.target() > pc;
            }) && std::none_of(regions.then_fallthroughs.begin(), regions.then_fallthroughs.end(), [&](const auto &e) {
                return e.first < pc && e.second > pc;
            }) && std::none_of(code.begin(), code.begin() + k, [](const Inst &i) { return i.name == "s_endpgm"; });
            (cut ? kills : uncut).insert(pc);
        }
    }
};
struct PixelLoopExec {
    bool enabled = false;
    unsigned wqm = 0;
    std::set<unsigned> saves, tests, restores;

    void find(const Program &program, unsigned prologue_end) {
        const auto &code = program.code;
        if (std::none_of(code.begin(), code.end(), selects_exec_or_zero))
            return;
        std::multimap<unsigned, unsigned> entries;
        for (const auto &i : code)
            if (i.branch()) entries.emplace(i.target(), i.pc);
        for (size_t k = 0; k < code.size(); ++k) {
            const auto &save = code[k];
            if (save.name != "s_and_saveexec_b64" || save.dst > 104 || (save.dst & 1) ||
                !selected_exec_definition(program.before[k], save.src[0]) || k + 1 == code.size())
                continue;
            const auto &skip = code[k + 1];
            if (!skip.branch() || (skip.op != 8 && skip.op != 4) || skip.target() <= skip.next)
                continue;
            const size_t end = program.at.at(skip.target());
            const auto &restore = code[end];
            if (!GraphicsMaskRegions::pixel_restore(restore, save.dst))
                continue;
            // The only entry after the save is its own skip to the restore.
            auto entry = entries.upper_bound(save.pc);
            if (entry == entries.end() || entry->first != restore.pc || entry->second != skip.pc ||
                (std::next(entry) != entries.end() && std::next(entry)->first == restore.pc))
                continue;
            auto arm = [&](const Inst &i) {
                return !GraphicsMaskRegions::writes_pair(i, save.dst) && !i.dpp8_selectors &&
                    (GraphicsMaskRegions::local_alu(i) || i.name == "s_waitcnt" ||
                     i.name == "s_clause" || i.name == "s_nop");
            };
            if (!std::all_of(code.begin() + k + 2, code.begin() + end, arm))
                continue;
            saves.insert(save.pc);
            tests.insert(skip.pc);
            restores.insert(restore.pc);
        }
        // At the select EXEC must be the raster entry mask, possibly expanded
        // by the entry WQM instruction. The matched gates restore that same mask.
        enabled = std::none_of(code.begin(), code.end(), [&](const Inst &i) {
            if (i.pc < prologue_end && i.name == "s_wqm_b64" && i.dst == 126 && i.src[0] == 126) {
                wqm = i.pc;
                return false;
            }
            if (saves.count(i.pc) || restores.count(i.pc))
                return false;
            return GraphicsMaskRegions::writes_pair(i, 126) ||
                i.name.find("saveexec") != Name::npos || i.name.find("wrexec") != Name::npos;
        });
        if (!enabled) {
            saves.clear();
            tests.clear();
            restores.clear();
        }
    }
};

std::map<unsigned, GraphicsBlock> graphics_blocks(const Program &program, const GraphicsMaskRegions &regions,
                                                 const PixelLoopExec &loop_exec) {
    std::set<unsigned> leaders{0};
    for (auto edge : regions.then_fallthroughs) leaders.insert(edge.second);
    for (auto [pc,target] : regions.inner_skips) {
        leaders.insert(target);
        leaders.insert(program.code[program.at.at(pc)].next);
    }
    for (const auto &i : program.code) {
        if (!i.branch())
            continue;
        if (i.op != 2 && (i.op < 4 || i.op > 7) && !regions.lane_branches.count(i.pc) &&
            !regions.pixel_nonempty_tests.count(i.pc) && !loop_exec.tests.count(i.pc)) {
            const auto k = program.at.at(i.pc);
            if (k && (i.op == 8 || i.op == 9)) {
                const auto &writer = program.code[k - 1];
                if (writer.next == i.pc && writer.dst == 126 &&
                    (writer.name == "s_wqm_b32" || writer.name == "s_wqm_b64"))
                    refuse(i.pc, "WQM branch on a wave mask needs the complete guest vote or a quad-local continuation");
            }
            refuse(i.pc, "graphics branch on a wave mask");
        }
        leaders.insert(i.target());
        if (i.op != 2)
            leaders.insert(i.next);
    }
    std::map<unsigned, GraphicsBlock> blocks;
    for (auto it = leaders.begin(); it != leaders.end(); ++it) {
        const auto next = std::next(it);
        size_t end = next == leaders.end() ? program.code.size() : program.at.at(*next);
        auto &block = blocks.emplace(*it, GraphicsBlock{program.at.at(*it), end}).first->second;
        const auto &last = program.code[end - 1];
        if (auto inner = regions.inner_skips.find(last.pc); inner != regions.inner_skips.end())
            block.successors.push_back(inner->second);
        else if (last.branch())
            block.successors.push_back(last.target());
        if (last.name != "s_endpgm" && (!last.branch() || (last.op != 2 && last.target() != last.next)))
            block.successors.push_back(regions.then_fallthroughs.count(last.pc) ?
                regions.then_fallthroughs.at(last.pc) : last.next);
    }
    for (const auto &[label, block] : blocks)
        for (auto next : block.successors)
            ++blocks.at(next).predecessors;
    return blocks;
}

struct GraphicsEdge {
    unsigned from;
    std::map<unsigned, string> values;
    std::set<unsigned> written;
    std::map<unsigned, GraphicsStage::Interpolation> partial;
    std::map<unsigned, unsigned> exports;
};

struct PixelVccSkip {
    std::set<unsigned> scratch;
    std::optional<unsigned> save, restore;
};

std::optional<PixelVccSkip> pixel_vcc_skip(const Program &program, const Inst &skip,
                                         const std::multiset<unsigned> &branch_targets, bool wave32) {
    // VCCZ may run the body for VCC-clear lanes whenever another lane sets
    // its bit. VCCNZ has no analogous lane projection: a single set bit
    // skips the body for *all* lanes, including the clear ones.
    if (skip.op != 6 || skip.target() <= skip.next || branch_targets.count(skip.target()) != 1)
        return std::nullopt;
    const size_t k = program.at.at(skip.pc), end = program.at.at(skip.target());
    if (!k || branch_targets.count(skip.pc))
        return std::nullopt;
    const auto &producer = program.code[k - 1];
    const bool compare = producer.enc == Encoding::Vopc && producer.dst == 106 &&
        producer.name.substr(0, 6) == "v_cmp_" && !producer.dpp_control && !producer.dpp8_selectors;
    // The WQM emitter already represents a tracked compare pair intersected
    // with EXEC as the current invocation's VCC bit.
    const bool intersection = !wave32 && producer.name == "s_and_b64" && producer.dst == 106 &&
        (producer.src[0] == 126 || producer.src[1] == 126);
    if (!compare && !intersection)
        return std::nullopt;

    PixelVccSkip result;
    size_t begin = k + 1, limit = end;
    const auto &save = program.code[begin];
    if (save.name == (wave32 ? "s_and_saveexec_b32" : "s_and_saveexec_b64")) {
        const auto &restore = program.code[end - 1];
        if (begin + 1 >= end || save.src[0] != 106 || save.dst > (wave32 ? 105u : 104u) ||
            (!wave32 && (save.dst & 1)) ||
            restore.name != (wave32 ? "s_mov_b32" : "s_mov_b64") ||
            restore.dst != 126 || restore.src[0] != save.dst)
            return std::nullopt;
        result.save = save.pc;
        result.restore = restore.pc;
        result.scratch.insert(save.dst);
        if (!wave32) result.scratch.insert(save.dst + 1);
        result.scratch.insert(128); // SCC holds the nonzero result of SAVEEXEC.
        ++begin;
        --limit;
    }
    auto entry = branch_targets.lower_bound(skip.next);
    if (entry != branch_targets.end() && *entry < skip.target())
        return std::nullopt;

    bool guarded_write = false;
    for (size_t j = begin; j < limit; ++j) {
        const auto &op = program.code[j];
        if ((op.name == "s_nop" && op.a >> 16 == 0xbf80) || op.name == "s_waitcnt" || op.name == "s_clause")
            continue;
        if (!result.save && op.name == "s_mov_b32" && op.dst <= 105 &&
            (op.src[0] <= 105 || constant32(op, op.src[0]))) {
            result.scratch.insert(op.dst);
            continue;
        }
        if (!GraphicsMaskRegions::local_alu(op) || op.dpp8_selectors || op.subword || carry_destination(op))
            return std::nullopt;
        if (op.name == "v_cndmask_b32") {
            if (op.src[2] != 106 || op.abs || op.neg || op.scale || op.clamp || (op.wide && (op.a & 0x7800)))
                return std::nullopt;
            if (!result.save && (op.src[0] != op.dst || result.scratch.count(op.dst)))
                return std::nullopt;
            guarded_write = true;
        } else if (alu_rules.count(op.name)) {
            // This table, with local_alu's lane-op exclusion, writes one
            // VGPR. Outside SAVEEXEC its output must be dead at the join.
            if (!result.save) result.scratch.insert(op.dst);
        } else {
            return std::nullopt;
        }
    }
    if (!result.save && !guarded_write)
        return std::nullopt;
    return result;
}

void join_graphics(GraphicsStage &g, std::vector<GraphicsEdge> &edges, const GraphicsMaskRegions &regions,
                   const PixelVccSkip *vcc_skip) {
    auto &alu = g.alu;
    alu.guarded_ij.clear();
    if (edges.size() == 1) {
        auto &edge = edges.front();
        alu.graphics_registers = std::move(edge.values);
        g.overwritten_inputs = std::move(edge.written);
        g.partial = std::move(edge.partial);
        g.exported = std::move(edge.exports);
        return;
    }
    alu.graphics_registers.clear();
    g.partial.clear();
    g.exported = edges.front().exports;
    g.overwritten_inputs.clear();
    for (const auto &edge : edges) {
        if (edge.exports != g.exported)
            refuse(g.pc, "inconsistent graphics exports at branch join");
        g.overwritten_inputs.insert(edge.written.begin(), edge.written.end());
    }
    for (const auto &[reg, part] : edges.front().partial) {
        bool same = std::all_of(edges.begin() + 1, edges.end(), [&](const auto &edge) {
            auto it = edge.partial.find(reg);
            if (it == edge.partial.end())
                return false;
            const auto &v = it->second;
            return v.attribute == part.attribute && v.channel == part.channel && v.source == part.source &&
                   v.mode == part.mode && v.half == part.half;
        });
        if (same)
            g.partial.emplace(reg, part);
    }
    DxilModule::InputMask control_inputs;
    const auto [first_merge,last_merge] = regions.branch_merges.equal_range(g.pc);
    for (auto merge = first_merge; merge != last_merge; ++merge) {
        for (const auto &edge : edges)
            if (auto bit = edge.values.find(merge->second); bit != edge.values.end())
                control_inputs |= alu.ir.dependencies[bit->second];
    }
    if (vcc_skip)
        control_inputs |= alu.ir.dependencies[edges.front().values.at(106)];
    for (unsigned r : g.overwritten_inputs) {
        if (vcc_skip && vcc_skip->scratch.count(r))
            continue;
        if (g.partial.count(r))
            continue;
        string first, incoming;
        bool same = true, defined = true;
        Word bits=~Word{};
        for (const auto &edge : edges) {
            auto it = edge.values.find(r);
            const string absent;
            const auto &value = it != edge.values.end() ? it->second
                                : edge.written.count(r) ? absent
                                                        : g.incoming_input(r);
            if (value.empty()) {
                defined = false;
                break;
            }
            bits &= alu.graphics_bits(value);
            if (incoming.empty())
                first = value;
            else {
                same &= value == first;
                incoming += ", ";
            }
            incoming += "[ " + value + ", %g" + to_string(edge.from) + " ]";
        }
        alu.graphics_registers[r] = !defined ? string{} : same ? first : alu.ir.value("phi i32 " + incoming);
        if (defined && !same) alu.record_graphics_bits(alu.graphics_registers[r],bits);
        if (defined && !same)
            alu.ir.dependencies[alu.graphics_registers[r]] |= control_inputs;
    }
    if (vcc_skip)
        for (unsigned reg : vcc_skip->scratch) alu.write(reg, {});
}

// A loop may consume a VGPR defined on a backedge. Give each requested
// block-entry value a name, then populate its phi once all exits are known.
// Only registers actually read through a block boundary acquire phis.
template <class EmitInstruction>
void emit_graphics_loops(GraphicsStage &g, const Program &program, const std::map<unsigned, GraphicsBlock> &blocks,
                         const GraphicsMaskRegions &regions, const std::set<string> &quad_votes,
                         const PixelLoopExec &loop_exec, const std::map<string, string> &vcc_nonempty,
                         EmitInstruction emit) {
    auto &alu = g.alu;
    auto &ir = alu.ir;
    using Values = std::map<unsigned, string>;
    using Entry = std::pair<unsigned, unsigned>;
    std::map<unsigned, std::vector<unsigned>> preds;
    std::map<unsigned, Values> exits;
    std::map<unsigned, string> body, phis;
    std::set<Entry> requested;
    std::deque<Entry> pending;
    std::vector<std::pair<unsigned,string>> predicates;
    std::map<unsigned,string> lane_conditions;
    std::optional<std::map<unsigned, unsigned>> exports;
    auto initial = alu.graphics_registers;
    auto entry_input = alu.graphics_input;
    std::ostringstream prologue;
    prologue.swap(ir.body);
    ir.loop_dependencies = true;
    auto phi = [&](unsigned block, unsigned reg) {
        Entry key{block, reg};
        if (requested.insert(key).second)
            pending.push_back(key);
        return "%p" + to_string(block) + "r" + to_string(reg);
    };
    for (const auto &[label, block] : blocks)
        for (auto target : block.successors)
            preds[target].push_back(label);
    constexpr auto entry_input_refusal = "looping graphics shader uses an entry input operation after a branch";
    using Vgprs = std::bitset<256>;
    std::map<unsigned, Vgprs> written, reaching;
    struct BarycentricRead { unsigned block, pc, src; };
    std::vector<BarycentricRead> barycentric_reads;
    Vgprs barycentric_sources;
    for (const auto &[label, block] : blocks) {
        g.exported.clear();
        g.partial.clear();
        g.overwritten_inputs.clear();
        alu.graphics_registers.clear();
        alu.graphics_input = [&, label](unsigned r) {
            if (g.partial.count(r))
                refuse(g.pc, "intermediate interpolation value consumed in loop");
            return phi(label, r);
        };
        for (size_t k = block.begin; k < block.end; ++k) {
            const auto &i = program.code[k];
            if (i.branch() || i.name == "s_endpgm")
                continue;
            if (i.enc == Encoding::Export && !block.successors.empty())
                refuse(i.pc, "looping graphics shader exports before its exit block");
            if ((i.enc == Encoding::Interp || i.enc == Encoding::Fetch) && (label || !preds[label].empty())) {
                const unsigned op = (i.a >> 16) & 3;
                if (!g.pixel || i.enc != Encoding::Interp || op == 3)
                    refuse(i.pc, entry_input_refusal);
                // MOV selects an immutable flat attribute. P1 and P2 read
                // different entry VGPRs and each needs its own clobber check.
                if (op < 2) {
                    const unsigned src = i.a & 255;
                    if (g.overwritten_inputs.count(256 + src))
                        refuse(i.pc, entry_input_refusal);
                    barycentric_reads.push_back({label, i.pc, src});
                    barycentric_sources.set(src);
                }
            }
            emit(i, program.before[k]);
        }
        if (!g.partial.empty())
            refuse(label, "interpolation pair crosses a loop block boundary");
        const auto &last = program.code[block.end - 1];
        if (block.successors.empty()) {
            if (g.exported.empty() || (!g.pixel && !g.exported.count(12)) || (exports && *exports != g.exported))
                refuse(last.pc, "inconsistent loop exit exports");
            exports = g.exported;
            ir.body << "  br label %graphicsEnd\n";
        } else if (block.successors.size() == 1) {
            ir.body << "  br label %g" << block.successors.front() << "\n";
        } else {
            const auto branch=regions.lane_branches.find(last.pc);
            const bool vcc_test = last.op >= 6 && !loop_exec.tests.count(last.pc);
            const auto source = branch != regions.lane_branches.end() ? branch->second.first : vcc_test ? 106u : 128u;
            auto value = alu.read(source);
            if (branch == regions.lane_branches.end() && vcc_test)
                if (auto test = vcc_nonempty.find(value); test != vcc_nonempty.end()) value = test->second;
            auto cond=branch==regions.lane_branches.end() ?
                alu.cmp((last.op&1) ? "ne" : "eq",value,"0") :
                alu.cmp(branch->second.second ? "ne" : "eq",value,"0");
            if (branch==regions.lane_branches.end()) {
                if (source==106 && quad_votes.count(value)) alu.analysis.result.pixel_quad_coverage_branch=true;
                else predicates.emplace_back(last.pc,cond);
            }
            else lane_conditions.emplace(branch->second.first,cond);
            ir.body << "  br i1 " << cond << ", label %g" << block.successors[0]
                    << ", label %g" << block.successors[1] << "\n";
        }
        if (g.pixel)
            for (unsigned r : g.overwritten_inputs)
                if (r >= 256 && r < 512)
                    written[label].set(r - 256);
        exits.emplace(label, std::move(alu.graphics_registers));
        body.emplace(label, ir.body.str());
        ir.body.str({});
    }
    // Propagate actual VGPR writes along the emitted CFG, including back
    // edges. A write later in the read's own block matters only if it can
    // reach that block again. In-block prefixes were checked during lowering.
    std::deque<unsigned> work;
    for (auto &[label, vgprs] : written) {
        vgprs &= barycentric_sources;
        if (vgprs.any())
            work.push_back(label);
    }
    while (!work.empty()) {
        const unsigned label = work.front();
        work.pop_front();
        const auto outgoing = reaching[label] | written[label];
        for (unsigned next : blocks.at(label).successors) {
            auto &incoming = reaching[next];
            if ((outgoing & ~incoming).any()) {
                incoming |= outgoing;
                work.push_back(next);
            }
        }
    }
    for (const auto &read : barycentric_reads)
        if (reaching[read.block].test(read.src))
            refuse(read.pc, entry_input_refusal);
    if (!exports)
        refuse(0, "graphics loop has no reachable exit");
    alu.graphics_input = std::move(entry_input);
    ir.body.swap(prologue);
    g.partial.clear();
    while (!pending.empty()) {
        auto [label, reg] = pending.front();
        pending.pop_front();
        auto name = phi(label, reg);
        string incoming;
        auto add = [&](const string &v, const string &from) {
            if (v.empty())
                refuse(label, "graphics register undefined on an incoming loop edge");
            if (alu.graphics_bits(v)!=~Word{})
                refuse(label,"partially defined graphics VGPR crosses a loop edge");
            if (!incoming.empty())
                incoming += ", ";
            incoming += "[ " + v + ", %" + from + " ]";
            if (!v.empty() && v.front() == '%')
                ir.consumers[v].push_back(name);
        };
        if (label == 0) {
            auto value = initial.find(reg);
            if (value == initial.end())
                value = initial.emplace(reg, g.input(reg)).first;
            add(value->second, "entry");
        }
        for (unsigned pred : preds[label]) {
            const auto &values = exits.at(pred);
            auto value = values.find(reg);
            add(value != values.end() ? value->second : phi(pred, reg), "g" + to_string(pred));
        }
        if (const auto merge=regions.branch_merges.find(label);merge!=regions.branch_merges.end()) {
            const auto condition=lane_conditions.find(merge->second);
            if (condition!=lane_conditions.end() && condition->second.front()=='%')
                ir.consumers[condition->second].push_back(name);
        }
        phis[label] += "  " + name + " = phi i32 " + incoming + "\n";
    }
    ir.finish_loop_dependencies();
    for (const auto &[pc, condition] : predicates)
        if (ir.dependencies[condition].any())
            refuse(pc, "graphics loop condition depends on a varying input");
    ir.body << "  br label %g0\n";
    for (const auto &[label, code] : body)
        ir.body << "g" << label << ":\n" << phis[label] << code;
}

// An all-ones EXEC island can use VGPRs as a wave-wide register array.
// Keep separately defined guest lanes in SSA. This also works when the
// desktop PS runs on wave32 or has only a single covered quad. A varying
// pre-island pixel value has no proven address in this guest lane array.
struct GraphicsFullWave {
    DirectCompute &alu;
    unsigned width;
    std::optional<unsigned> saved;
    using Lanes = std::vector<string>;
    std::map<unsigned, Lanes> vectors;

    bool emit(const Inst &i, const Program &program) {
        const bool narrow = width == 32;
        const auto mov = narrow ? "s_mov_b32" : "s_mov_b64";
        if (!saved) {
            if (i.name != (narrow ? "s_or_saveexec_b32" : "s_or_saveexec_b64") || i.src[0] != 193)
                return false;
            if (i.dst > (narrow ? 105u : 104u) || (!narrow && (i.dst & 1)) || !alu.graphics_predicate.empty())
                refuse(i.pc, "invalid full-wave EXEC save");
            auto close = std::find_if(program.code.begin()+program.at.at(i.pc)+1, program.code.end(),
                [&](const Inst &j) { return j.branch() || j.name == "s_endpgm" || (j.name == mov && j.dst == 126); });
            if (close == program.code.end() || close->name != mov || close->src[0] != i.dst ||
                std::any_of(program.code.begin(), program.code.end(), [&](const Inst &j) {
                    return j.branch() && j.target() > i.pc && j.target() <= close->pc;
                }))
                refuse(i.pc, "full-wave EXEC island needs a matching restore in the same block");
            saved = i.dst;
            alu.write(*saved, {});
            if (!narrow) alu.write(*saved+1, {});
            alu.write(128, "1"); // Nonempty EXEC after OR with all ones.
            return true;
        }
        if (i.name == mov && i.dst == 126 && i.src[0] == *saved) {
            for (const auto &[reg, values] : vectors) {
                const bool uniform = std::all_of(values.begin()+1, values.end(),
                    [&](const string &v) { return v == values.front(); });
                alu.write(reg, uniform ? values.front() : string{});
            }
            vectors.clear();
            saved.reset();
            return true;
        }
        if (i.subword || i.abs || i.neg || i.scale || i.clamp || (i.wide && (i.a & 0x7800u)))
            refuse(i.pc, "unsupported full-wave operand modifier");
        auto scalar = [&](unsigned r) {
            if (r >= 256 || r == *saved || (!narrow && r == *saved+1))
                refuse(i.pc, "full-wave source needs the original pixel lane values");
            if (r == 126 || (!narrow && r == 127)) return to_string(~Word{0});
            auto value = alu.operand32(i,r);
            if (alu.ir.loop_dependencies || alu.ir.dependencies[value].any())
                refuse(i.pc, "full-wave scalar source depends on pixel input");
            return value;
        };
        auto constant = [&](unsigned r) {
            if (r == 126 || (!narrow && r == 127)) return ~Word{0};
            if (r == *saved || (!narrow && r == *saved+1)) refuse(i.pc, "saved EXEC used as a lane selector");
            const auto value = source(i, r, program.before[program.at.at(i.pc)]);
            if (value.type != Symbol::Type::constant) refuse(i.pc, "dynamic pixel wave lane selector");
            return value.value;
        };
        auto lane_value = [&](unsigned r, unsigned lane) -> string {
            if (r < 256) return scalar(r);
            auto found = vectors.find(r);
            if (found == vectors.end() || found->second[lane].empty())
                refuse(i.pc, "pixel wave register needs an unobserved source lane");
            return found->second[lane];
        };
        if (i.name == "v_writelane_b32") {
            auto &lanes = vectors.try_emplace(i.dst, width).first->second;
            lanes[constant(i.src[1]) & (width-1)] = scalar(i.src[0]);
            return true;
        }
        if (i.name == "v_readlane_b32") {
            if (i.dst == *saved || (!narrow && i.dst == *saved+1))
                refuse(i.pc, "lane read overwrites saved EXEC");
            alu.write(i.dst, lane_value(i.src[0],constant(i.src[1]) & (width-1)));
            return true;
        }
        if (i.name == "v_permlane16_b32" || i.name == "v_permlanex16_b32") {
            const Word selectors[]{constant(i.src[1]),constant(i.src[2])};
            const unsigned other = i.name == "v_permlanex16_b32" ? 16 : 0;
            Lanes result(width);
            for (unsigned lane=0; lane<width; ++lane) {
                unsigned pick = (selectors[(lane >> 3) & 1] >> (4*(lane & 7))) & 15;
                result[lane] = lane_value(i.src[0], ((lane & ~15u) ^ other) + pick);
            }
            vectors[i.dst] = std::move(result);
            return true;
        }
        if (i.name != "v_mov_b32" && i.name != "v_min_u32" && i.name != "v_max_u32" && i.name != "v_xor_b32")
            refuse(i.pc, "unsupported pixel full-wave operation " + string(i.name));
        Lanes result(width);
        // Broadcasts and reductions frequently leave many equal SSA pairs.
        // Reuse each expression so a wave-uniform result can leave the island.
        std::map<std::pair<string,string>,string> terms;
        for (unsigned lane=0; lane<width; ++lane) {
            unsigned from = lane;
            if (i.mirror_mask()) from ^= i.mirror_mask();
            else if (i.dpp_control) from = (lane & ~3u) | ((*i.dpp_control >> (2*(lane & 3))) & 3);
            auto a = lane_value(i.src[0],from);
            if (i.name == "v_mov_b32") result[lane] = a;
            else {
                auto b = lane_value(i.src[1],lane);
                auto &term = terms[{a,b}];
                if (term.empty())
                    term = i.name == "v_xor_b32" ? alu.ir.binary("xor",a,b) : a == b ? a :
                        alu.select(alu.cmp(i.name == "v_min_u32" ? "ult" : "ugt",a,b),a,b);
                result[lane] = term;
            }
        }
        vectors[i.dst] = std::move(result);
        return true;
    }
};

#include "gfx1013_graphics_wqm.inl"
#include "gfx1013_pixel_waterfall.inl"

constexpr unsigned selected_exec_bit_base = 768;

NativeComputeShader lower_graphics(GuestShaderStage &stage, unsigned first_srv = 0, unsigned first_sampler = 0,
                                   const GraphicsConstantLayout *linked_constants = nullptr,
                                   const D3D12_ROOT_SIGNATURE_DESC1 &layout = {}, unsigned first_uav = 0, bool pixel_heap = false,
                                    bool pixel_heap_slot_map = false, bool quad_coverage_branch = false) {
    Program program;
    Emit emitter{{}, program, layout};
    emitter.srv = first_srv;
    emitter.uav = first_uav;
    emitter.first_sampler = first_sampler;
    DirectCompute alu{emitter, translation_options()};
    const bool pixel = stage.stage == GpuStage::ps;
    alu.graphics_interface = &stage;
    alu.pixel_stage = pixel;
    alu.pixel_heap_enabled = pixel_heap && pixel;
    alu.pixel_heap_slot_map = pixel_heap_slot_map && alu.pixel_heap_enabled;
    alu.graphics_half_writes = alu.pixel_heap_slot_map;
    alu.perspective_center_pair = pixel && (stage.pixel_input_address & 3) == 2 && (stage.pixel_input_enable & 2) != 0;
    if (pixel && !(stage.pixel_input_address >> 16))
        for (unsigned b = 0; b < 16; ++b)
            if (stage.pixel_input_address & (1u << b))
                alu.pixel_entry_vgprs += b == 3 ? 3 : b < 7 ? 2 : 1;
    GraphicsStage graphics{stage, alu, pixel};
    alu.untouched_pixel_register = [&](unsigned r) { return !graphics.overwritten_inputs.count(r); };
    alu.ir.track_inputs = true;
    alu.graphics_input = [&](unsigned r) { return graphics.input(r); };
    State initial{};
    for (auto &s : initial)
        s.type = Symbol::Type::unbound;
    std::set<unsigned> assigned;
    for (const auto &input : stage.inputs) {
        unsigned at = input.user_data;
        if (input.type == 5 && alu.pixel_heap_enabled) {
            if (!(layout.Flags & D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED) ||
                at >= 106 || input.sgpr_count != 1 || input.offset_dwords || !assigned.insert(at).second)
                refuse(0, "invalid graphics resource heap input");
            initial[at] = {Symbol::Type::table, compute_resource_heap};
            continue;
        }
        if (input.type == 6) {
            // Offline single-stage jobs may omit the root signature. An unused
            // heap does not require a binding; any actual load stays unbound.
            if (!(layout.Flags & D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED))
                continue;
            if (at >= 106 || input.sgpr_count != 1 || input.offset_dwords || !assigned.insert(at).second)
                refuse(0, "invalid graphics sampler heap input");
            initial[at].type = Symbol::Type::sampler_heap;
            continue;
        }
        if (input.type == 1) {
            bind_root_address(initial, input, 106);
            assigned.insert(at);
            assigned.insert(at + 1);
            continue;
        }
        if (input.type != 0 && input.type != 3)
            continue;
        if (at >= 106 || input.root_parameter >= 16)
            refuse(0, "graphics root input outside ABI");
        if (input.type == 3) {
            Symbol table{Symbol::Type::table, input.root_parameter};
            if (!assigned.insert(at).second && !(initial[at] == table))
                refuse(0, "ambiguous graphics table");
            initial[at] = table;
        } else {
            if (!input.sgpr_count || input.sgpr_count > 32 || input.sgpr_count > 106 - at)
                refuse(0, "invalid graphics constant count");
            emitter.result.constants.push_back({input.root_parameter, at, input.sgpr_count});
            for (unsigned j = 0; j < input.sgpr_count; ++j) {
                if (!assigned.insert(at + j).second)
                    refuse(0, "overlapping graphics constants");
                initial[at + j] = {};
            }
        }
    }
    // The dedicated bank is a shader-wide restriction, even though each
    // forwarded lane value is local to the block that wrote it.
    std::bitset<256> spill_vectors, ordinary_vectors;
    bool track_spill_vectors = false;
    auto ordinary_vector_use = [&](unsigned r) {
        if (!track_spill_vectors || r < 256 || r >= 512) return;
        if (spill_vectors[r-256])
            refuse(alu.graphics_pc, "pixel spill VGPR also used as a vector");
        ordinary_vectors.set(r-256);
    };
    alu.after_graphics_write = [&](unsigned r) {
        ordinary_vector_use(r);
        // The provenance of an entry EXEC pair is valid only while both
        // halves keep their reaching definition on every predecessor.
        if (r <= 105) {
            auto tag = 512u + (stage.wave32 ? r : (r & ~1u));
            if (alu.graphics_registers.erase(tag)) graphics.overwritten_inputs.insert(tag);
            const unsigned bit = selected_exec_bit_base + (r & ~1u);
            if (alu.graphics_registers.erase(bit)) graphics.overwritten_inputs.insert(bit);
        }
        graphics.partial.erase(r);
        graphics.overwritten_inputs.insert(r);
    };
    // The PS primitive mask follows user data (the legacy graphics entry ABI).
    // Keep it symbolic: desktop interpolation supplies the primitive, and a
    // numeric use of this SGPR or of M0 must still be refused.
    if (pixel && layout.NumParameters) {
        unsigned end = 8;
        for (unsigned p = 0; p < layout.NumParameters && end < 106; ++p) {
            const auto &param = layout.pParameters[p];
            end += param.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE ? 1 :
                   param.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS ? param.Constants.Num32BitValues : 2;
        }
        end += (layout.Flags & D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED) != 0;
        end += (layout.Flags & D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED) != 0;
        if (end < 106 && initial[end].type == Symbol::Type::unbound &&
            std::none_of(stage.inputs.begin(), stage.inputs.end(), [end](auto &p) {return p.user_data >= end || p.sgpr_count > end - p.user_data;}))
            initial[end].type = Symbol::Type::primitive_mask;
    }
    alu.initialize_constants(linked_constants);
    const auto code = stage.full_precision_code();
    program = parse(code, 0, initial, true, true, !stage.wave32, stage.fixed_vertex_abi,
                    false, false, false, pixel && !stage.wave32);
    track_spill_vectors = pixel && std::any_of(program.code.begin(), program.code.end(), [](const Inst &i) {
        return i.name == "v_writelane_b32" || i.name == "v_readlane_b32";
    });
    if (track_spill_vectors) {
        alu.check_graphics_read = [&](unsigned r, const string &) { ordinary_vector_use(r); };
        alu.graphics_input = [&](unsigned r) {
            ordinary_vector_use(r);
            return graphics.input(r);
        };
    }
    const bool has_full_wave_island = track_spill_vectors &&
        std::any_of(program.code.begin(), program.code.end(), [&](const Inst &i) {
            return i.name == (stage.wave32 ? "s_or_saveexec_b32" : "s_or_saveexec_b64") && i.src[0] == 193;
        });
    PixelLiveMaskKill live_kill;
    if (pixel && !stage.wave32) live_kill.find(program);
    // A pixel discards when its invocation bit is removed from EXEC and the
    // only remaining work is local ALU plus its color export. The wave-empty
    // shortcut then reaches an empty EXP_NULL/end block. See Victory's pixel
    // export/discard lowering and gfx2hlsl.py's masked color export.
    unsigned discard_pc = UINT_MAX, combine_pc = UINT_MAX, mask_reg = UINT_MAX, kill_pc = UINT_MAX;
    if (pixel && !stage.wave32 && program.code.size() >= 6) {
        auto &ops = program.code;
        const size_t null = ops.size() - 2;
        const auto &output = ops[null];
        unsigned branches = 0;
        for (const auto &i : ops) branches += i.branch();
        if (branches == 1 && output.enc == Encoding::Export && (output.a & 0x1fff) == 0x1890 &&
            ops.back().name == "s_endpgm" && ops[null-1].name == "s_endpgm") {
            for (size_t n = 2; n + 1 < null; ++n) {
                auto &skip = ops[n];
                const auto &remove = ops[n-1], &combine = ops[n-2];
                if (!skip.branch() || skip.op != 8 || skip.target() != output.pc ||
                    remove.name != "s_andn2_b64" || remove.dst != 126 || remove.src[0] != 126 ||
                    combine.name != "s_or_b64" || combine.dst > 104 || (combine.dst & 1) ||
                    remove.src[1] != combine.dst ||
                    !((combine.src[0] == combine.dst && combine.src[1] == 106) ||
                      (combine.src[1] == combine.dst && combine.src[0] == 106))) continue;
                const bool local = std::all_of(ops.begin()+n+1, ops.begin()+null-1, [](const auto &op) {
                    return GraphicsMaskRegions::local_alu(op) || op.name == "s_waitcnt" ||
                           (op.enc == Encoding::Export && ((op.a >> 4) & 63) < 8);
                });
                if (!local) break;
                mask_reg = combine.dst;
                combine_pc = combine.pc;
                discard_pc = remove.pc;
                GraphicsMaskRegions::skip_proven(skip);
                program.at.erase(output.pc);
                program.at.erase(ops.back().pc);
                ops.resize(null);
                break;
            }
            // The same shortcut after a compare that writes EXEC itself: a lane that fails the compare is
            // discarded where the compare stands. What follows may only compute registers and export, so a
            // discarded lane has no further effect and nothing reads a neighbouring lane (no implicit
            // derivative, no lane or wave operation, no read of the narrowed EXEC). An export before the
            // compare would already have delivered the lane, so every export must follow it.
            for (size_t n = 1; discard_pc == UINT_MAX && n + 1 < null; ++n) {
                auto &skip = ops[n];
                const auto &kill = ops[n-1];
                if (!skip.branch() || skip.op != 8 || skip.target() != output.pc) continue;
                const bool compare = kill.enc == Encoding::Vopc && kill.dst == 126 && kill.name.substr(0,7) == "v_cmpx_" &&
                    !kill.subword && !kill.scale && !kill.clamp && kill.name.find("class") == Name::npos;
                const bool tail = std::all_of(ops.begin()+n+1, ops.begin()+null-1, [](const auto &op) {
                    const bool reads_exec = op.src[0] == 126 || op.src[0] == 127 || op.src[1] == 126 || op.src[1] == 127;
                    const bool scalar = (op.enc == Encoding::Sop1 || op.enc == Encoding::Sop2 || op.enc == Encoding::Sopk) &&
                        (op.dst < 106 || op.dst == 124) && op.name.find("exec") == Name::npos && !reads_exec;
                    const bool lane_compare = op.enc == Encoding::Vopc && op.dst <= 106 && op.name.substr(0,6) == "v_cmp_";
                    return GraphicsMaskRegions::local_alu(op) || scalar || lane_compare || op.enc == Encoding::Smem ||
                           op.enc == Encoding::Interp || op.name == "s_waitcnt" || op.name == "s_nop" || op.name == "s_clause" ||
                           (op.enc == Encoding::Export && ((op.a >> 4) & 63) <= 8);
                });
                const bool exported = std::any_of(ops.begin(), ops.begin()+n, [](const auto &op) {
                    return op.enc == Encoding::Export;
                });
                if (!compare || !tail || exported) break;
                kill_pc = kill.pc;
                GraphicsMaskRegions::skip_proven(skip);
                program.at.erase(output.pc);
                program.at.erase(ops.back().pc);
                ops.resize(null);
                break;
            }
        }
    }
    std::multiset<unsigned> branch_targets;
    if (pixel)
        for (const auto &i : program.code)
            if (i.branch()) branch_targets.insert(i.target());
    PixelWaterfalls waterfalls;
    if (pixel) waterfalls.find(program,stage.wave32);
    PixelWqm wqm;
    if (pixel) {
        if (quad_coverage_branch && !stage.wave32) wqm.raster_kill_guard(program);
        wqm.raster_guard(program,stage.wave32);
        wqm.raster_vote(program,stage.wave32);
        wqm.numeric_guards(program,stage.wave32);
    }
    GraphicsMaskRegions regions(program, stage.wave32, !pixel);
    for (const auto &edge : regions.then_fallthroughs)
        branch_targets.insert(edge.second);
    PixelLaneKills lane_kills;
    if (pixel && !stage.wave32)
        lane_kills.find(program, regions, {kill_pc, wqm.kill_compare});
    // From this pc on, code has a single entry and no branch: every earlier block flows here
    // (no earlier s_endpgm and no backward branch), so it is emitted last in topological order.
    // EXEC may leave whole-quad mode here even after a branch.
    unsigned exact_tail = 0;
    for (const auto &i : program.code) {
        if (i.branch()) {
            if (i.target() <= i.pc) { exact_tail = UINT_MAX; break; }
            exact_tail = (std::max)({exact_tail, i.next, i.target()});
        } else if (i.name == "s_endpgm" && &i != &program.code.back()) {
            exact_tail = UINT_MAX;
            break;
        }
    }
    if (exact_tail != UINT_MAX)
        for (const auto &edge : regions.then_fallthroughs)
            exact_tail = (std::max)(exact_tail, edge.second);
    const auto first_branch = std::find_if(program.code.begin(), program.code.end(),
                                            [](const auto &i) { return i.branch(); });
    const bool straight = first_branch == program.code.end();
    unsigned prologue_end=straight ? UINT_MAX : first_branch->pc;
    for (const auto &i:program.code)
        if (i.branch() && i.target()<prologue_end)
            prologue_end=i.target();
    const bool entry_backedge = std::any_of(program.code.begin(), program.code.end(),
        [](const auto &i) { return i.branch() && i.target() <= i.pc; });
    const bool uniform_exec_cfg = !entry_backedge && regions.lane_branches.empty() && wqm.vote_skip == UINT_MAX;
    PixelLoopExec loop_exec;
    if (pixel && !stage.wave32 && entry_backedge && !regions.structured_pixel &&
        regions.lane_branches.empty() && wqm.vote_skip == UINT_MAX && wqm.exact_restore == UINT_MAX &&
        kill_pc == UINT_MAX && discard_pc == UINT_MAX && live_kill.save == UINT_MAX &&
        lane_kills.kills.empty() && lane_kills.uncut.empty() && waterfalls.accesses.empty())
        loop_exec.find(program, prologue_end);
    // Once EXEC returns to coverage for the last time, helper results are
    // unobservable if the remaining code only reads local data at explicit
    // LOD, packs colors, and exports them. A forward uniform branch can
    // cross this suffix without converting coverage into a wave-wide vote.
    auto tail_instruction = [](const Inst &i) {
        if (i.enc == Encoding::Sopp)
            return !i.branch() || i.op == 2 || i.op == 4 || i.op == 5;
        return i.enc == Encoding::Interp || i.enc == Encoding::Export ||
               (i.enc == Encoding::Smem && i.dst + memory_count(i) <= 106) ||
               (i.enc == Encoding::Image && i.op == 0x27) || i.name == "v_cvt_pkrtz_f16_f32";
    };
    auto last_observer = std::find_if_not(program.code.rbegin(), program.code.rend(), tail_instruction);
    // In a terminal straight-line suffix, helper values cannot reach a
    // neighboring lane or an externally visible store. Only covered lanes
    // commit the color export. Implicit LOD and all mask reductions end it.
    auto color_tail = [](const Inst &i) {
        if (GraphicsMaskRegions::local_alu(i)) return true;
        if (i.enc == Encoding::Export) return true;
        if (i.enc == Encoding::Smem) return i.dst + memory_count(i) <= 106;
        if (i.enc == Encoding::Image) return i.op == 0 || i.op == 0x27;
        if (i.enc == Encoding::Sopp)
            return i.name == "s_endpgm" || i.name == "s_waitcnt" || i.name == "s_clause" || i.name == "s_nop";
        if (i.enc == Encoding::Vopc)
            return i.dst <= 106 && !i.dpp_control && i.name.substr(0,6) == "v_cmp_";
        if (i.name == "s_cselect_b64" && i.dst == 106)
            return (i.src[0] == 128 || i.src[0] == 193) && (i.src[1] == 128 || i.src[1] == 193);
        const bool local_scalar = i.enc == Encoding::Sopc ||
            (i.dst < 106 && (i.enc == Encoding::Sop2 || i.name == "s_mov_b32"));
        return local_scalar &&
            std::none_of(i.src.begin(),i.src.end(),[](unsigned s) { return s >= 106 && s <= 127; });
    };
    auto terminal_mask = std::find_if_not(program.code.rbegin(),program.code.rend(),color_tail);
    auto lane_local = [](const Inst &i) {
        if (i.enc == Encoding::Sopp) return !i.branch();
        if (i.enc == Encoding::Interp || i.enc == Encoding::Export || i.enc == Encoding::Mix) return true;
        if (i.enc == Encoding::Sop1) return i.name == "s_mov_b64" || i.name == "s_mov_b32";
        if (i.enc == Encoding::Vop1 || i.enc == Encoding::Vop2 || i.enc == Encoding::Vop3 || i.enc == Encoding::Vopc)
            return !i.dpp_control && i.name.find("lane") == Name::npos && i.name.find("mbcnt") == Name::npos;
        return false;
    };
    const auto last_lane_observer = std::find_if_not(program.code.rbegin(), program.code.rend(), lane_local);
    // A later lane observer matters only if the new value can reach it.
    // Conservatively record every potential touch up to the final observer,
    // including inputs to ordinary instructions that could propagate the value.
    std::array<unsigned,256> last_helper_touch{};
    if (pixel && straight && last_lane_observer != program.code.rend()) {
        for (const auto &op : program.code) {
            if (op.pc > last_lane_observer->pc) break;
            auto touch = [&](unsigned r) {
                if (r >= 256 && r < 512) last_helper_touch[r-256] = op.pc;
            };
            if (op.enc == Encoding::Sopp || op.enc == Encoding::Smem ||
                op.enc == Encoding::Sop1 || op.enc == Encoding::Sop2) continue;
            if (op.enc == Encoding::Interp) {
                touch(256 + (op.a & 255));
                touch(256 + ((op.a >> 18) & 255));
            } else if (op.name == "v_readfirstlane_b32" || op.name == "v_cvt_i32_f32" ||
                       op.name == "v_mov_b32" || op.name == "v_and_b32") {
                for (auto r : op.src) touch(r);
                touch(op.dst);
            } else if (op.enc == Encoding::Image && !(op.a & 6) &&
                       ((op.op == 32 && ((op.a >> 3) & 7) == 1) ||
                        (op.op == 0 && ((op.a >> 3) & 7) == 5))) {
                // Plain 2D sample or 2D-array load; no NSA address list.
                unsigned count = op.op == 32 ? 2 : 3;
                for (unsigned j = 0; j < count; ++j) touch(256 + (op.b & 255) + j);
                for (unsigned j = 0; j < image_result_registers(op); ++j) touch(256 + op.dst + j);
            } else {
                last_helper_touch.fill(op.pc);
            }
        }
    }
    string coverage_predicate;
    alu.helper_result_unobserved = [&](unsigned r) {
        // A flattened arm can also leave covered lanes inactive.
        return straight && alu.graphics_predicate == coverage_predicate &&
               r >= 256 && r < 512 && alu.graphics_pc >= last_helper_touch[r-256];
    };
    bool whole_quad = false;
    bool exact_after_wqm = false;
    bool exact_sample_region = false;
    std::map<unsigned,bool> saved_exec;
    std::set<unsigned> invariant_entry_masks;
    std::string covered;
    string discard_lane;
    string killed_coverage_lane;
    // The lanes still alive after every lane kill so far. A kill dominates the code after it, so
    // this value does too. Coverage tests use it rather than relying on a discarded lane's helper bit.
    string lane_alive;
    // Exact mode was entered at or after exact_tail, so it holds on the only path from there.
    bool exact_in_tail = false;
    bool live_kill_saved_wqm = false;
    // A live-mask save puts raster coverage into lane_alive before narrowing it.
    bool live_coverage_saved = false;
    std::string parent_predicate, arm_condition, inner_parent;
    bool scalar_entry = true;
    string wqm_entry_coverage;
    std::set<string> uniform_vector_values;
    std::set<string> uniform_vcc_values;
    std::vector<std::pair<unsigned,string>> loop_first_lane_reads;
    unsigned first_exec_select = UINT_MAX;
    std::vector<std::pair<unsigned,string>> loop_exec_selects;
    std::map<string, string> loop_vcc_nonempty;
    std::map<unsigned, PixelVccSkip> vcc_skip_joins;
    std::set<unsigned> vcc_skip_saves, vcc_skip_restores;
    // Follow the helper count within one quad: h + swap_x(h) compared
    // against -swap_y(h + swap_x(h)). This is a quad vote, whereas the
    // original SOPP branch joins that vote across the entire guest wave.
    std::set<string> helper_masks, helper_values, horizontal_counts, quad_votes;
    std::map<string,string> horizontal_peer, vertical_peer, negative_peer;
    // A slot index needs a finite material range for relocation. Track bounds
    // by SSA value so SGPR/VGPR clobbers and control-flow joins cannot reuse
    // a proof about an earlier definition of the same register.
    struct IndexRange { unsigned first, last, zero_bits; };
    std::map<string,IndexRange> heap_ranges;
    auto scalar_operand = [](unsigned s) { return s <= 105 || (s >= 128 && s <= 248) || s == 255; };
    auto uniform_operand = [&](unsigned reg) {
        if (scalar_operand(reg)) return true;
        const auto source = alu.graphics_registers.find(reg);
        return reg >= 256 && source != alu.graphics_registers.end() &&
               uniform_vector_values.count(source->second) != 0;
    };
    auto covered_lane = [&] {
        if (live_coverage_saved) return lane_alive;
        auto helper = alu.ir.invoke("i1","isHelperLane.i1",221,{},"nounwind readonly");
        alu.ir.dependencies[helper].set(128);
        auto exact = alu.ir.value("xor i1 " + helper + ", true");
        return lane_alive.empty() ? exact : alu.ir.value("and i1 " + exact + ", " + lane_alive);
    };
    GraphicsFullWave full_wave{alu, stage.wave32 ? 32u : 64u};
    // A two-SGPR compare and the combines made from it. The bit is the lane's
    // view of that pair. A 32-bit write to either half drops the pair.
    struct CompareMaskBit {
        string bit;
        bool uniform = false;
    };
    std::map<unsigned, CompareMaskBit> compare_masks;
    std::set<unsigned> broken_compare_masks;
    std::map<std::pair<unsigned, unsigned>, string> pixel_spills;
    bool compare_scc_unknown = false;
    bool half_rtz = false;
    // First pc of each block. An entry holds only in the block that recorded
    // it: a join or a sibling block reads the pair through the per-edge state.
    std::set<unsigned> block_entries;
    // Vertex class masks still use the symbolic pair. Recording them here would
    // keep a CNDMASK source after a 32-bit half overwrite.
    auto in_compare_tail = [&] {
        return pixel && (whole_quad || exact_after_wqm);
    };
    // These specialized lowerings have their own EXEC state. The generic
    // per-invocation model may only observe entry coverage, WQM, or a predicate.
    auto exec_bit_available = [&] {
        return pixel && !alu.ir.loop_dependencies && regions.lane_branches.empty() &&
               wqm.packed.empty() && wqm.survivor.empty() &&
               kill_pc == UINT_MAX && discard_pc == UINT_MAX;
    };
    auto proven_acyclic_exec = [&] {
        if (!pixel || stage.wave32 || entry_backedge || alu.ir.loop_dependencies || full_wave.saved ||
            kill_pc != UINT_MAX || discard_pc != UINT_MAX || live_kill.save != UINT_MAX ||
            !lane_kills.kills.empty() || !lane_kills.uncut.empty() || !waterfalls.accesses.empty() ||
            wqm.vote_skip != UINT_MAX || !wqm.packed.empty() || !wqm.survivor.empty() || !vcc_skip_joins.empty() ||
            regions.lane_branches.size() != regions.pixel_readonly_branches.size())
            return false;
        const bool base_predicate = alu.graphics_predicate.empty() ||
            (exact_after_wqm && !exact_sample_region && alu.graphics_predicate == coverage_predicate &&
             (straight || exact_in_tail));
        return base_predicate && std::none_of(regions.pixel_readonly_exec_spans.begin(),
            regions.pixel_readonly_exec_spans.end(), [&](const auto &span) {
                return span.first <= alu.graphics_pc && alu.graphics_pc <= span.second;
            });
    };
    auto exec_bit = [&] {
        if (!alu.graphics_predicate.empty())
            return alu.ir.value("zext i1 " + alu.graphics_predicate + " to i32");
        if (whole_quad && !exact_after_wqm) return string{"1"};
        return alu.ir.value("zext i1 " + covered_lane() + " to i32");
    };
    auto saved_exec_bit = [&](unsigned src) -> std::optional<CompareMaskBit> {
        if (!(exec_bit_available() || proven_acyclic_exec()) ||
            (stage.wave32 ? src > 105 : src > 104 || (src & 1)))
            return std::nullopt;
        const auto tag = alu.graphics_registers.find(512 + src);
        if (tag == alu.graphics_registers.end()) return std::nullopt;
        if (tag->second == "1") return CompareMaskBit{"1", true};
        if (tag->second == "0")
            return CompareMaskBit{alu.ir.value("zext i1 " + covered_lane() + " to i32"), false};
        return std::nullopt;
    };
    // EXEC returns from whole quads to the covered lanes. If nothing after this reads a helper
    // result, leave whole-quad mode; otherwise later writes keep the covered lanes only.
    auto enter_exact = [&](unsigned at) {
        exact_after_wqm = true;
        if (!entry_backedge && last_observer != program.code.rend() && at == last_observer->pc) {
            while (!alu.guarded_ij.empty()) {
                auto it = alu.guarded_ij.begin();
                if (!covered.empty() && it->second.first == covered) {
                    alu.graphics_registers[it->first] = it->second.second;
                    alu.guarded_ij.erase(it);
                } else {
                    alu.materialize_ij(it->first);
                }
            }
            whole_quad = false;
            exact_after_wqm = false;
            alu.exact_pixel_entry = false;
            alu.graphics_predicate.clear();
            coverage_predicate.clear();
            return;
        }
        if (covered.empty()) covered = covered_lane();
        alu.graphics_predicate = coverage_predicate = covered;
        alu.exact_pixel_entry = true;
    };
    auto instruction = [&](const Inst &i, const State &state) {
        const auto pc = alu.graphics_pc = graphics.pc = i.pc;
        if (block_entries.count(pc)) {
            compare_masks.clear();
            broken_compare_masks.clear();
            pixel_spills.clear();
        }
        auto drop_compare_mask = [&](unsigned reg) {
            compare_masks.erase(reg & ~1u);
            broken_compare_masks.erase(reg & ~1u);
        };
        const bool saving_live_mask = pc == live_kill.save;
        if (saving_live_mask || live_kill.filters.count(pc)) {
            if (saving_live_mask &&
                (full_wave.saved || (!alu.graphics_predicate.empty() && !exact_after_wqm) || !straight))
                refuse(pc, "live-mask kill requires unpartitioned pixel execution");
            // Live coverage replaces both halves without a reusable compare bit.
            compare_masks.erase(i.dst);
            broken_compare_masks.erase(i.dst);
            alu.write(i.dst, {});
            alu.write(i.dst + 1, {});
            if (saving_live_mask) {
                saved_exec.erase(i.dst);
                lane_alive = covered_lane();
                live_coverage_saved = true;
                live_kill_saved_wqm = whole_quad && !exact_after_wqm;
            } else {
                alu.write(128, {});
            }
            return;
        }
        if (live_kill.compares.count(pc)) {
            const auto killed = alu.comparison(i);
            alu.ir.invoke("void", "discard", 82, {{"i1", killed}}, "nounwind");
            const auto keep = alu.ir.value("xor i1 " + killed + ", true");
            lane_alive = alu.ir.value("and i1 " + lane_alive + ", " + keep);
            return;
        }
        if (auto restore = live_kill.restores.find(pc); restore != live_kill.restores.end()) {
            const unsigned coverage = restore->second;
            if (coverage != live_kill.mask) {
                const auto tag = alu.graphics_registers.find(512 + coverage);
                if (tag == alu.graphics_registers.end() || tag->second != "0")
                    refuse(pc, "live-mask kill requires saved entry coverage");
                exact_after_wqm = whole_quad;
            } else if (live_kill_saved_wqm) {
                // Restoring a WQM live mask re-enables helper lanes in guest EXEC.
                exact_after_wqm = false;
            }
            alu.exact_pixel_entry = exact_after_wqm;
            alu.graphics_predicate.clear();
            if (i.name == "s_and_b64") alu.write(128, {});
            return;
        }
        const bool live_suffix = !live_kill.restores.empty() && pc > live_kill.restores.begin()->first;
        if (live_suffix && whole_quad && !exact_after_wqm && i.enc != Encoding::Export &&
            !PixelLiveMaskKill::local_tail(i, false))
            refuse(pc, "live-mask kill without exact coverage requires a lane-local export suffix");
        if (alu.pixel_heap_slot_map && pc<prologue_end && alu.graphics_predicate.empty() &&
            i.name=="s_setreg_imm32_b32" && (i.a&0xffff)==0x881 && i.literal==3) {
            half_rtz=true;
            return;
        }
        const bool packed_interp=i.name=="v_interp_p1ll_f16" || i.name=="v_interp_p2_f16";
        if (alu.pixel_heap_slot_map && packed_interp && half_rtz && pc<prologue_end) {
            graphics.interpolate_half(i);
            return;
        }
        if (half_rtz && (!i.name.empty() && (i.name.find("_f16")!=Name::npos ||
            i.name.find("_f64")!=Name::npos || i.name=="v_fma_mixlo_f16" || i.name=="v_fma_mixhi_f16") &&
            i.name!="v_cvt_f32_f16" && i.name!="v_cvt_pkrtz_f16_f32" && i.name!="v_pack_b32_f16"))
            refuse(pc,"unimplemented operation under pixel FP16 round-to-zero mode");
        const auto descriptor_field=(i.name=="s_lshr_b32" || i.name=="s_lshl_b32" ||
            i.name=="s_bfe_u32") ? constant32(i,i.src[1]) : std::optional<Word>{};
        if (alu.pixel_heap_slot_map && i.dst<106 && i.src[0]<106 && descriptor_field) {
            const auto &words=state[i.src[0]];
            const auto member=words.offset&31;
            if (words.type==Symbol::Type::descriptor && (member==4 || member==8 || member==12) &&
                words.value<layout.NumParameters &&
                layout.pParameters[words.value].ParameterType==D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
                // The runtime table exposes the original descriptor words.
                // The texture SRV keeps its regular typed resource binding.
                auto &tables=emitter.result.pixel_descriptor_word_tables;
                if (std::find(tables.begin(),tables.end(),words.value)==tables.end()) tables.push_back(words.value);
                const auto record=std::make_pair(words.value,words.offset&~31u);
                auto &records=emitter.result.pixel_descriptor_records;
                if (std::find(records.begin(),records.end(),record)==records.end()) records.push_back(record);
                const auto table=alu.ir.handle({0,words.value,11,0,0,0,1,false,2});
                const auto entry=alu.load_buffer(table,to_string(words.offset),true,1);
                const auto raw=alu.ir.value("extractvalue %dx.types.ResRet.i32 "+entry+", 0");
                const unsigned shift=*descriptor_field&31, width=(*descriptor_field>>16)&127;
                auto value=alu.ir.binary(i.name=="s_lshl_b32" ? "shl" : "lshr",raw,to_string(shift));
                if (i.name=="s_bfe_u32" && width<32)
                    value=alu.ir.binary("and",value,to_string((Word{1}<<width)-1));
                alu.write(i.dst,value);
                drop_compare_mask(i.dst);
                alu.write(128,alu.ir.value("zext i1 "+alu.cmp("ne",value,"0")+" to i32"));
                alu.ir.features|=16;
                compare_scc_unknown=false;
                return;
            }
        }
        if (alu.pixel_heap_slot_map && i.quad_ds_swizzle() && whole_quad && !exact_after_wqm &&
            alu.graphics_predicate.empty()) {
            // Quad-mode DS_SWIZZLE is a lane shuffle and does not access LDS.
            Inst shuffle=i;
            shuffle.dpp_control=i.a&255;
            shuffle.src[0]=256+(i.b&255);
            alu.write(256+(i.b>>24),graphics.quad_source(shuffle));
            return;
        }
        // A scalar destination the tracker does not itself rewrite drops any
        // pair it overlaps. Otherwise v_cndmask keeps a compare bit the guest
        // register no longer holds.
        struct UnclaimedMaskRelease {
            bool claimed = false;
            bool saved_exec = false, selected_exec = false;
            const Inst* inst = nullptr;
            bool pixel = false, wave32 = false;
            std::map<unsigned, CompareMaskBit>* masks = nullptr;
            std::set<unsigned>* broken = nullptr;
            std::map<unsigned, string>* registers = nullptr;
            std::set<unsigned>* overwritten = nullptr;
            ~UnclaimedMaskRelease() {
                if (inst == nullptr || !pixel)
                    return;
                const unsigned width = GraphicsMaskRegions::scalar_width(*inst);
                if (!width || inst->dst > 105)
                    return;
                for (unsigned reg = inst->dst; reg < inst->dst + width && reg <= 105; ++reg) {
                    const unsigned base = reg & ~1u;
                    // Some scalar writes only change a descriptor's symbolic
                    // definition and never call alu.write for the guest word.
                    const unsigned saved = 512 + (wave32 ? reg : base);
                    if (!saved_exec && registers->erase(saved)) overwritten->insert(saved);
                    const unsigned selected = selected_exec_bit_base + base;
                    if (!selected_exec && registers->erase(selected)) overwritten->insert(selected);
                    if (!claimed) {
                        masks->erase(base);
                        broken->erase(base);
                    }
                }
            }
        } mask_release;
        mask_release.inst = &i;
        mask_release.pixel = pixel;
        mask_release.wave32 = stage.wave32;
        mask_release.masks = &compare_masks;
        mask_release.broken = &broken_compare_masks;
        mask_release.registers = &alu.graphics_registers;
        mask_release.overwritten = &graphics.overwritten_inputs;
        if (waterfalls.restores.count(pc)) return;
        if (auto dead=waterfalls.poisoned.find(pc);dead!=waterfalls.poisoned.end())
            for (unsigned reg:dead->second) {
                alu.write(reg,{});
                const unsigned mask=stage.wave32 ? reg : reg&~1u;
                saved_exec.erase(mask);
                invariant_entry_masks.erase(mask);
                compare_masks.erase(mask);
                broken_compare_masks.erase(mask);
            }
        if (waterfalls.exits.count(pc)) {
            alu.write(128,"0"); // no remaining lanes
            compare_scc_unknown=false;
        }
        if (auto access=waterfalls.accesses.find(pc);access!=waterfalls.accesses.end()) {
            const auto &which=access->second;
            auto key=alu.read(which.key);
            auto range=heap_ranges.find(key);
            if (range==heap_ranges.end() || (which.key_is_bytes && (range->second.zero_bits & 31)!=31))
                refuse(pc,"waterfall requires a bounded aligned material index");
            unsigned first=range->second.first, last=range->second.last;
            if (which.key_is_bytes) {
                key=alu.ir.binary("lshr",key,"5"); first >>= 5; last >>= 5;
            } else if (last>0x07ffffffu) {
                refuse(pc,"waterfall slot range crosses a 32-bit descriptor-byte wrap");
            }
            const auto &load = which.descriptor_load;
            const auto &table = state[load.src[0]];
            if (table.type != Symbol::Type::table || table.value != which.table ||
                (table.value != compute_resource_heap &&
                 !(state[load.src[0]+1] == Symbol{Symbol::Type::constant,0})) ||
                !alu.graphics_predicate.empty())
                refuse(pc,"waterfall requires the selected descriptor and its enclosing pixel coverage");
            const unsigned descriptor_offset=load.b & 0xfffff;
            const unsigned base_slot=descriptor_offset/32;
            if (last>0x07ffffffu-base_slot)
                refuse(pc,"waterfall descriptor span crosses a 32-bit descriptor-byte wrap");
            if (base_slot) {
                key=alu.ir.binary("add",key,to_string(base_slot));
                first+=base_slot;
                last+=base_slot;
            }
            // The CFG replay sees the projected waterfall, with the load removed.
            // Recreate its descriptor only for this image; keep its SGPRs dead at the exit.
            State image_state = state;
            for (unsigned word = 0; word < 8; ++word)
                image_state[load.dst + word] = {Symbol::Type::indexed_descriptor, table.value,
                    descriptor_offset + 4 * word, ~0u, load.pc};
            DirectCompute::PixelHeapIndex lanes_key{key,first,last,true};
            if (which.table!=compute_resource_heap) lanes_key.table=which.table;
            alu.image_io(i,image_state,lanes_key);
            return;
        }
        if (pc == wqm.kill_save || pc == wqm.kill_compare || pc == wqm.kill_filter ||
            pc == wqm.kill_expand || pc == wqm.kill_apply || pc == wqm.kill_restore) {
            if (!whole_quad || exact_after_wqm || !alu.graphics_predicate.empty())
                refuse(pc,"pixel coverage filter requires unpartitioned whole-quad execution");
            if (pc == wqm.kill_compare) {
                killed_coverage_lane = alu.comparison(i);
            } else if (pc == wqm.kill_filter) {
                const auto tag = alu.graphics_registers.find(512+i.dst);
                if (!invariant_entry_masks.count(i.dst) &&
                    (tag == alu.graphics_registers.end() || tag->second != "0"))
                    refuse(pc,"pixel coverage filter requires a reaching saved entry mask");
                const auto keep = alu.ir.value("xor i1 " + killed_coverage_lane + ", true");
                wqm.survivor = alu.ir.value("and i1 " + covered_lane() + ", " + keep);
            } else if (pc == wqm.kill_restore) {
                if (terminal_mask == program.code.rend() || terminal_mask->pc != pc)
                    refuse(pc,"filtered pixel coverage restore needs a lane-local terminal suffix");
                auto killed = alu.ir.value("xor i1 " + wqm.survivor + ", true");
                alu.ir.invoke("void","discard",82,{{"i1",killed}},"nounwind");
            }
            if (pc == wqm.kill_save || pc == wqm.kill_filter || pc == wqm.kill_expand) {
                alu.write(i.dst,{}); alu.write(i.dst+1,{});
            }
            if (pc != wqm.kill_save && pc != wqm.kill_compare) alu.write(128,{});
            return;
        }
        if (pixel && full_wave.emit(i,program)) {
            if (!wqm.survivor.empty() && wqm.kill_coverage != UINT_MAX)
                refuse(pc,"coverage filter cannot project a cross-quad wave operation");
            return;
        }
        if (auto join = regions.wqm_arm_joins.find(pc); join != regions.wqm_arm_joins.end()) {
            if (auto expired = regions.expired.find(pc); expired != regions.expired.end())
                for (auto reg : expired->second) {
                    alu.write(reg, {});
                    if (reg <= 105) drop_compare_mask(reg);
                }
            const auto &arm = regions.wqm_arm_starts.at(join->second);
            const auto tag = alu.graphics_registers.find(512 + arm.parent);
            if (tag == alu.graphics_registers.end() || (tag->second != "0" && tag->second != "1"))
                refuse(pc,"WQM join requires saved pixel entry EXEC");
            if (!whole_quad) {
                // A pre-WQM VCC compare supplies an arm bit. Its helper bits
                // were evaluated only to form that predicate.
                alu.write(106,{});
                alu.write(107,{});
            }
            wqm_entry_coverage.clear();
            whole_quad = true;
            exact_after_wqm = alu.exact_pixel_entry = false;
            alu.write(128,{});
            if (i.dst != 126) {
                alu.write(i.dst,{});
                if (!stage.wave32) alu.write(i.dst+1,{});
            }
            return;
        }
        if (wqm.packed.count(pc) && (whole_quad || exact_after_wqm || !alu.graphics_predicate.empty()))
            refuse(pc, "numeric EXEC region requires exact pixel entry coverage");
        if (pixel && wqm.emit_packed(alu,i,stage.wave32)) return;
        if (wqm.filters.count(pc)) {
            const auto tag=alu.graphics_registers.find(512+i.dst);
            if (!whole_quad || exact_after_wqm || !alu.graphics_predicate.empty() ||
                (wqm.survivor.empty() && (tag==alu.graphics_registers.end() || tag->second!="0")))
                refuse(pc,"WQM coverage filter requires saved exact entry EXEC");
            const auto keep=alu.cmp("eq",alu.read(106),"0");
            const auto previous=wqm.survivor.empty() ? covered_lane() : wqm.survivor;
            wqm.survivor=alu.ir.value("and i1 "+previous+", "+keep);
            alu.write(i.dst,{}); if (!stage.wave32) alu.write(i.dst+1,{});
            alu.write(128,{});
            return;
        }
        if (auto vote=wqm.vote_masks.find(pc); vote!=wqm.vote_masks.end()) {
            if (!whole_quad || exact_after_wqm || !alu.graphics_predicate.empty() || wqm.survivor.empty())
                refuse(pc,"cross-quad EXECZ mask requires whole-quad EXEC after a coverage filter");
            // Every lane of a covered quad, helpers included, is in the
            // whole-quad EXEC; the filtered coverage holds only survivors.
            const auto keep=alu.cmp("eq",alu.read(106),"0");
            using Source=PixelWqm::MaskSource;
            if (vote->second==Source::narrowed && wqm.vote_lane.empty())
                refuse(pc,"cross-quad EXECZ mask narrowed before it is written");
            wqm.vote_lane=vote->second==Source::whole_quad ? keep :
                alu.ir.value("and i1 "+(vote->second==Source::survivors ? wqm.survivor : wqm.vote_lane)+", "+keep);
            alu.write(i.dst,{}); if (!stage.wave32) alu.write(i.dst+1,{});
            alu.write(128,{});
            return;
        }
        if (pc==wqm.vote_wqm) {
            if (wqm.vote_lane.empty()) refuse(pc,"cross-quad EXECZ vote has no modelled EXEC");
            // EXEC at the branch is the WQM expansion of the mask: OR it over
            // the quad (quad reads see helper lanes), then vote over the wave.
            alu.ir.uses_wave=true;
            auto bit=alu.ir.value("zext i1 "+wqm.vote_lane+" to i32");
            auto quad=bit;
            for (unsigned op=0;op<3;++op)
                quad=alu.ir.binary("or",quad,
                    alu.ir.invoke("i32","quadOp.i32",123,{{"i32",bit},{"i8",to_string(op)}},"nounwind"));
            auto vote=alu.ir.invoke("i1","waveAnyTrue",113,{{"i1",alu.cmp("ne",quad,"0")}},"nounwind");
            alu.write(128,alu.ir.value("zext i1 "+vote+" to i32"));
            return;
        }
        if (wqm.quad_guards.count(pc)) {
            // Helpers have no input coverage bit. Broadcast the four survivor
            // bits while the quad is intact. Only a terminal colour region
            // proven independent across quads can use this projection.
            auto bit=alu.ir.value("zext i1 "+wqm.survivor+" to i32");
            auto any=bit;
            alu.ir.uses_wave=true;
            for (unsigned axis=0;axis<2;++axis) {
                auto peer=alu.ir.invoke("i32","quadOp.i32",123,{{"i32",any},{"i8",to_string(axis)}},"nounwind");
                any=alu.ir.binary("or",any,peer);
            }
            auto live=alu.cmp("ne",any,"0");
            const auto label=to_string(pc);
            alu.ir.body<<"  br i1 "<<live<<", label %wqmLive"<<label<<", label %wqmEmpty"<<label<<"\nwqmEmpty"<<label<<":\n";
            alu.ir.invoke("void","discard",82,{{"i1","true"}},"nounwind");
            alu.ir.body<<"  ret void\nwqmLive"<<label<<":\n";
            alu.write(128,{}); // Whole-wave SCC is not the quad vote.
            return;
        }
        if (pc==wqm.exact_restore) {
            auto killed=alu.ir.value("xor i1 "+wqm.survivor+", true");
            alu.ir.invoke("void","discard",82,{{"i1",killed}},"nounwind");
            return;
        }
        if (i.enc == Encoding::Vopc && i.dst == mask_reg && pc < combine_pc &&
            i.name.substr(0,6) == "v_cmp_" && !i.subword && !i.scale && !i.clamp && !i.abs && !i.neg &&
            i.name.find("class") == Name::npos && alu.graphics_predicate.empty() && !whole_quad) {
            auto lhs = alu.operand32(i, i.src[0]), rhs = alu.operand32(i, i.src[1]);
            alu.write(i.dst, {}); alu.write(i.dst + 1, {});
            discard_lane = alu.comparison(i, lhs, rhs);
            return;
        }
        if (pc == combine_pc) {
            if (discard_lane.empty()) refuse(pc, "discard mask has no reaching lane comparison");
            discard_lane = alu.ir.value("or i1 " + discard_lane + ", " + alu.cmp("ne",alu.read(106),"0"));
            alu.write(128, {});
            return;
        }
        if (pc == kill_pc) {
            if (whole_quad || !alu.graphics_predicate.empty()) refuse(pc, "discard requires exact pixel coverage");
            auto kept = alu.comparison(i);
            alu.ir.invoke("void", "discard", 82, {{"i1", alu.ir.value("xor i1 " + kept + ", true")}}, "nounwind");
            return;
        }
        if (lane_kills.uncut.count(pc))
            refuse(pc, "pixel lane kill is not on every path to the code after it");
        if (lane_kills.kills.count(pc)) {
            // At top level EXEC holds every lane still alive: in whole-quad mode their quads as
            // well, in exact mode only the covered lanes, which the predicate selects.
            const bool exact = exact_after_wqm && !exact_sample_region && !covered.empty() &&
                alu.graphics_predicate == covered && (straight || pc < prologue_end || exact_in_tail);
            if (!alu.graphics_predicate.empty() && !exact)
                refuse(pc, "pixel lane kill inside a partial EXEC region");
            const auto keep = alu.comparison(i);
            alu.ir.invoke("void", "discard", 82, {{"i1", alu.ir.value("xor i1 " + keep + ", true")}}, "nounwind");
            lane_alive = lane_alive.empty() ? keep : alu.ir.value("and i1 " + lane_alive + ", " + keep);
            if (!covered.empty()) covered = alu.ir.value("and i1 " + covered + ", " + keep);
            // Surviving lanes are still the full coverage for later lane-local writes.
            if (exact) alu.graphics_predicate = coverage_predicate = covered;
            return;
        }
        if (pc == discard_pc) {
            if (whole_quad || !alu.graphics_predicate.empty()) refuse(pc, "discard requires exact pixel coverage");
            alu.ir.invoke("void", "discard", 82, {{"i1", discard_lane}}, "nounwind");
            alu.write(128, {});
            return;
        }
        if (!discard_lane.empty() && pc < combine_pc && i.dst < 106) {
            const unsigned width = i.enc == Encoding::Smem ? memory_count(i) :
                i.name.find("_b64") != Name::npos || i.enc == Encoding::Vopc ? 2 : 1;
            if (i.dst < mask_reg + 2 && mask_reg < i.dst + width) discard_lane.clear();
        }

        auto expire_mask_tag = [&](unsigned reg) {
            if (reg > 105) return;
            const auto base = stage.wave32 ? reg : reg & ~1u;
            if (alu.graphics_registers.count(512 + base)) alu.write(512 + base,{});
            saved_exec.erase(base);
        };
        if (auto it = regions.expired.find(pc); it != regions.expired.end())
            for (auto reg : it->second) {
                alu.write(reg, {});
                if (reg <= 105) drop_compare_mask(reg);
                if (regions.structured_pixel) expire_mask_tag(reg);
            }
        if (regions.pixel_arms.count(pc)) {
            for (unsigned r = i.dst; r < i.dst + GraphicsMaskRegions::scalar_width(i) && r < 106; ++r)
                expire_mask_tag(r);
            if (auto carry = carry_destination(i)) {
                expire_mask_tag(*carry);
                if (!stage.wave32) expire_mask_tag(*carry+1);
            }
        }
        if (regions.wqm_arm_moves.count(pc)) return;
        if (vcc_skip_saves.count(pc)) {
            // The incoming DXIL edge already selects the lanes in VCC.
            saved_exec.erase(i.dst);
            alu.write(i.dst, {});
            if (!stage.wave32) alu.write(i.dst + 1, {});
            alu.write(128, {});
            return;
        }
        if (vcc_skip_restores.count(pc))
            return;
        if (regions.vertex_anchors.count(pc) || regions.captures.count(pc)) {
            // A single invocation observes one bit of this saved wave mask.
            // Never substitute that bit for a numeric 64-bit SGPR read.
            if (regions.structured_pixel) expire_mask_tag(i.dst);
            alu.write(i.dst,{});
            if (!stage.wave32 || regions.captures.count(pc)) alu.write(i.dst+1,{});
            if (regions.captures.count(pc)) alu.write(128,{});
            return;
        }
        auto vertex_compare_bit = [&] {
            return alu.ir.value("zext i1 " + alu.comparison(i) + " to i32");
        };
        if (auto at=regions.inverted_compare.find(pc);at!=regions.inverted_compare.end()) {
            alu.write(1024+pc,alu.ir.binary("xor",alu.read(at->second),"1"));
            alu.write(i.dst,{}); alu.write(i.dst+1,{}); alu.write(128,{});
            return;
        }
        if (regions.vertex_mask_compares.count(pc)) {
            alu.write(1024+pc,vertex_compare_bit());
            alu.write(i.dst,{}); alu.write(i.dst+1,{});
            return;
        }
        const bool exec_select = GraphicsMaskRegions::exec_mask_select(i);
        const bool exec_chain_read = regions.exec_mask_reads.count(pc) != 0;
        if (exec_chain_read || (exec_select && proven_acyclic_exec())) {
            if (!proven_acyclic_exec())
                refuse(pc, "EXEC mask source requires proven entry or whole-quad coverage");
            string bit = exec_bit();
            if (exec_select) {
                if (!regions.scalar_mask_selects.count(pc))
                    refuse(pc, "EXEC select requires a reaching scalar SCC comparison");
                const auto scc = alu.read(128);
                if (alu.ir.dependencies[scc].any())
                    refuse(pc, "EXEC select requires a wave-uniform SCC");
                bit = alu.select(alu.cmp("ne", scc, "0"), bit, "0");
                first_exec_select = (std::min)(first_exec_select, pc);
            }
            // The lane bit and the two numeric words occupy separate slots.
            alu.write(i.dst, {});
            alu.write(i.dst + 1, {});
            if (exec_select) {
                alu.write(selected_exec_bit_base + i.dst, bit);
                mask_release.selected_exec = true;
            } else {
                alu.write(512 + i.dst, whole_quad && !exact_after_wqm ? "1" : "0");
                mask_release.saved_exec = true;
            }
            if (exec_chain_read) alu.write(1024 + pc, bit);
            return;
        }
        if (auto op=regions.mask_ops.find(pc);op!=regions.mask_ops.end()) {
            // Only this invocation's bit is known. The numeric pair and SCC
            // depend on the whole guest wave and stay unavailable.
            const auto a=alu.read(op->second.a);
            const auto &kind=op->second.kind;
            const auto bit=kind=='~' ? alu.ir.binary("xor",a,"1") :
                kind=='|' ? alu.ir.binary("or",a,alu.read(op->second.b)) :
                alu.ir.binary("and",a,kind=='&' ? alu.read(op->second.b) :
                              alu.ir.binary("xor",alu.read(op->second.b),"1"));
            alu.write(1024+pc,bit);
            alu.write(i.dst,{}); alu.write(i.dst+1,{}); alu.write(128,{});
            return;
        }
        if (auto it = regions.branch_saves.find(pc); it != regions.branch_saves.end()) {
            if (!alu.graphics_predicate.empty())
                refuse(pc,"graphics EXEC branch requires an active enclosing invocation");
            string bit;
            if (i.enc == Encoding::Vopc) {
                bit = vertex_compare_bit();
            } else if (auto input = regions.mask_inputs.find(pc); input != regions.mask_inputs.end()) {
                bit = alu.read(input->second);
            } else {
                bit = alu.read(106);
            }
            string saved_tag;
            if (auto wqm_arm = regions.wqm_arm_starts.find(pc); wqm_arm != regions.wqm_arm_starts.end()) {
                const auto &arm = wqm_arm->second;
                const auto saved = alu.graphics_registers.find(512 + arm.parent);
                const string tag = arm.save_at_mask ? (whole_quad ? "1" : "0") :
                    saved == alu.graphics_registers.end() ? string{} : saved->second;
                if (exact_after_wqm || kill_pc < pc || discard_pc < pc || !wqm.survivor.empty() ||
                    (tag != "0" && (!whole_quad || tag != "1")) ||
                    (whole_quad && (arm.move_first || (arm.two_arms && tag != "1"))))
                    refuse(pc,"WQM arm requires an unfiltered pixel entry or whole-quad EXEC");
                if (!whole_quad) {
                    // Exact-mode vector writes before this arm would also
                    // need coverage predicates to preserve helper values.
                    const auto is_entry_scalar = [](const Inst &op) {
                        return !op.branch() &&
                            (op.enc == Encoding::Sopp || op.enc == Encoding::Sopc ||
                             ((op.enc == Encoding::Sop1 || op.enc == Encoding::Sop2 ||
                               op.enc == Encoding::Sopk) && op.dst < 106) ||
                             GraphicsMaskRegions::pixel_scalar_load(op) ||
                             (op.enc == Encoding::Vopc && op.dst == 106 && op.name.substr(0,6) == "v_cmp_") ||
                             op.name == "v_nop");
                    };
                    if (!std::all_of(program.code.begin(), program.code.begin()+program.at.at(pc), is_entry_scalar))
                        refuse(pc,"pre-WQM arm requires unchanged helper VGPRs at entry");
                    wqm_entry_coverage = covered_lane();
                    auto active = alu.ir.value("and i1 " + wqm_entry_coverage + ", " + alu.cmp("ne",bit,"0"));
                    bit = alu.ir.value("zext i1 " + active + " to i32");
                }
                if (arm.save_at_mask) saved_tag = tag;
            }
            if (i.dst != 126) {
                if (regions.structured_pixel) expire_mask_tag(i.dst);
                alu.write(i.dst,{});
                if (!stage.wave32) alu.write(i.dst+1,{});
                // AND_SAVEEXEC saves the complete incoming mask before narrowing it.
                if (!saved_tag.empty()) {
                    alu.write(512+i.dst,saved_tag);
                    mask_release.saved_exec = true;
                }
            }
            alu.write(128,{});
            alu.write(it->second, bit);
            return;
        }
        if (auto input = regions.mask_inputs.find(pc); input != regions.mask_inputs.end()) {
            if (regions.uniform_mask_tests.count(pc)) {
                auto bit = alu.read(input->second);
                if (alu.ir.dependencies[bit].any())
                    refuse(pc,"non-uniform compare needs a full guest-wave SCC reduction");
                // We are inside a proven nonempty EXEC arm. Every active
                // lane agrees on the comparison, so any(mask) equals it.
                alu.write(i.dst,{}); alu.write(i.dst+1,{}); alu.write(128,bit);
                return;
            }
            if (i.dst == 126 || i.name != "s_and_b64") refuse(pc,"mask-fed EXEC has no matching restore");
            auto bit = alu.ir.binary("and",alu.read(106),alu.read(input->second));
            alu.write(1024+pc,bit);
            alu.write(i.dst,{}); alu.write(i.dst+1,{}); alu.write(128,{});
            return;
        }
        if (regions.coverage_restores.count(pc)) {
            // The arm's join, where EXEC becomes the coverage saved before s_wqm_b64.
            const auto tag = alu.graphics_registers.find(512 + i.src[0]);
            if (!whole_quad || exact_after_wqm || !alu.graphics_predicate.empty() || pc < exact_tail ||
                !(invariant_entry_masks.count(i.src[0]) || (tag != alu.graphics_registers.end() && tag->second == "0")))
                refuse(pc, "CMPX arm restore to coverage requires whole-quad EXEC, saved entry coverage and no later branch");
            exact_in_tail = true;
            enter_exact(pc);
            return;
        }
        if (regions.exec_markers.count(pc) ||
            (regions.branch_merges.count(pc) && !regions.scalar_tail_merges.count(pc) && !regions.restores.count(pc)))
            return;
        if (regions.pixel_cmpx_starts.count(pc)) {
            if (!alu.graphics_predicate.empty()) refuse(pc,"CMPX requires an active enclosing invocation");
            parent_predicate.clear();
            arm_condition = alu.comparison(i);
            alu.graphics_predicate = arm_condition;
            return;
        }
        const bool cmpx = regions.cmpx_starts.count(pc) != 0;
        if (cmpx || regions.compares.count(pc)) {
            if (i.name.find("class") != Name::npos ||
                ((i.abs || i.neg) && i.name.find("_f") == Name::npos))
                refuse(pc,"unsupported partitioned compare modifiers");
            auto lhs = alu.operand32(i,i.src[0]), rhs = alu.operand32(i,i.src[1]);
            arm_condition = alu.comparison(i,lhs,rhs);
            if (!cmpx) {
                alu.write(i.dst, {}); alu.write(i.dst+1, {});
                return;
            }
        }
        if (regions.unions.count(pc)) {
            auto vcc = alu.cmp("ne",alu.read(106),"0");
            arm_condition = alu.ir.value("or i1 " + vcc + ", " + arm_condition);
            alu.write(128, {});
            return;
        }
        if (cmpx || regions.intersections.count(pc)) {
            const auto tag = alu.graphics_registers.find(512 + regions.enclosing_mask.at(pc));
            const bool saved_here=regions.local_partitions.count(pc);
            const bool known_parent = pixel ? whole_quad && !exact_after_wqm &&
                (saved_here || (tag!=alu.graphics_registers.end() && tag->second=="1")) : saved_here;
            if (!known_parent || !alu.graphics_predicate.empty())
                refuse(pc,"unproven enclosing whole-quad EXEC");
            parent_predicate.clear();
            alu.graphics_predicate = arm_condition;
            if (!cmpx) alu.write(128, {});
            return;
        }
        if (regions.inner_saves.count(pc)) {
            const auto tag = alu.graphics_registers.find(512 + i.src[0]);
            if (tag == alu.graphics_registers.end() || tag->second != "0")
                refuse(pc,"inner EXEC requires saved entry coverage");
            inner_parent = alu.graphics_predicate;
            auto exact = covered_lane();
            alu.graphics_predicate = alu.ir.value("and i1 " + inner_parent + ", " + exact);
            alu.write(i.dst, {}); alu.write(i.dst+1, {}); alu.write(128, {});
            return;
        }
        if (regions.inner_restores.count(pc)) {
            alu.graphics_predicate = inner_parent;
            alu.write(i.dst, {}); alu.write(i.dst+1, {}); alu.write(128, {});
            return;
        }
        if (regions.saves.count(pc)) {
            parent_predicate = alu.graphics_predicate;
            arm_condition = alu.cmp("ne", alu.read(106), "0");
            alu.graphics_predicate = parent_predicate.empty() ? arm_condition :
                alu.ir.value("and i1 " + parent_predicate + ", " + arm_condition);
            saved_exec.erase(i.dst);
            alu.write(i.dst, {});
            if (!stage.wave32) alu.write(i.dst + 1, {});
            alu.write(128, {});
            return;
        }
        if (regions.complements.count(pc)) {
            auto other = alu.ir.value("xor i1 " + arm_condition + ", true");
            alu.graphics_predicate = parent_predicate.empty() ? other :
                alu.ir.value("and i1 " + parent_predicate + ", " + other);
            alu.write(128, {});
            return;
        }
        if (regions.restores.count(pc)) {
            alu.graphics_predicate = parent_predicate;
            return;
        }
        if (whole_quad && !exact_after_wqm && alu.graphics_predicate.empty() && !stage.wave32 &&
            i.name=="s_andn2_b64" && i.dst<=104 && !(i.dst&1) && i.src[0]==126 &&
            i.src[1]<=104 && !(i.src[1]&1)) {
            const auto parent=alu.graphics_registers.find(512+i.src[1]);
            const bool filtered = i.src[1] == wqm.kill_coverage && !wqm.survivor.empty();
            if (filtered || (parent!=alu.graphics_registers.end() && parent->second=="0") ||
                invariant_entry_masks.count(i.src[1])) {
                // Expanded EXEC minus the original coverage contains the
                // helper lanes. Only expose the invocation's bit.
                auto helper=alu.ir.value("xor i1 "+(filtered ? wqm.survivor : covered_lane())+", true");
                auto bit=alu.ir.value("zext i1 "+helper+" to i32");
                if (quad_coverage_branch) helper_masks.insert(bit);
                compare_masks[i.dst]={bit,false};
                broken_compare_masks.erase(i.dst);
                alu.write(i.dst,{}); alu.write(i.dst+1,{}); alu.write(128,{});
                compare_scc_unknown=true;
                mask_release.claimed=true;
                return;
            }
        }
        const bool short_mask = stage.wave32 && i.name == "s_mov_b32";
        const bool move_exec = pixel && (short_mask || i.name == "s_mov_b64") && (i.dst == 126 || i.src[0] == 126);
        const bool intersect_coverage = pixel && !stage.wave32 && i.name == "s_and_b64" &&
            i.dst == 126 && (i.src[0] == 126 || i.src[1] == 126);
        if (intersect_coverage && whole_quad && !exact_after_wqm && alu.graphics_predicate.empty() &&
            terminal_mask != program.code.rend() && terminal_mask->pc == pc) {
            const unsigned source = i.src[i.src[0] == 126 ? 1 : 0];
            const auto tag = alu.graphics_registers.find(512 + source);
            if (invariant_entry_masks.count(source) || (tag != alu.graphics_registers.end() && tag->second == "0")) {
                // The suffix observes only this invocation's values. The
                // hardware already excludes helpers from the color writes.
                alu.write(128,{});
                return;
            }
        }
        if (intersect_coverage && !exact_sample_region) {
            // EXEC & saved coverage. In whole-quad mode it leaves for exact coverage, and lanes a
            // kill removed stay out of both. In exact mode, or with no whole-quad entry, EXEC is
            // already within the coverage. A pair tagged "0" holds the covered lanes when it was
            // saved, a superset of the lanes alive now.
            const unsigned source = i.src[i.src[0] == 126 ? 1 : 0];
            const auto tag = alu.graphics_registers.find(512 + source);
            const bool entry = invariant_entry_masks.count(source) ||
                (tag != alu.graphics_registers.end() && tag->second == "0");
            const bool exact = exact_after_wqm && !covered.empty() && alu.graphics_predicate == covered &&
                (straight || pc < prologue_end || exact_in_tail);
            const bool tail = straight || pc < prologue_end || pc >= exact_tail;
            if (entry && whole_quad && !exact_after_wqm && alu.graphics_predicate.empty() && tail) {
                exact_in_tail = !straight && pc >= prologue_end;
                enter_exact(pc);
                alu.write(128,{});
                return;
            }
            if (entry && (exact || (!whole_quad && alu.graphics_predicate.empty()))) {
                alu.write(128,{});
                return;
            }
        }
        if (move_exec && i.dst == 126 && pc >= prologue_end && !entry_backedge && whole_quad &&
            alu.graphics_predicate.empty() && terminal_mask != program.code.rend() && terminal_mask->pc == pc) {
            const auto tag = alu.graphics_registers.find(512 + i.src[0]);
            if (tag == alu.graphics_registers.end() || tag->second != "0")
                refuse(pc,"terminal pixel export requires saved entry coverage");
            return;
        }
        if (pixel && pc >= prologue_end && (regions.sample_begins.count(pc) || regions.sample_ends.count(pc))) {
            const bool begin = regions.sample_begins.count(pc) != 0;
            const auto saved = alu.graphics_registers.find(512 + i.src[0]);
            if (!whole_quad || saved == alu.graphics_registers.end() || saved->second != (begin ? "0" : "1") ||
                (begin ? !alu.graphics_predicate.empty() : !exact_sample_region))
                refuse(pc,"unproven EXEC for a conditional sample");
            exact_after_wqm = alu.exact_pixel_entry = exact_sample_region = begin;
            if (begin) {
                // Run read-only sampling with the quad intact for derivatives,
                // then merge only the writes made under the guest coverage.
                alu.graphics_predicate = coverage_predicate = covered_lane();
            } else {
                alu.graphics_predicate.clear();
                coverage_predicate.clear();
            }
            return;
        }
        if (!straight && pc >= prologue_end && exact_after_wqm && !exact_sample_region && !exact_in_tail)
            refuse(pc, "exact pixel mask crosses a control-flow edge");
        const bool wqm_arm_anchor = regions.wqm_arm_anchors.count(pc) != 0;
        if (move_exec && (short_mask ? i.dst <= 105 : i.dst <= 104 && !(i.dst & 1)) &&
            i.src[0] == 126 && (wqm_arm_anchor || (GraphicsMaskRegions::exec_mask_copy(i) && proven_acyclic_exec()) ||
             (alu.graphics_predicate.empty() && (pc < prologue_end || waterfalls.saves.count(pc) ||
              ((short_mask || !stage.wave32) && uniform_exec_cfg && exec_bit_available()))))) {
            if (wqm_arm_anchor && (exact_after_wqm || !alu.graphics_predicate.empty()))
                refuse(pc,"WQM arm save requires unpartitioned pixel EXEC");
            saved_exec[i.dst] = whole_quad && !exact_after_wqm;
            if (alu.pixel_heap_slot_map && !stage.wave32 && !whole_quad && pc<prologue_end) {
                // Looped PS lowering materializes only numeric PHIs. Prove
                // the original coverage pair remains an invariant tag.
                auto clobbered=[&](unsigned dest,unsigned width) {
                    return width && dest<i.dst+2 && i.dst<dest+width;
                };
                auto later=program.code.begin()+program.at.at(pc)+1;
                if (std::none_of(later,program.code.end(),[&](const Inst &op) {
                    if (op.pc == wqm.kill_filter && i.dst == wqm.kill_coverage) return false;
                    const auto carry=carry_destination(op);
                    return clobbered(op.dst,GraphicsMaskRegions::scalar_width(op)) ||
                        (carry && clobbered(*carry,2));
                })) invariant_entry_masks.insert(i.dst);
            }
            // Numeric use of either half needs actual wave-mask lowering.
            alu.write(i.dst,{});
            if (!short_mask) alu.write(i.dst+1,{});
            alu.write(512+i.dst, saved_exec.at(i.dst) ? "1" : "0");
            mask_release.saved_exec = true;
            return;
        }
        if (move_exec && !stage.wave32 && i.dst == 126 && i.src[0] <= 104 && !(i.src[0] & 1) &&
            proven_acyclic_exec()) {
            const auto tag = alu.graphics_registers.find(512 + i.src[0]);
            if (tag != alu.graphics_registers.end() && tag->second == (whole_quad && !exact_after_wqm ? "1" : "0"))
                return; // The reaching pair saves the current EXEC.
        }
        if (move_exec && i.dst == 126 && pc < prologue_end && saved_exec.count(i.src[0]) &&
            alu.graphics_registers.count(512 + i.src[0])) {
            exact_after_wqm = whole_quad && !saved_exec.at(i.src[0]);
            if (exact_after_wqm) {
                enter_exact(pc);
            } else {
                alu.graphics_predicate.clear();
                coverage_predicate.clear();
                alu.exact_pixel_entry = false;
            }
            return;
        }
        if (i.enc == Encoding::Sop1 || i.enc == Encoding::Sop2 || i.enc == Encoding::Sopk ||
            i.enc == Encoding::Smem || i.enc == Encoding::Vop3 || i.enc == Encoding::Vop1) {
            // Invalidate both halves of a saved mask when scalar code reuses them.
            const unsigned width = i.enc == Encoding::Smem ? memory_count(i) :
                i.name.find("_b64") != Name::npos ? 2 : 1;
            if (i.dst<128)
                for (auto it=saved_exec.begin(); it!=saved_exec.end();)
                    if (i.dst<it->first+(stage.wave32 ? 1u : 2u) && it->first<i.dst+width) it=saved_exec.erase(it);
                    else ++it;
        }
        if (pixel && (i.name == "v_writelane_b32" || i.name == "v_readlane_b32")) {
            // WRITELANE ignores EXEC. A per-invocation SSA value is equivalent
            // only when the scalar is common to the participating guest wave.
            if (!uniform_exec_cfg || (!straight && quad_coverage_branch) || !exec_bit_available() ||
                !alu.graphics_predicate.empty() || exact_after_wqm || has_full_wave_island)
                refuse(pc, "pixel lane spill requires unpartitioned execution");
            if (i.enc != Encoding::Vop3 || i.dpp_control || i.subword || i.abs || i.neg ||
                i.scale || i.clamp || (i.a & 0x7800u) || i.src[2])
                refuse(pc, "unsupported pixel lane spill encoding");
            const auto lane = source(i, i.src[1], state);
            if ((i.src[1] >= 106 && !constant32(i, i.src[1])) ||
                lane.type != Symbol::Type::constant || lane.value >= 32)
                refuse(pc, "pixel lane spill needs a constant lane below 32");
            const bool reading = i.name == "v_readlane_b32";
            const unsigned vector = reading ? i.src[0] : i.dst;
            if (vector < 256 || vector >= 512 || (reading && i.dst >= 106))
                refuse(pc, "pixel lane spill needs a VGPR and ordinary SGPR");
            if (vector < 256 + alu.pixel_entry_vgprs || ordinary_vectors[vector-256])
                refuse(pc, "pixel spill VGPR also used as a vector");
            spill_vectors.set(vector-256);
            const auto slot = std::make_pair(vector, lane.value);
            if (reading) {
                auto saved = pixel_spills.find(slot);
                if (saved == pixel_spills.end())
                    refuse(pc, "unwritten pixel lane spill slot in this block");
                alu.write(i.dst, saved->second);
            } else {
                const auto value = source(i, i.src[0], state);
                if ((i.src[0] >= 106 && !constant32(i, i.src[0])) ||
                    (value.type != Symbol::Type::unknown && value.type != Symbol::Type::constant &&
                     value.type != Symbol::Type::masked))
                    refuse(pc, "pixel lane spill needs a numeric scalar source");
                const auto scalar = alu.operand32(i, i.src[0]);
                if (alu.ir.dependencies[scalar].any())
                    refuse(pc, "pixel lane spill needs a wave-uniform scalar");
                pixel_spills[slot] = scalar;
            }
            scalar_entry = false;
            return;
        }
        // A plain compare or select is the whole-quad tail's per-lane predicate.
        // Other exact-mask operations stay refused.
        const bool exact_mask_select = pixel && whole_quad && exact_after_wqm && !i.dpp_control && !i.subword &&
            !i.scale && !i.clamp && !i.abs && !i.neg &&
            ((i.enc == Encoding::Vopc && i.name.size() >= 6 && i.name.substr(0, 6) == "v_cmp_" &&
              i.name.find("class") == std::string_view::npos) ||
             i.name == "v_cndmask_b32");
        if (exact_after_wqm && !live_suffix && !exact_mask_select && i.enc != Encoding::Smem && i.enc != Encoding::Sopp &&
            i.enc != Encoding::Sop1 && i.enc != Encoding::Sop2 && i.enc != Encoding::Sopk &&
            i.enc != Encoding::Export &&
            !(i.name == "v_mov_b32" && i.dst >= 256 && !i.dpp_control && !i.subword) &&
            !(i.enc==Encoding::Image && (i.op==0 || (i.op>=0x20 && i.op<=0x3f))) &&
            !(i.name == "buffer_atomic_add" && !(i.a & 0x2000)))
            refuse(pc,"unsupported exact-mask operation after whole-quad entry");
        // Desktop interpolation supplies the primitive. Initializing M0
        // from the proven guest primitive mask leaves entry EXEC intact.
        if (pixel && i.name == "s_mov_b32" && i.dst == 124 && i.src[0] < 106 &&
            state[i.src[0]].type == Symbol::Type::primitive_mask)
            return;
        if ((i.name == "s_wqm_b32" || i.name == "s_wqm_b64") && i.dst == 126 && i.src[0] == 126) {
            if (!stage.wave32 && i.name == "s_wqm_b32")
                refuse(pc, "whole-quad operation affects only half of the guest EXEC mask");
            if (!pixel || pc >= prologue_end || !scalar_entry || whole_quad)
                refuse(pc, "whole-quad mode requires an unmodified pixel entry mask");
            whole_quad = true;
            alu.graphics_registers[128] = {}; // SCC describes the physical wave mask.
            return;
        }
        if (i.branch() || !((i.enc == Encoding::Sop1 || i.enc == Encoding::Sop2 || i.enc == Encoding::Smem ||
                             i.enc == Encoding::Sopk) && i.dst < 106) &&
            i.name != "v_nop" && i.name != "s_nop" && i.name != "s_clause" &&
            i.name != "s_setprio" && i.name != "s_inst_prefetch" && i.name != "s_waitcnt")
            scalar_entry = false;
        if (compare_scc_unknown && (i.name == "s_cselect_b32" || i.name == "s_cselect_b64") &&
            alu.graphics_registers[128].empty())
            refuse(pc, "SCC read without an established wave-wide nonzero result");
        const bool loop_exec_active = loop_exec.enabled && alu.ir.loop_dependencies;
        // PCs are word-aligned. Use the next synthetic register for the
        // wave-wide nonempty bit, independent of this invocation's lane bit.
        if (loop_exec_active && selects_exec_or_zero(i)) {
            if (!alu.graphics_predicate.empty() || exact_after_wqm || pc < loop_exec.wqm)
                refuse(pc, "loop EXEC select requires unpartitioned coverage");
            const auto scc = alu.read(128);
            loop_exec_selects.emplace_back(pc, scc);
            alu.write(i.dst, {});
            alu.write(i.dst + 1, {});
            alu.write(1024 + pc, alu.select(alu.cmp("ne", scc, "0"), exec_bit(), "0"));
            alu.write(1025 + pc, scc);
            return;
        }
        if (loop_exec_active && loop_exec.saves.count(pc)) {
            const auto def = selected_exec_definition(state, i.src[0]);
            if (!def) refuse(pc, "loop SAVEEXEC requires a reaching EXEC select");
            // The following uniform branch skips all vector work when EXEC
            // is empty. On its other edge the incoming EXEC is intact.
            alu.write(i.dst, {});
            alu.write(i.dst + 1, {});
            alu.write(128, alu.read(1025 + *def));
            return;
        }
        if (loop_exec_active && loop_exec.restores.count(pc)) {
            if (i.name == "s_or_b64") alu.write(128, "1");
            return;
        }
        if (i.dpp_control) {
            if (i.mirror_mask())
                refuse(pc, i.mirror_mask() == 7 ? "DPP half-row mirror requires a proven eight-lane pixel layout"
                                                : "DPP row mirror requires a proven sixteen-lane pixel layout");
            // In whole-quad mode all four possible sources participate. At
            // exact coverage the desktop helper's VGPR contents are unproven.
            if (i.dpp_fetch_inactive && (!whole_quad || exact_after_wqm))
                refuse(pc, "DPP fetch-inactive source requires a proven whole quad");
            if (!whole_quad || exact_after_wqm)
                refuse(pc, "pixel quad permutation without whole-quad entry");
            if (i.enc == Encoding::QuadCompare) {
                if (!pixel || !alu.graphics_predicate.empty())
                    refuse(pc,"DPP compare requires all four source lanes");
                const auto first = graphics.quad_source(i);
                const auto pred = alu.comparison(i,first,alu.operand32(i,i.src[1]));
                alu.write(106,alu.ir.value("zext i1 "+pred+" to i32"));
                if (!stage.wave32) alu.write(107,{});
                return;
            }
            const auto op = alu_rules.find(i.name);
            if (i.name != "v_mov_b32" && (op == alu_rules.end() || op->second.arity > 2))
                refuse(pc, "unsupported DPP arithmetic");
            if (i.enc == Encoding::Vop1 && (i.neg & 2 || i.abs & 2))
                refuse(pc, "unexpected second DPP source modifier");
            const bool coverage_swap=quad_coverage_branch && i.name=="v_mov_b32" && i.src[0]>=256 &&
                !i.abs && !i.neg && !i.clamp && !i.scale && !i.subword &&
                i.dpp_row_mask==15 && i.dpp_bank_mask==15 && alu.graphics_predicate.empty();
            const auto original=coverage_swap ? alu.read(i.src[0]) : string{};
            auto first = graphics.quad_source(i);
            alu.arithmetic(i, state, &first);
            if (coverage_swap && *i.dpp_control==0xb1 && helper_values.count(original))
                horizontal_peer.emplace(alu.read(i.dst),original);
            if (coverage_swap && *i.dpp_control==0x4e && horizontal_counts.count(original))
                vertical_peer.emplace(alu.read(i.dst),original);
            return;
        }
        if (i.enc == Encoding::FixedSetup) {
            if (pixel || !straight) refuse(pc,"inline vertex fetch requires a straight-line VS");
            for (unsigned r = i.dst; r < i.dst + i.op; ++r) alu.write(r, {});
            if (i.next - pc == 8 && i.op == 1) alu.write(128, {}); // BFE sets SCC.
            return;
        }
        if (i.enc == Encoding::FixedFetch) {
            if (pixel || !straight) refuse(pc,"inline vertex fetch requires a straight-line VS");
            const auto &inputs = alu.ir.inputs;
            auto prior = std::find_if(inputs.begin(), inputs.end(), [&](const auto &r) {
                return r.name == "X2W_RAW_VERTEX" && r.semantic_index == i.literal;
            });
            unsigned row = prior != inputs.end() ? prior->row : static_cast<unsigned>(inputs.size());
            const auto id = graphics.row(true, "X2W_RAW_VERTEX", i.literal, 0, i.a ? 9 : 5,
                                         row, (1u << i.op) - 1, 0);
            for (unsigned c = 0; c < i.op; ++c) alu.write(i.dst + c, graphics.load(id, c));
            emitter.result.vertex_fetch=true;
            return;
        }
        if (i.enc == Encoding::Fetch) {
            if (pixel)
                refuse(pc, "vertex fetch call in a pixel shader");
            if (std::any_of(program.code.begin(),program.code.begin()+program.at.at(pc),
                            [](const Inst &prefix) { return prefix.name != "v_nop"; }))
                refuse(pc, "vertex fetch call outside the entry");
            // The stream fetch ABI supplies each declared input VGPR through
            // the input assembler. Its return address is opaque to guest ALU.
            if (stage.attributes.empty())
                refuse(pc, "vertex fetch call without fetch records");
            std::bitset<256> destinations;
            for (const auto &a : stage.attributes) {
                if (a.usage != 6 || !a.location || a.last_component > 3 || (a.mask >> a.last_component) != 1 ||
                    a.location + a.last_component >= 256)
                    refuse(pc, "invalid vertex fetch record");
                for (unsigned j = 0; j <= a.last_component; ++j) {
                    if (destinations.test(a.location + j))
                        refuse(pc, "overlapping vertex fetch destinations");
                    destinations.set(a.location + j);
                }
            }
            emitter.result.vertex_fetch = true;
            for (unsigned r : {4u, 5u}) {
                alu.graphics_registers[r] = {};
                graphics.overwritten_inputs.insert(r);
            }
            return;
        }
        if (i.enc == Encoding::Export) {
            graphics.emit_export(i.a, i.b);
            return;
        }
        if (i.enc == Encoding::Interp) {
            ordinary_vector_use(256 + ((i.a >> 18) & 255));
            graphics.interpolate(i.a);
            return;
        }
        // Desktop DXIL cannot access the guest flat scratch base. The
        // initialization is inert while scratch accesses remain unsupported.
        if (pixel && (i.a==0xba80f814 || i.a==0xba80f815 ||
            (i.name=="s_mov_b32" && i.dst==125))) return;
        if (i.name == "s_nop" || i.name == "v_nop" || i.name == "s_setprio" || i.name == "s_clause" || i.name == "s_inst_prefetch" ||
            i.name == "s_waitcnt")
            return;
        if (i.enc == Encoding::Vopc && i.dst <= 106 && i.name.substr(0, 6) == "v_cmp_" && !i.scale && !i.clamp) {
            // Keep the invocation bit for CNDMASK and predicated regions.
            // A whole-wave VCC branch also requires a uniform condition.
            auto pred = alu.comparison(i);
            const bool integer_eq = i.name == "v_cmp_eq_i32" || i.name == "v_cmp_eq_u32";
            const bool integer_ne = i.name == "v_cmp_ne_i32" || i.name == "v_cmp_ne_u32";
            const bool self_compare = pixel && !alu.ir.loop_dependencies && !i.subword &&
                i.src[0] == i.src[1] && (integer_eq || integer_ne);
            if (self_compare) pred = integer_eq ? "true" : "false";
            if (!alu.graphics_predicate.empty())
                pred = alu.ir.value("and i1 " + alu.graphics_predicate + ", " + pred);
            auto bit = alu.ir.value("zext i1 " + pred + " to i32");
            if (i.dst == 106) {
                alu.write(106,bit);
                alu.write(1024+pc,bit); // A SAVEEXEC mask expression may name this compare.
                if (quad_coverage_branch && i.name=="v_cmp_ne_u32" && !i.subword && !i.abs && !i.neg &&
                    i.src[0]>=256 && i.src[1]>=256 && alu.graphics_predicate.empty()) {
                    const auto left=alu.read(i.src[0]), right=alu.read(i.src[1]);
                    auto matches=[&](const string &a,const string &b) {
                        const auto pair=negative_peer.find(b);
                        return pair!=negative_peer.end() && pair->second==a;
                    };
                    if (matches(left,right) || matches(right,left)) quad_votes.insert(bit);
                }
            }
            else {
                alu.write(i.dst,{});
                if (!stage.wave32) alu.write(i.dst+1,{});
                alu.write(1024+pc,bit);
                if (pixel && i.dst <= 104 && !(i.dst & 1)) {
                    compare_masks[i.dst] = {bit, alu.ir.dependencies[bit].none()};
                    broken_compare_masks.erase(i.dst);
                    mask_release.claimed = true;
                }
            }
            if (i.dst == 106 && alu.graphics_predicate.empty() &&
                (self_compare || (uniform_operand(i.src[0]) && uniform_operand(i.src[1]))) &&
                alu.ir.dependencies[bit].none()) uniform_vcc_values.insert(bit);
            return;
        }
        auto selected_exec_bit = [&](unsigned src) -> string {
            if (stage.wave32 || src > 104 || (src & 1)) return {};
            const auto found = alu.graphics_registers.find(selected_exec_bit_base + src);
            return found != alu.graphics_registers.end() ? found->second : string{};
        };
        auto compare_mask_bit = [&](unsigned src) -> std::optional<CompareMaskBit> {
            if (src > 104 || (src & 1))
                return std::nullopt;
            if (broken_compare_masks.count(src))
                refuse(pc, "compare mask half overwritten");
            if (auto bit = selected_exec_bit(src); !bit.empty())
                return CompareMaskBit{bit, alu.ir.dependencies[bit].none()};
            if (loop_exec_active)
                if (auto def = selected_exec_definition(state, src))
                    return CompareMaskBit{alu.read(1024 + *def), false};
            if (auto found = compare_masks.find(src); found != compare_masks.end())
                return found->second;
            if (auto saved = saved_exec_bit(src)) return saved;
            const auto &low = state[src];
            const bool tagged = low.type == Symbol::Type::lane_mask || low.type == Symbol::Type::uniform_mask;
            if (tagged && !low.offset && (stage.wave32 || state[src + 1] == Symbol{low.type, low.value, 1})) {
                auto bit = alu.read(1024 + low.value);
                CompareMaskBit saved{bit, alu.ir.dependencies[bit].none()};
                compare_masks[src] = saved;
                return saved;
            }
            return std::nullopt;
        };
        if (i.name == "v_cndmask_b32" && !((i.abs | i.neg) & 4) &&
            (i.wide || !(i.abs | i.neg)) && !i.scale && !i.clamp) {
            if (i.wide && (i.a & 0x7800)) refuse(pc,"unsupported graphics CNDMASK operand selection");
            auto operand = [&](unsigned j) {
                auto value = alu.operand32(i, i.src[j]);
                if (i.abs & (1u << j)) value = alu.ir.binary("and", value, "2147483647");
                if (i.neg & (1u << j)) value = alu.ir.binary("xor", value, "2147483648");
                return i.subword ? alu.subword(value, i.src_select[j], i.src_sext[j]) : value;
            };
            auto a = operand(0), b = operand(1);
            string mask;
            if (exec_bit_available() && i.src[2] == 126)
                mask = exec_bit();
            else if (pixel && (!stage.wave32 || in_compare_tail())) {
                if (auto tracked = compare_mask_bit(i.src[2])) mask = tracked->bit;
            }
            if (mask.empty() && stage.wave32) {
                if (auto saved = saved_exec_bit(i.src[2])) mask = saved->bit;
            }
            if (mask.empty())
                mask = alu.graphics_lane_mask(i,state,i.src[2],"unproven graphics CNDMASK source");
            alu.vector_write(i.dst, alu.place_subword(i, alu.select(alu.cmp("ne",mask,"0"), b, a)));
            if (!i.subword && a=="0" && b=="1" && helper_masks.count(mask) && alu.graphics_predicate.empty())
                helper_values.insert(alu.read(i.dst));
            return;
        }
        if (i.name == "v_readfirstlane_b32" && i.dst < 106 && i.src[0] >= 256 &&
            !i.subword && !i.scale && !i.clamp && !i.abs && !i.neg && alu.graphics_predicate.empty()) {
            auto value = alu.read(i.src[0]);
            // A loop value has its dependencies only after every backedge is emitted.
            if (pixel && alu.ir.loop_dependencies)
                loop_first_lane_reads.emplace_back(pc,value);
            else if (!uniform_vector_values.count(value))
                refuse(pc,"graphics readfirstlane requires a wave-uniform reaching value");
            alu.write(i.dst,value);
            return;
        }
        const bool mask_logic = i.name == "s_and_b64" || i.name == "s_or_b64" ||
                                i.name == "s_xor_b64" || i.name == "s_andn2_b64";
        const bool reads_exec = i.src[0] == 126 || i.src[1] == 126;
        const bool sgpr_pair = i.dst <= 104 && !(i.dst & 1);
        if (loop_exec_active && (sgpr_pair || i.dst == 106)) {
            if (auto def = intersects_selected_exec(i, state)) {
                // In this CFG the selected mask is already a subset of
                // current EXEC. SCC and VCC branches test the wave-wide bit.
                const auto bit = alu.read(1024 + *def);
                const auto nonempty = alu.read(1025 + *def);
                if (i.dst == 106) {
                    alu.write(106, bit);
                    loop_vcc_nonempty[bit] = nonempty;
                } else {
                    alu.write(i.dst, {});
                    alu.write(1024 + pc, bit);
                    alu.write(1025 + pc, nonempty);
                }
                alu.write(i.dst + 1, {});
                alu.write(128, nonempty);
                return;
            }
        }
        if (!stage.wave32 && exec_bit_available() && reads_exec &&
            mask_logic && (sgpr_pair || (i.dst == 106 && i.name == "s_and_b64"))) {
            const auto other = i.src[i.src[0] == 126 ? 1 : 0];
            const auto active = exec_bit();
            std::optional<CompareMaskBit> input;
            if (other == 126) input = CompareMaskBit{active, active == "1"};
            else if (other == 106) {
                auto vcc = alu.graphics_registers.find(106);
                if (vcc != alu.graphics_registers.end() && !vcc->second.empty())
                    input = CompareMaskBit{vcc->second, uniform_vcc_values.count(vcc->second) != 0};
            } else input = compare_mask_bit(other);
            if (!input)
                refuse(pc, "EXEC combine needs a proven lane mask");
            const bool exec_first = i.src[0] == 126;
            const auto &left = exec_first ? active : input->bit;
            const auto &right = exec_first ? input->bit : active;
            const auto bit = i.name == "s_andn2_b64" ? alu.ir.binary("and", left, alu.ir.binary("xor", right, "1")) :
                alu.ir.binary(i.name == "s_and_b64" ? "and" : i.name == "s_or_b64" ? "or" : "xor", left, right);
            // Preserve the existing WQM reduction for a proven uniform AND
            // transferred between VCC and an SGPR pair. The VCC self-mask
            // only establishes a per-invocation result.
            const bool uniform = active == "1" && input->uniform;
            const bool known_scc = uniform && ((other == 106) != (i.dst == 106)) && i.name == "s_and_b64";
            if (i.dst == 106) {
                if (!uniform) alu.ir.dependencies[bit].set(128);
                else uniform_vcc_values.insert(bit);
                alu.write(106, bit);
            } else {
                compare_masks[i.dst] = {bit, uniform};
                broken_compare_masks.erase(i.dst);
                mask_release.claimed = true;
                alu.write(i.dst, {});
            }
            alu.write(i.dst+1, {});
            alu.write(128, known_scc ? bit : string{});
            compare_scc_unknown = !known_scc;
            return;
        }
        if (whole_quad && !exact_after_wqm && alu.graphics_predicate.empty() &&
            i.name=="s_and_b64" && i.dst==106 && (i.src[0]==126 || i.src[1]==126)) {
            const unsigned source=i.src[i.src[0]==126 ? 1 : 0];
            if (auto bit=compare_mask_bit(source)) {
                alu.write(106,bit->bit);
                alu.write(107,{});
                alu.write(128,bit->uniform ? bit->bit : string{});
                compare_scc_unknown=!bit->uniform;
                if (bit->uniform) uniform_vcc_values.insert(bit->bit);
                return;
            }
        }
        auto vcc_bit = [&]() -> std::optional<CompareMaskBit> {
            auto found = alu.graphics_registers.find(106);
            if (found == alu.graphics_registers.end() || found->second.empty())
                return std::nullopt;
            return CompareMaskBit{found->second, alu.ir.dependencies[found->second].none()};
        };
        if ((in_compare_tail() || (pixel && !stage.wave32)) && i.name == "s_mov_b64" && sgpr_pair && i.src[0] <= 104) {
            if (auto bit = selected_exec_bit(i.src[0]); !bit.empty()) {
                alu.write(i.dst, {});
                alu.write(i.dst + 1, {});
                alu.write(selected_exec_bit_base + i.dst, bit);
                mask_release.selected_exec = true;
                return;
            }
            const bool known = broken_compare_masks.count(i.src[0]) || compare_masks.count(i.src[0]) ||
                state[i.src[0]].type == Symbol::Type::lane_mask ||
                state[i.src[0]].type == Symbol::Type::uniform_mask ||
                (loop_exec_active && selected_exec_definition(state, i.src[0])) ||
                (exec_bit_available() && alu.graphics_registers.count(512 + i.src[0]));
            if (known) {
                if (broken_compare_masks.count(i.src[0])) {
                    broken_compare_masks.insert(i.dst);
                    compare_masks.erase(i.dst);
                    mask_release.claimed = true;
                } else if (auto bit = compare_mask_bit(i.src[0])) {
                    compare_masks[i.dst] = *bit;
                    broken_compare_masks.erase(i.dst);
                    mask_release.claimed = true;
                }
                alu.write(i.dst, {});
                alu.write(i.dst + 1, {});
                return;
            }
        }
        // A wave32 mask is one SGPR, so the odd register is not its high half.
        if (pixel && !stage.wave32 && i.name == "s_mov_b32" && i.dst <= 105) {
            const unsigned base = i.dst & ~1u;
            if (compare_masks.count(base) || broken_compare_masks.count(base) ||
                state[base].type == Symbol::Type::lane_mask || state[base].type == Symbol::Type::uniform_mask) {
                broken_compare_masks.insert(base);
                mask_release.claimed = true;
            }
        }
        const auto has_exec_snapshot = [&](unsigned src) {
            if (src > 104 || (src & 1)) return false;
            const auto tag = alu.graphics_registers.find(512 + src);
            return (tag != alu.graphics_registers.end() && (tag->second == "0" || tag->second == "1")) ||
                !selected_exec_bit(src).empty();
        };
        const bool exec_snapshot_and = i.name == "s_and_b64" && proven_acyclic_exec() &&
            (has_exec_snapshot(i.src[0]) || has_exec_snapshot(i.src[1]));
        if ((in_compare_tail() || exec_snapshot_and) &&
            (i.name == "s_and_b64" || i.name == "s_or_b64" || i.name == "s_andn2_b64") &&
            i.dst <= 104 && !(i.dst & 1) && i.src[0] != 126 && i.src[1] != 126) {
            auto resolve = [&](unsigned src) -> std::optional<CompareMaskBit> {
                return src == 106 ? vcc_bit() : compare_mask_bit(src);
            };
            auto left = resolve(i.src[0]);
            auto right = resolve(i.src[1]);
            if (left && right) {
                // s_andn2_b64 is S0 & ~S1. The operands are not interchangeable.
                string bit = i.name == "s_or_b64" ? alu.ir.binary("or", left->bit, right->bit) :
                    i.name == "s_and_b64" ? alu.ir.binary("and", left->bit, right->bit) :
                    alu.ir.binary("and", left->bit, alu.ir.binary("xor", right->bit, "1"));
                const bool uniform = left->uniform && right->uniform && alu.ir.dependencies[bit].none();
                compare_masks[i.dst] = {bit, uniform};
                broken_compare_masks.erase(i.dst);
                mask_release.claimed = true;
                alu.write(i.dst, {});
                alu.write(i.dst + 1, {});
                alu.write(1024 + pc, bit);
                if (uniform) {
                    alu.write(128, bit);
                    compare_scc_unknown = false;
                } else {
                    alu.write(128, {});
                    compare_scc_unknown = true;
                }
                return;
            }
            auto tracked = [&](unsigned src) {
                return src == 106 || (src <= 104 && !(src & 1) &&
                    (compare_masks.count(src) || broken_compare_masks.count(src)));
            };
            if (tracked(i.src[0]) && tracked(i.src[1]))
                refuse(pc, "compare mask is not a 64-bit lane mask");
        }
        if (whole_quad && !exact_after_wqm && alu.graphics_predicate.empty() &&
            i.name == "s_and_b64" && i.dst <= 104 && !(i.dst & 1) &&
            ((i.src[0] == 106 && i.src[1] == 126) || (i.src[1] == 106 && i.src[0] == 126))) {
            auto bit = alu.read(106);
            if (!uniform_vcc_values.count(bit))
                refuse(pc,"varying VCC requires a full-wave nonzero reduction");
            // An executing invocation belongs to a nonempty guest wave. For
            // a uniform comparison VCC & EXEC is nonzero iff its bit is set.
            // The numeric SGPR pair still depends on the actual wave mask.
            alu.write(i.dst, {}); alu.write(i.dst + 1, {}); alu.write(128,bit);
            return;
        }
        if (i.name == "s_cselect_b64" && i.dst == 106 &&
            (i.src[0] == 128 || i.src[0] == 193) && (i.src[1] == 128 || i.src[1] == 193)) {
            auto scc = alu.read(128);
            alu.write(106, alu.select(alu.cmp("ne",scc,"0"),i.src[0] == 193 ? "1" : "0",
                                     i.src[1] == 193 ? "1" : "0"));
            alu.write(107, {});
            return;
        }
        if (i.name == "s_cselect_b64" && i.dst <= 104 && !(i.dst & 1) &&
            (i.src[0] == 128 || i.src[0] == 193) && (i.src[1] == 128 || i.src[1] == 193)) {
            if (!regions.scalar_mask_selects.count(pc) || alu.ir.loop_dependencies)
                refuse(pc,"full scalar mask requires a reaching scalar SCC comparison");
            auto scc = alu.read(128);
            if (alu.ir.dependencies[scc].any())
                refuse(pc,"full scalar mask depends on a varying SCC");
            auto word = alu.select(alu.cmp("ne",scc,"0"),i.src[0] == 193 ? "4294967295" : "0",
                                   i.src[1] == 193 ? "4294967295" : "0");
            alu.write(i.dst,word); alu.write(i.dst+1,word);
            alu.write(1024+pc,word);
            return;
        }
        if (((i.enc == Encoding::Sop1 || i.enc == Encoding::Sop2 || i.enc == Encoding::Sopk) && i.dst >= 106) ||
            i.branch() || i.enc == Encoding::Sopp || i.enc == Encoding::Lds || i.enc == Encoding::Vopc ||
            i.name.find("exec") != Name::npos || i.name.find("lane") != Name::npos ||
            i.name.find("mbcnt") != Name::npos || i.name == "v_cndmask_b32")
            refuse(i.pc, "graphics wave or control-flow instruction");
        if (i.enc == Encoding::Smem || i.enc == Encoding::Mubuf) {
            if (i.name.find("atomic") != Name::npos) {
                // ponytail: branch splitting stays inside one guest block; general
                // graphics CFG edges would need to track the new predecessor labels.
                if (!pixel || i.name != "buffer_atomic_add" || (i.a & 0x2000) || !straight)
                    refuse(i.pc, "graphics buffer atomic requires a straight-line pixel raw DWORD add");
                if (whole_quad && !exact_after_wqm)
                    refuse(i.pc, "pixel atomic requires exact coverage after WQM");
                auto pred = covered_lane();
                if (!alu.graphics_predicate.empty())
                    pred = alu.ir.value("and i1 " + pred + ", " + alu.graphics_predicate);
                alu.buffer_atomic(i, state, pred);
                return;
            }
            alu.memory(i, state);
            if (i.name == "buffer_load_format" && (i.a & 0x3ffffu) == 0 && alu.graphics_predicate.empty()) {
                // A read-only uniform table entry and the literal element zero
                // supply the same bits to every active invocation.
                for (unsigned n = 0; n <= (i.op & 3); ++n) {
                    auto value = alu.read(256 + i.dst + n);
                    if (alu.ir.dependencies[value].none()) uniform_vector_values.insert(value);
                }
            }
        } else if (i.enc == Encoding::Image) {
            alu.image_io(i, state);
        } else {
            // SGPR values and inline constants are common to the wave.
            // Propagate that fact through pure vector arithmetic before a write
            // can replace an overlapping source. An FMAC also reads its dst.
            bool uniform_alu = false;
            auto rule = alu_rules.find(i.name);
            if (!alu.ir.loop_dependencies && alu.graphics_predicate.empty() &&
                !i.subword && !i.dpp8_selectors && GraphicsMaskRegions::local_alu(i) && rule != alu_rules.end()) {
                const bool mac = i.name == "v_fmac_f32";
                const unsigned count = mac || i.name == "v_fmamk_f32" || i.name == "v_fmaak_f32" ? 2 : rule->second.arity;
                uniform_alu = std::all_of(i.src.begin(),i.src.begin()+count,uniform_operand) &&
                    (!mac || uniform_operand(i.dst));
            }
            // Two complementary packed FMAs under the same EXEC define
            // the entire VGPR. Its incoming bits are dead when neither operation
            // also reads it as an explicit operand (Victory lower.rs: mixlo/mixhi).
            const bool low = i.name == "v_fma_mixlo_f16";
            if (pixel && (low || i.name == "v_fma_mixhi_f16") && alu.graphics_predicate.empty() &&
                !alu.graphics_registers.count(i.dst) && !graphics.partial.count(i.dst)) {
                for (size_t k = program.at.at(i.pc) + 1; k < program.code.size(); ++k) {
                    const auto &j = program.code[k];
                    if (std::find(j.src.begin(), j.src.end(), i.dst) != j.src.end())
                        break;
                    // A scheduled FP32 FMA accesses exactly three scalar-width
                    // sources and one destination. It cannot change EXEC.
                    if ((j.name == "v_fma_f32" || j.name == "v_fma_mixlo_f16" ||
                         j.name == "v_fma_mixhi_f16" || j.name == "v_mul_f32" || j.name == "s_waitcnt") && j.dst != i.dst)
                        continue;
                    if (j.dst == i.dst && j.name == (low ? "v_fma_mixhi_f16" : "v_fma_mixlo_f16") &&
                        std::find(i.src.begin(), i.src.end(), i.dst) == i.src.end())
                        alu.graphics_registers.emplace(i.dst, "0");
                    break;
                }
            }
            std::optional<IndexRange> heap_range;
            if (pixel && !waterfalls.accesses.empty() && alu.graphics_predicate.empty() && !i.subword &&
                !i.abs && !i.neg && !i.clamp && !i.scale && !i.dpp_control &&
                (i.name=="v_and_b32" || i.name=="v_or_b32" || i.name=="v_lshlrev_b32")) {
                for (unsigned n=0;n<2;++n) {
                    auto scalar=source(i,i.src[n],state);
                    if (scalar.type!=Symbol::Type::constant) continue;
                    unsigned c=scalar.value;
                    if (i.name=="v_and_b32") heap_range=IndexRange{0,c,~c};
                    else if (auto in=heap_ranges.find(alu.operand32(i,i.src[1-n]));in!=heap_ranges.end()) {
                        const auto r=in->second;
                        if (i.name=="v_or_b32" && (r.zero_bits & c)==c)
                            heap_range=IndexRange{r.first|c,r.last|c,r.zero_bits & ~c};
                        if (i.name=="v_lshlrev_b32" && n==0 && c<32 && r.last<=(UINT_MAX>>c))
                            heap_range=IndexRange{r.first<<c,r.last<<c,(r.zero_bits<<c)|((1u<<c)-1)};
                    }
                }
            }
            string horizontal_sum_source, negative_sum_source;
            if (quad_coverage_branch && !i.subword && !i.abs && !i.neg && !i.clamp && !i.scale &&
                alu.graphics_predicate.empty()) {
                if (i.name=="v_add_nc_u32" && i.src[0]>=256 && i.src[1]>=256) {
                    const auto left=alu.read(i.src[0]), right=alu.read(i.src[1]);
                    auto matches=[&](const string &a,const string &b) {
                        const auto peer=horizontal_peer.find(b);
                        return peer!=horizontal_peer.end() && peer->second==a;
                    };
                    if (matches(left,right) || matches(right,left)) horizontal_sum_source=left;
                }
                if (i.name=="v_sub_nc_u32" && constant32(i,i.src[0])==0u && i.src[1]>=256) {
                    const auto peer=vertical_peer.find(alu.read(i.src[1]));
                    if (peer!=vertical_peer.end()) negative_sum_source=peer->second;
                }
            }
            const bool fold_integer = pixel && !alu.ir.loop_dependencies && alu.graphics_predicate.empty() &&
                !i.subword && !i.dpp_control && !i.dpp8_selectors && !i.abs && !i.neg && !i.scale && !i.clamp &&
                !(i.wide && (i.a & 0x7800));
            const bool and_zero = fold_integer && i.name == "v_and_b32" &&
                (constant32(i, i.src[0]) == 0u || constant32(i, i.src[1]) == 0u);
            alu.arithmetic(i, state);
            if (and_zero) alu.write(i.dst, "0");
            if (fold_integer && i.enc == Encoding::Sopc && i.src[0] == i.src[1]) {
                if (i.name == "s_cmp_eq_i32" || i.name == "s_cmp_eq_u32") alu.write(128, "1");
                if (i.name == "s_cmp_lg_i32" || i.name == "s_cmp_lg_u32") alu.write(128, "0");
            }
            if (!horizontal_sum_source.empty()) horizontal_counts.insert(alu.read(i.dst));
            if (!negative_sum_source.empty()) negative_peer.emplace(alu.read(i.dst),negative_sum_source);
            if (heap_range) heap_ranges[alu.read(i.dst)]=*heap_range;
            const bool uniform_conversion = pixel && !alu.ir.loop_dependencies && alu.graphics_predicate.empty() &&
                !i.dpp_control && !i.subword &&
                ((straight && i.name=="v_cvt_i32_f32" && i.src[0]<=105) ||
                 (i.name=="v_cvt_f32_f16" && scalar_operand(i.src[0])) ||
                 (i.name=="v_fma_mix_f32" && std::all_of(i.src.begin(),i.src.end(),scalar_operand)));
            if (uniform_alu || and_zero || uniform_conversion || (pixel && i.name == "v_med3_f32" && alu.graphics_predicate.empty() &&
                std::all_of(i.src.begin(), i.src.end(), scalar_operand))) {
                auto value = alu.read(i.dst);
                if (alu.ir.dependencies[value].none()) uniform_vector_values.insert(value);
            }
        }
    };
    auto blocks = graphics_blocks(program, regions, loop_exec);
    if (!regions.pixel_arm_boundaries.empty()) {
        // Descriptor identities can bypass numeric SSA reads. Prove them on
        // the lowered edges and expire them at the same boundaries as SGPRs.
        std::map<unsigned, const std::vector<unsigned> *> block_exits;
        for (const auto &[label, block] : blocks)
            block_exits.emplace(program.code[block.end-1].pc,&block.successors);
        trace_symbols(program, 0, initial, [&](const Inst &i, const State &state) {
            auto after=transfer(i,state,!stage.wave32,true,false,true);
            if (auto dead = waterfalls.poisoned.find(i.pc); dead != waterfalls.poisoned.end())
                for (unsigned r : dead->second) after[r] = {};
            if (regions.pixel_arm_boundaries.count(i.pc))
                for (unsigned r : regions.expired.at(i.pc)) {
                    if (r==128) after.scc={};
                    else after[r]={};
                }
            return after;
        }, [&](const Inst &i, const auto &merge) {
            if (auto exit=block_exits.find(i.pc); exit!=block_exits.end()) {
                for (unsigned target : *exit->second) merge(program.at.at(target));
            } else {
                merge(program.at.at(i.next));
            }
        });
    }
    for (const auto &entry : blocks)
        block_entries.insert(entry.first);
    std::map<unsigned, std::vector<GraphicsEdge>> edges;
    std::vector<unsigned> ready;
    if (!blocks.at(0).predecessors)
        ready.push_back(0);
    std::vector<unsigned> order;
    while (!ready.empty()) {
        unsigned label = ready.back();
        ready.pop_back();
        order.push_back(label);
        for (auto next : blocks.at(label).successors)
            if (!--blocks.at(next).predecessors)
                ready.push_back(next);
    }
    if (order.size() != blocks.size()) {
        if (regions.structured_pixel || regions.lane_branches.size()!=regions.pixel_readonly_branches.size())
            refuse(0, "structured graphics EXEC arms require an acyclic graph");
        emit_graphics_loops(graphics, program, blocks, regions, quad_votes, loop_exec, loop_vcc_nonempty, instruction);
        for (const auto &[pc, scc] : loop_exec_selects)
            if (alu.ir.dependencies[scc].any() || emitter.result.pixel_quad_coverage_branch || emitter.uav != first_uav)
                refuse(pc, "loop EXEC select requires a wave-uniform reaching SCC");
        // Every loop branch passed the varying check, so a value without a stage input is the
        // same in all lanes. A quad vote or a view the stage may write carries no dependency.
        for (const auto &[pc, value] : loop_first_lane_reads)
            if (alu.ir.dependencies[value].any() || emitter.result.pixel_quad_coverage_branch || emitter.uav != first_uav)
                refuse(pc, "graphics readfirstlane requires a wave-uniform reaching value");
    } else {
        alu.ir.body << "  br label %g0\n";
        std::optional<std::map<unsigned, unsigned>> final_exports;
        for (unsigned label : order) {
            auto &block = blocks.at(label);
            alu.ir.body << "g" << label << ":\n";
            graphics.pc = label;
            if (label) {
                const auto vcc_skip = vcc_skip_joins.find(label);
                join_graphics(graphics, edges.at(label), regions,
                              vcc_skip == vcc_skip_joins.end() ? nullptr : &vcc_skip->second);
                edges.erase(label);
            }
            for (size_t k = block.begin; k < block.end; ++k) {
                const auto &i = program.code[k];
                if (!i.branch() && i.name != "s_endpgm") {
                    instruction(i, program.before[k]);
                    if (regions.pixel_cmpx_ends.count(i.pc)) alu.graphics_predicate.clear();
                }
            }
            const auto &last = program.code[block.end - 1];
            if (regions.structured_pixel && !alu.graphics_predicate.empty())
                refuse(last.pc,"inline pixel EXEC mask crosses a control-flow edge");
            alu.graphics_pc = last.pc;
            if (!block.successors.empty()) {
                // Each predecessor must carry the value for covered and helper
                // lanes before its definitions become incoming phi operands.
                while (!alu.guarded_ij.empty()) alu.materialize_ij(alu.guarded_ij.begin()->first);
            }
            if (block.successors.empty()) {
                if (graphics.exported.empty() || (!pixel && !graphics.exported.count(12)) ||
                    (final_exports && *final_exports != graphics.exported))
                    refuse(last.pc, "incomplete or inconsistent terminal graphics exports");
                final_exports = graphics.exported;
                alu.ir.body << "  br label %graphicsEnd\n";
            } else if (block.successors.size() == 2 && regions.pixel_nonempty_tests.count(last.pc)) {
                alu.ir.body << "  br i1 false, label %g" << last.target() << ", label %g" << last.next << "\n";
            } else if (block.successors.size() == 2) {
                const auto branch = regions.lane_branches.find(last.pc);
                if (branch == regions.lane_branches.end() && last.op < 6 && compare_scc_unknown &&
                    alu.graphics_registers[128].empty())
                    refuse(last.pc, "SCC read without an established wave-wide nonzero result");
                const auto source=branch!=regions.lane_branches.end() ? branch->second.first : last.op>=6 ? 106u : 128u;
                const auto value=alu.read(source);
                const bool quad_vote=branch==regions.lane_branches.end() && source==106 && quad_votes.count(value);
                if (quad_vote) emitter.result.pixel_quad_coverage_branch=true;
                auto condition = branch != regions.lane_branches.end() ?
                    alu.cmp(branch->second.second ? "ne" : "eq", value, "0") :
                    alu.cmp((last.op & 1) ? "ne" : "eq", value, "0");
                if (branch != regions.lane_branches.end() && branch->second.second && !wqm_entry_coverage.empty()) {
                    // ELSE skips THEN lanes and all exact-mode helper lanes.
                    auto helper = alu.ir.value("xor i1 " + wqm_entry_coverage + ", true");
                    condition = alu.ir.value("or i1 " + condition + ", " + helper);
                }
                // The cross-quad EXECZ vote is uniform over the desktop wave;
                // its input dependencies still reach the values merged after it.
                // Wave intrinsics are undefined on helper lanes, so a helper may
                // take the other edge: safe only while nothing after the branch
                // reads another lane (raster_vote keeps the tail lane-local).
                if (branch == regions.lane_branches.end() && alu.ir.dependencies[condition].any() &&
                    last.pc != wqm.vote_skip && !quad_vote) {
                    const auto &body = blocks.at(block.successors[1]);
                    const bool closed = block.successors[0] == last.target() && block.successors[1] == last.next &&
                        body.successors.size() == 1 && body.successors.front() == last.target();
                    auto proof = pixel && closed && alu.graphics_predicate.empty() && !exact_after_wqm ?
                        pixel_vcc_skip(program, last, branch_targets, stage.wave32) : std::nullopt;
                    if (!proof)
                        refuse(last.pc, "graphics scalar condition depends on a varying input");
                    if (proof->save) vcc_skip_saves.insert(*proof->save);
                    if (proof->restore) vcc_skip_restores.insert(*proof->restore);
                    vcc_skip_joins.emplace(last.target(), std::move(*proof));
                }
                alu.ir.body << "  br i1 " << condition << ", label %g" << block.successors[0] << ", label %g" << block.successors[1]
                            << "\n";
            } else
                alu.ir.body << "  br label %g" << block.successors.front() << "\n";
            for (size_t j = 0; j < block.successors.size(); ++j) {
                auto &incoming = edges[block.successors[j]];
                if (j + 1 == block.successors.size())
                    incoming.push_back({label, std::move(alu.graphics_registers),
                                        std::move(graphics.overwritten_inputs), std::move(graphics.partial),
                                        std::move(graphics.exported)});
                else
                    incoming.push_back({label, alu.graphics_registers, graphics.overwritten_inputs, graphics.partial,
                                        graphics.exported});
                if (auto capture = regions.captures.find(block.successors[j]); capture != regions.captures.end()) {
                    auto &edge = incoming.back();
                    auto vcc = edge.values.find(106);
                    const bool skip = last.pc == capture->second.skip;
                    if (!skip && (vcc == edge.values.end() || vcc->second.empty()))
                        refuse(last.pc,"missing active VCC contribution to EXEC intersection");
                    edge.values[capture->second.value] = skip ? "0" : vcc->second;
                    edge.written.insert(capture->second.value);
                }
            }
        }
    }
    if (first_exec_select != UINT_MAX && (emitter.uav != first_uav || emitter.result.pixel_quad_coverage_branch))
        refuse(first_exec_select, "EXEC select requires a read-only stage without a quad coverage vote");
    emitter.result.instruction_count = static_cast<unsigned>(program.code.size());
    alu.ir.body << "graphicsEnd:\n  ret void\n";
    auto copy_signature = [](const auto &rows, auto &out) {
        for (const auto &r : rows)
            out.push_back(
                {r.name, r.semantic_index, r.row, r.first, r.width, r.component, r.used, r.kind, r.interpolation});
    };
    copy_signature(alu.ir.inputs, emitter.result.inputs);
    copy_signature(alu.ir.outputs, emitter.result.outputs);
    if (!pixel && emitter.uav != first_uav) alu.ir.features |= 1u << 16; // UAVsAtEveryStage
    emitter.result.dxil_ir = alu.ir.finish_compute(0, 0, 0, pixel ? "ps" : "vs");
    return std::move(emitter.result);
}
