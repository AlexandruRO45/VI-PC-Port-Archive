// The request publisher writes the exact creation blob it compiled the pair against. Create the guest
// root from those bytes so the loader keys the pipeline and the published CSOs identically.
ComPtr<ID3D12RootSignature> mesh57_published_root(ID3D12Device* guest, const std::vector<char>& blob)
{
    ComPtr<ID3D12RootSignature> root;
    check(guest->CreateRootSignature(0, blob.data(), blob.size(), IID_PPV_ARGS(&root)),
          "create slot 57 root from the published blob");
    return root;
}

std::uint64_t mesh57_fold(std::uint64_t key, const void* data, std::size_t bytes)
{
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) key = (key ^ p[i]) * 1099511628211ull;
    return key;
}

std::uint64_t mesh57_extend(std::uint64_t key, const void* data, std::uint64_t bytes)
{
    return mesh57_fold(mesh57_fold(key, &bytes, sizeof(bytes)), data, static_cast<std::size_t>(bytes));
}

// Write the reviewed source-built profile the runtime loader needs beside the request. The
// fixture has no state blocks and one table at s16 (root parameter 1).
void write_mesh57_profile(const std::filesystem::path& cache, const std::array<UINT64, 0x300 / sizeof(UINT64)>& fields,
                          const std::vector<unsigned char>& root_blob, const std::vector<char>& ms, const std::vector<char>& ps,
                          bool heap_profile = false)
{
    std::vector<unsigned char> raw(reinterpret_cast<const unsigned char*>(fields.data()),
                                  reinterpret_cast<const unsigned char*>(fields.data()) + sizeof(fields));
    auto normalized = x2w_startup::normalize_mesh57_descriptor(std::move(raw));
    const char revision[] = "x2w-startup-mesh-57-5";
    std::uint64_t key = mesh57_fold(1469598103934665603ull, revision, sizeof(revision) - 1);
    key = mesh57_extend(key, ms.data(), ms.size());
    key = mesh57_extend(key, ps.data(), ps.size());
    key = mesh57_extend(key, root_blob.data(), root_blob.size());
    std::uint64_t variant = mesh57_extend(key, normalized.data(), normalized.size());
    variant = mesh57_extend(variant, nullptr, 0);  // state block A
    variant = mesh57_extend(variant, nullptr, 0);  // state block B

    x2w_startup::Mesh57Profile profile{};
    std::memcpy(profile.magic, heap_profile ? "X2WM575" : "X2WM574", 8);
    profile.lengths[0] = static_cast<UINT>(normalized.size());
    profile.lengths[1] = 0;
    profile.lengths[2] = 0;
    profile.lengths[3] = static_cast<UINT>(root_blob.size());
    profile.lengths[4] = static_cast<UINT>(ms.size());
    profile.lengths[5] = static_cast<UINT>(ps.size());
    profile.threads = 64;
    profile.vertices = 3;
    profile.primitives = 1;
    profile.topology = 2;
    profile.group_stride = 64;
    profile.wave_size = 64;
    profile.targets.NumRenderTargets = 1;
    profile.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    profile.samples.Count = 1;
    profile.samples.Quality = 0;
    profile.sample_mask = UINT_MAX;
    profile.rasterizer.FillMode = D3D12_FILL_MODE_SOLID;
    profile.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
    profile.rasterizer.DepthClipEnable = TRUE;
    auto& blend = profile.blend.RenderTarget[0];
    blend.SrcBlend = blend.SrcBlendAlpha = D3D12_BLEND_ONE;
    blend.DestBlend = blend.DestBlendAlpha = D3D12_BLEND_ZERO;
    blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    blend.LogicOp = D3D12_LOGIC_OP_NOOP;
    blend.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    profile.depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;

    std::filesystem::create_directories(cache);
    char name[64]{};
    std::snprintf(name, sizeof(name), "%016llx.mesh57-state", static_cast<unsigned long long>(variant));
    std::ofstream out(cache / name, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&profile), sizeof(profile));
    const x2w_startup::Mesh57PixelEntry entry{0, 0, 64};
    out.write(reinterpret_cast<const char*>(&entry), sizeof(entry));
    const x2w_startup::Mesh57ConstantEntry mapping{8, 0, 2};
    out.write(reinterpret_cast<const char*>(&mapping), sizeof(mapping));
    const UINT view_count = 1;
    const x2w_startup::Mesh57ViewEntry view{10, 1, 0};
    out.write(reinterpret_cast<const char*>(&view_count), sizeof(view_count));
    out.write(reinterpret_cast<const char*>(&view), sizeof(view));
    if (heap_profile) {
        const UINT heap_sgpr = 23;
        out.write(reinterpret_cast<const char*>(&heap_sgpr), sizeof(heap_sgpr));
    }
    out.write(reinterpret_cast<const char*>(normalized.data()), static_cast<std::streamsize>(normalized.size()));
    out.write(reinterpret_cast<const char*>(root_blob.data()), static_cast<std::streamsize>(root_blob.size()));
    out.write(ms.data(), static_cast<std::streamsize>(ms.size()));
    out.write(ps.data(), static_cast<std::streamsize>(ps.size()));
}

bool run_mesh57_runtime(ID3D12Device* device, ID3D12Device* guest, ID3D12RootSignature* writer_root,
                        const std::filesystem::path& exchange, const std::wstring& log_path)
{
    constexpr UINT side = 32, geometry_size = 512;
    const char* scenario = std::getenv("X2W_TEST_MESH57_SCENARIO");
    if (scenario && !std::strcmp(scenario, "descriptor-srv-write-probe")) {
        // Independent capability control for the hosted WARP fault. Match the two-views setup:
        // two 512-byte buffers and raw R32_TYPELESS buffer SRVs in adjacent shader-visible slots.
        // No mesh57 request or translation is involved. The driver returns 2173 while writing the
        // second view on 10.0.26100.33648.
        const auto first_guest = make_gpu_table_buffer(guest, geometry_size);
        const auto second_guest = make_gpu_table_buffer(guest, geometry_size);
        const D3D12_DESCRIPTOR_HEAP_DESC probe_desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2,
                                                     D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
        using CreateHeap = HRESULT (WINAPI*)(IUnknown*, const void*, REFIID, void**);
        ComPtr<ID3D12DescriptorHeap> heap;
        check(slot<CreateHeap>(guest, 14)(guest, &probe_desc, __uuidof(ID3D12DescriptorHeap),
            reinterpret_cast<void**>(heap.GetAddressOf())), "create descriptor SRV write probe heap");
        using Handle = UINT64 (WINAPI*)(IUnknown*, void*);
        const auto cpu = slot<Handle>(heap.Get(), 9)(heap.Get(), nullptr);
        check(cpu ? S_OK : E_FAIL, "get descriptor SRV write probe handle");
        using View = void (WINAPI*)(IUnknown*, IUnknown*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, UINT64);
        D3D12_SHADER_RESOURCE_VIEW_DESC buffer_view{DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER,
                                                     D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
        buffer_view.Buffer.NumElements = geometry_size / sizeof(UINT);
        buffer_view.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        std::puts("descriptor SRV write probe: begin");
        std::fflush(stdout);
        slot<View>(guest, 18)(guest, first_guest.Get(), &buffer_view, cpu);
        std::puts("descriptor SRV write probe: first buffer view accepted");
        std::fflush(stdout);
        const auto increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        slot<View>(guest, 18)(guest, second_guest.Get(), &buffer_view, cpu + increment);
        std::puts("descriptor SRV write probe: second buffer view accepted");
        std::fflush(stdout);
        const D3D12_RESOURCE_DESC target_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, side, side, 1, 1,
            DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
        const D3D12_CLEAR_VALUE clear_value{DXGI_FORMAT_R8G8B8A8_UNORM, {0, 0, 0, 1}};
        const auto target = resource(device, target_desc, D3D12_HEAP_TYPE_DEFAULT,
                                     D3D12_RESOURCE_STATE_COMMON, &clear_value);
        const D3D12_DESCRIPTOR_HEAP_DESC rtv_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
        ComPtr<ID3D12DescriptorHeap> rtv_heap;
        check(device->CreateDescriptorHeap(&rtv_desc, IID_PPV_ARGS(&rtv_heap)),
              "create descriptor SRV write probe RTV heap");
        const auto rtv = rtv_heap->GetCPUDescriptorHandleForHeapStart();
        guest->CreateRenderTargetView(target.Get(), nullptr, rtv);
        std::puts("descriptor SRV write probe: two buffer views and RTV accepted");
        std::fflush(stdout);
        return true;
    }
    const bool two_views = scenario && !std::strcmp(scenario, "two-views");
    const bool short_view = scenario && !std::strcmp(scenario, "short-view");
    const bool descriptor_words = scenario && !std::strcmp(scenario, "descriptor-words");
    const auto read = [&](const char* name) {
        std::ifstream file(exchange / name, std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(file), {});
    };
    const auto ms = read("ms.bin"), ps = read("ps.bin"), geometry = read("geometry.bin"), root_blob = read("root.bin");
    const auto geometry2 = two_views ? read("geometry2.bin") : std::vector<char>{};
    if (ms.empty() || ps.empty() || root_blob.empty() || geometry.size() != geometry_size ||
        (two_views && geometry2.size() != geometry_size)) {
        std::fputs("slot 57 fixture is missing its shader pair or geometry\n", stderr);
        return false;
    }
    const auto cache = exchange / "requests";
    check(SetEnvironmentVariableW(L"X2W_SHADER_CACHE", cache.c_str()) ? S_OK : E_FAIL, "set slot 57 runtime cache");
    const auto root = mesh57_published_root(guest, root_blob);
    std::array<UINT64, 0x300 / sizeof(UINT64)> fields{};
    fields[0] = reinterpret_cast<UINT64>(root.Get());
    fields[5] = reinterpret_cast<UINT64>(ps.data());
    fields[6] = ps.size();
    fields[13] = reinterpret_cast<UINT64>(ms.data());
    fields[14] = ms.size();
    std::vector<unsigned char> root_bytes(root_blob.begin(), root_blob.end());
    write_mesh57_profile(cache, fields, root_bytes, ms, ps, descriptor_words);
    using Create = HRESULT (WINAPI*)(IUnknown*, const void*, REFIID, void**);
    ComPtr<IUnknown> pso;
    check(slot<Create>(guest, 57)(guest, fields.data(), __uuidof(ID3D12PipelineState),
        reinterpret_cast<void**>(pso.GetAddressOf())), "create fixed slot 57 mesh pipeline");
    const D3D12_INDIRECT_ARGUMENT_DESC argument{D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH};
    const D3D12_COMMAND_SIGNATURE_DESC signature_desc{sizeof(D3D12_DISPATCH_MESH_ARGUMENTS), 1, &argument, 0};
    ComPtr<ID3D12CommandSignature> signature;
    check(guest->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(&signature)), "create slot 57 signature");

    PlacedBuffer arguments(device, guest, static_cast<UINT>(sizeof(initial)), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    const auto vertex_guest = make_gpu_table_buffer(guest, geometry_size);
    const auto vertex = native_object<ID3D12Resource>(device, guest, vertex_guest.Get());
    ComPtr<ID3D12Resource> colour_guest, colour;
    if (two_views) {
        colour_guest = make_gpu_table_buffer(guest, geometry_size);
        colour = native_object<ID3D12Resource>(device, guest, colour_guest.Get());
    }
    const auto upload = make_buffer(device, sizeof(initial) + (two_views ? 2u : 1u) * geometry_size, D3D12_HEAP_TYPE_UPLOAD,
                                    D3D12_RESOURCE_STATE_GENERIC_READ);
    const D3D12_RANGE empty{0, 0};
    void* mapped{};
    check(upload->Map(0, &empty, &mapped), "map slot 57 fixture inputs");
    std::memcpy(mapped, initial.data(), sizeof(initial));
    std::memcpy(static_cast<char*>(mapped) + sizeof(initial), geometry.data(), geometry.size());
    if (two_views)
        std::memcpy(static_cast<char*>(mapped) + sizeof(initial) + geometry_size, geometry2.data(), geometry2.size());
    upload->Unmap(0, nullptr);
    const auto writer = writer_pipeline(device, writer_root, "write_one_mesh_group");
    ComputeCommands producer(device, writer.Get());
    transition(producer.list.Get(), arguments.native.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    transition(producer.list.Get(), vertex.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    if (two_views)
        transition(producer.list.Get(), colour.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    producer.list->CopyBufferRegion(arguments.native.Get(), 0, upload.Get(), 0, sizeof(initial));
    producer.list->CopyBufferRegion(vertex.Get(), 0, upload.Get(), sizeof(initial), geometry.size());
    if (two_views)
        producer.list->CopyBufferRegion(colour.Get(), 0, upload.Get(), sizeof(initial) + geometry_size, geometry2.size());
    transition(producer.list.Get(), vertex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
    if (two_views)
        transition(producer.list.Get(), colour.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
    transition(producer.list.Get(), arguments.native.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    producer.list->SetComputeRootSignature(writer_root);
    producer.list->SetComputeRootUnorderedAccessView(0, arguments.native->GetGPUVirtualAddress());
    producer.list->Dispatch(1, 1, 1);
    transition(producer.list.Get(), arguments.native.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    check(producer.list->Close(), "close slot 57 producer");

    const struct {
        D3D12_DESCRIPTOR_HEAP_DESC desc;
        UINT64 backing, bytes;
    } table_desc{{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                  two_views || descriptor_words ? 2u : 1u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE}, 0, 0};
    using CreateHeap = HRESULT (WINAPI*)(IUnknown*, const void*, REFIID, void**);
    ComPtr<ID3D12DescriptorHeap> table;
    check(slot<CreateHeap>(guest, 14)(guest, &table_desc, __uuidof(ID3D12DescriptorHeap),
        reinterpret_cast<void**>(table.GetAddressOf())), "create slot 57 table");
    using Handle = UINT64 (WINAPI*)(IUnknown*, void*);
    const auto cpu = slot<Handle>(table.Get(), 9)(table.Get(), nullptr);
    const auto gpu = slot<Handle>(table.Get(), 10)(table.Get(), nullptr);
    check(cpu && gpu ? S_OK : E_FAIL, "get slot 57 table handles");
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER,
                                        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
    srv.Buffer.NumElements = short_view ? 1 : geometry_size / sizeof(UINT);
    srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    using View = void (WINAPI*)(IUnknown*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, UINT64, UINT64);
    slot<View>(guest, 18)(guest, vertex_guest.Get(), &srv, cpu, 0);
    if (two_views) {
        const auto increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        const auto physical = cpu + increment;
        slot<View>(guest, 18)(guest, colour_guest.Get(), &srv, physical, 0);
        // The mesh shader addresses the two-buffer table at the console's 32-byte logical stride.
        // A desktop driver may use a different physical descriptor increment. Keep the physical
        // view at the valid handle, then copy its recorded token to the logical slot the runtime
        // resolves, as a title copies descriptors.
        constexpr UINT logical_stride = 32;
        if (physical != cpu + logical_stride)
            std::memcpy(reinterpret_cast<void*>(cpu + logical_stride),
                        reinterpret_cast<const void*>(physical), logical_stride);
    }
    if (descriptor_words) {
        // Slot 1 holds a guest V# directly. Creating a second desktop SRV only to project it back
        // into the same words faults before the draw on the hosted WARP 10.0.26100.33648 driver.
        // This fixture exercises the runtime table binding; the translator's token projection has
        // its own source-built controls.
        const std::array<UINT, 8> descriptor_words{0x12345678u, 0xc0000000u, 191u, 0, 0, 1u, 0, 0};
        std::memcpy(reinterpret_cast<void*>(cpu + 32), descriptor_words.data(), sizeof(descriptor_words));
    }

    const D3D12_RESOURCE_DESC desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, side, side, 1, 1, format, {1, 0},
        D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
    constexpr float clear[]{0, 0, 0, 1};
    const D3D12_CLEAR_VALUE clear_value{format, {0, 0, 0, 1}};
    const auto target = resource(device, desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, &clear_value);
    const D3D12_DESCRIPTOR_HEAP_DESC rtv_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
    ComPtr<ID3D12DescriptorHeap> rtv_heap;
    check(device->CreateDescriptorHeap(&rtv_desc, IID_PPV_ARGS(&rtv_heap)), "create slot 57 RTV heap");
    const auto rtv = rtv_heap->GetCPUDescriptorHandleForHeapStart();
    guest->CreateRenderTargetView(target.Get(), nullptr, rtv);
    ComPtr<ID3D12CommandAllocator> allocator;
    check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "create slot 57 allocator");
    const auto wrapped = begin_guest_list(guest, allocator.Get());
    using Clear = void (WINAPI*)(IUnknown*, SIZE_T, const float*, UINT, const D3D12_RECT*);
    using Targets = void (WINAPI*)(IUnknown*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL, const D3D12_CPU_DESCRIPTOR_HANDLE*);
    using Bind = void (WINAPI*)(IUnknown*, IUnknown*);
    using Constants = void (WINAPI*)(IUnknown*, UINT, UINT, const UINT*, UINT);
    using Heaps = void (WINAPI*)(IUnknown*, UINT, ID3D12DescriptorHeap* const*);
    using Table = void (WINAPI*)(IUnknown*, UINT, UINT64);
    using Viewport = void (WINAPI*)(IUnknown*, UINT, const D3D12_VIEWPORT*);
    using Scissor = void (WINAPI*)(IUnknown*, UINT, const D3D12_RECT*);
    using Execute = void (WINAPI*)(IUnknown*, IUnknown*, UINT, IUnknown*, UINT64, IUnknown*, UINT64);
    const D3D12_VIEWPORT viewport{0, 0, side, side, 0, 1};
    const D3D12_RECT scissor{0, 0, side, side};
    const UINT counts[]{4, 12};
    ID3D12DescriptorHeap* heaps[]{table.Get()};
    slot<Clear>(wrapped.Get(), 52)(wrapped.Get(), rtv.ptr, clear, 0, nullptr);
    slot<Targets>(wrapped.Get(), 50)(wrapped.Get(), 1, &rtv, FALSE, nullptr);
    slot<Bind>(wrapped.Get(), 25)(wrapped.Get(), pso.Get());
    slot<Bind>(wrapped.Get(), 34)(wrapped.Get(), root.Get());
    slot<Constants>(wrapped.Get(), 40)(wrapped.Get(), 0, 2, counts, 0);
    slot<Heaps>(wrapped.Get(), 32)(wrapped.Get(), 1, heaps);
    slot<Table>(wrapped.Get(), 36)(wrapped.Get(), 1, gpu);
    slot<Viewport>(wrapped.Get(), 21)(wrapped.Get(), 1, &viewport);
    slot<Scissor>(wrapped.Get(), 22)(wrapped.Get(), 1, &scissor);
    slot<Execute>(wrapped.Get(), 61)(wrapped.Get(), signature.Get(), 1, arguments.wrapped.Get(), argument_offset, nullptr, 0);
    check(slot<HRESULT(WINAPI*)(IUnknown*)>(wrapped.Get(), 9)(wrapped.Get()), "close slot 57 consumer");

    const D3D12_COMMAND_QUEUE_DESC queue_desc{};
    ComPtr<ID3D12CommandQueue> queue;
    check(guest->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)), "create slot 57 DIRECT queue");
    const auto desktop_queue = native_object<ID3D12CommandQueue>(device, guest, queue.Get());
    ComPtr<ID3D12Fence> produced, consumed;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&produced)), "create slot 57 producer fence");
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&consumed)), "create slot 57 consumer fence");
    ID3D12CommandList* lists[]{producer.list.Get()};
    producer.queue->ExecuteCommandLists(1, lists);
    check(producer.queue->Signal(produced.Get(), 1), "signal slot 57 producer fence");
    check(desktop_queue->Wait(produced.Get(), 1), "wait for slot 57 producer on DIRECT queue");
    submit_wrapped(queue.Get(), wrapped.Get());
    check(desktop_queue->Signal(consumed.Get(), 1), "signal slot 57 consumer fence");
    check(mesh_fence_reached(consumed.Get(), 5000) ? S_OK : E_FAIL, "wait for slot 57 consumer");

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT64 bytes{};
    device->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, nullptr, &bytes);
    const auto pixels = make_buffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    const auto record = make_buffer(device, sizeof(initial), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    ComputeCommands copy(device, nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
    transition(copy.list.Get(), target.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    const D3D12_TEXTURE_COPY_LOCATION src{target.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    D3D12_TEXTURE_COPY_LOCATION dst{pixels.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dst.PlacedFootprint = footprint;
    copy.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    copy.list->CopyBufferRegion(record.Get(), 0, arguments.native.Get(), 0, sizeof(initial));
    copy.submit_and_wait(device);
    const D3D12_RANGE record_range{0, sizeof(initial)};
    check(record->Map(0, &record_range, &mapped), "map slot 57 argument guards");
    Words observed{};
    std::memcpy(observed.data(), mapped, sizeof(observed));
    record->Unmap(0, &empty);
    Words expected = initial;
    expected[1] = expected[2] = expected[3] = 1;
    if (observed != expected) {
        std::fputs("slot 57 GPU DispatchMesh record or guard changed\n", stderr);
        return false;
    }
    const D3D12_RANGE pixels_range{0, static_cast<SIZE_T>(bytes)};
    check(pixels->Map(0, &pixels_range, &mapped), "map slot 57 color readback");
    std::ofstream output(exchange / "pixels.bin", std::ios::binary);
    for (UINT y = 0; y < side; ++y)
        output.write(static_cast<const char*>(mapped) + y * footprint.Footprint.RowPitch, side * sizeof(UINT));
    pixels->Unmap(0, &empty);
    output.close();
    const auto census = render_totals_line(guest, log_path, "x2w-render indirect:");
    std::puts(census.c_str());
    DeleteFileW(log_path.c_str());
    return output && !census.empty();
}
