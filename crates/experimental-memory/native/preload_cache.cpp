#include "preload.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {
constexpr uint32_t max_entry = 256 * 1024;
constexpr unsigned max_writes = 8;
constexpr std::array<uint8_t, 4> magic{'F', 'B', 'C', '1'};
using Header = std::array<uint8_t, 68>;
std::atomic<unsigned> pending{};
std::atomic<unsigned long long> serial{};

bool read_exact(HANDLE file, void *out, DWORD size) {
    DWORD read = 0;
    return ReadFile(file, out, size, &read, nullptr) && read == size;
}

bool write_exact(HANDLE file, const void *in, DWORD size) {
    DWORD written = 0;
    return WriteFile(file, in, size, &written, nullptr) && written == size;
}

std::wstring wide_path(const uint16_t *path) {
    std::wstring result;
    for (; *path != 0; ++path) {
        result.push_back(static_cast<wchar_t>(*path));
    }
    return result;
}

struct Write {
    std::wstring path;
    Header header;
    std::vector<uint8_t> payload;
};

void CALLBACK write_entry(PTP_CALLBACK_INSTANCE, void *context) noexcept {
    {
        std::unique_ptr<Write> job(static_cast<Write *>(context));
        try {
            const auto temp = job->path + L"." + std::to_wstring(GetCurrentProcessId()) +
                L"." + std::to_wstring(serial.fetch_add(1, std::memory_order_relaxed)) + L".tmp";
            const auto file = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file != INVALID_HANDLE_VALUE) {
                const auto written = write_exact(file, job->header.data(), job->header.size()) &&
                    write_exact(file, job->payload.data(), static_cast<DWORD>(job->payload.size()));
                CloseHandle(file);
                if (!written || !MoveFileExW(temp.c_str(), job->path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                    DeleteFileW(temp.c_str());
                }
            }
        } catch (...) {
            // A cache write is disposable.
        }
    }
    pending.fetch_sub(1, std::memory_order_relaxed);
}
}

extern "C" int32_t fox_preload_cache_read(const uint16_t *path, const uint8_t *key,
    uint8_t *checksum, uint8_t *output, uint32_t size)
{
    if (!path || !key || !output || !checksum || !size || size > max_entry) {
        return 0;
    }
    try {
        const auto name = wide_path(path);
        const auto file = CreateFileW(name.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            return 0;
        }
        Header header;
        LARGE_INTEGER bytes;
        const auto hit = GetFileSizeEx(file, &bytes) &&
            bytes.QuadPart == static_cast<LONGLONG>(header.size() + size) &&
            read_exact(file, header.data(), header.size()) &&
            std::memcmp(header.data(), magic.data(), magic.size()) == 0 &&
            std::memcmp(header.data() + 4, key, 32) == 0 &&
            read_exact(file, output, size);
        CloseHandle(file);
        if (hit) {
            std::memcpy(checksum, header.data() + 36, 32);
        }
        return hit;
    } catch (...) {
        return 0;
    }
}

extern "C" int32_t fox_preload_cache_write(const uint16_t *path, const uint8_t *key,
    const uint8_t *checksum, const uint8_t *input, uint32_t size)
{
    if (!path || !key || !input || !checksum || !size || size > max_entry) {
        return 0;
    }
    auto count = pending.load(std::memory_order_relaxed);
    do {
        if (count >= max_writes) {
            return 0;
        }
    } while (!pending.compare_exchange_weak(count, count + 1, std::memory_order_relaxed));
    try {
        auto job = std::make_unique<Write>();
        job->path = wide_path(path);
        std::memcpy(job->header.data(), magic.data(), magic.size());
        std::memcpy(job->header.data() + 4, key, 32);
        std::memcpy(job->header.data() + 36, checksum, 32);
        job->payload.assign(input, input + size);
        auto *context = job.release();
        if (TrySubmitThreadpoolCallback(write_entry, context, nullptr)) {
            return 1;
        }
        delete context;
    } catch (...) {
        // Keep the decode result if the cache cannot accept it.
    }
    pending.fetch_sub(1, std::memory_order_relaxed);
    return 0;
}
