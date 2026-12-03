#pragma once
#include <cstdint>
#include <string>

namespace x2w {
struct LocalDataAccess {
    unsigned offset = 0, address = 0, data0 = 0, data1 = 0, destination = 0, count = 0;
    unsigned pair_words = 0; // Width of each independently offset element; zero for a single address.
    bool read = false, stride64 = false, return_old = false;
    const char *atomic_ir = nullptr, *atomic_hlsl = nullptr;
    bool subtract = false, compare_exchange = false;
    unsigned store_bits = 0;
    unsigned read_bits = 0, read_destination_shift = 0;
    bool read_signed = false, read_d16 = false, store_d16_hi = false;
    unsigned byte_offset(unsigned element) const {
        if (!pair_words) return offset + 4 * element;
        unsigned encoded = (offset >> (8 * (element / pair_words))) & 255;
        return 4 * (encoded * pair_words * (stride64 ? 64 : 1) + element % pair_words);
    }
    unsigned data_register(unsigned element) const {
        return pair_words && element >= pair_words ? data1 + element - pair_words : data0 + element;
    }
};
LocalDataAccess decode_local_data(uint32_t instruction, uint32_t operands);

// Expand compute instruction words in the register-based HLSL frontend.
// Bit zero of exec is the current lane's EXEC bit. lds is groupshared uint[].
std::string expand_gfx1013_compute(const std::string &source);
} // namespace x2w
