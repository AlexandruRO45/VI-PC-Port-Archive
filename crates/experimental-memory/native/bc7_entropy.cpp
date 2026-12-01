#include "bc7_entropy.h"

#include <array>
#include <optional>

namespace {
constexpr uint32_t normalization = 1u << 24;
constexpr size_t record_size = 32;
constexpr std::array<uint8_t, 16> widths{3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4};

struct Model {
    std::array<uint16_t, 9> frequency{};
    std::array<uint32_t, 10> boundary{};
    std::array<uint64_t, 9> reciprocal{};
    std::array<uint8_t, 256> window{};
};

struct Lane {
    enum Phase { header, length, high_length, payload };
    Phase phase = header;
    uint32_t state = 0;
    uint32_t remaining = 0;
    uint8_t model = 0;
    bool reset = false;
    bool long_length = false;
    bool wants_byte = true;
    bool stalled = false;
    std::optional<uint8_t> input;
    std::optional<uint8_t> symbol;

    void step(uint8_t width, const std::array<Model, 128>& models) noexcept
    {
        if (phase != payload) {
            if (!input) {
                return;
            }
            const auto byte = *input;
            input.reset();
            wants_byte = true;
            switch (phase) {
            case header:
                model = static_cast<uint8_t>((width - (byte >> 6)) * 16 + (byte & 15));
                reset = (byte & 16) != 0;
                long_length = (byte & 32) != 0;
                remaining = 0;
                phase = length;
                break;
            case length:
                remaining = long_length ? byte : static_cast<uint32_t>(byte) + 1;
                phase = long_length ? high_length : payload;
                break;
            case high_length:
                remaining += (static_cast<uint32_t>(byte) << 8) + 257;
                phase = payload;
                break;
            case payload:
                break;
            }
            return;
        }

        auto value = state;
        if (value < normalization && input) {
            --remaining;
            value = (value << 8) | *input;
            input.reset();
        }
        wants_byte = remaining != 0 && !input;
        if (value > normalization) {
            const auto& table = models[model];
            const auto slot = value & 65535u;
            size_t bucket = table.window[slot >> 8];
            while (table.boundary[bucket + 1] <= slot) {
                ++bucket;
            }
            if (bucket == 0) {
                symbol = 0;
                state = (value >> 16) * (table.frequency[0] - 1u) + slot - 1u;
            } else {
                const auto offset = slot - table.boundary[bucket];
                const auto frequency = table.frequency[bucket];
                const auto quotient = static_cast<uint32_t>((offset * table.reciprocal[bucket]) >> 32);
                symbol = static_cast<uint8_t>((1u << (bucket - 1)) + quotient);
                state = (value >> 16) * frequency + (offset - quotient * frequency);
            }
        } else if (remaining != 0) {
            state = value;
        } else {
            phase = header;
            wants_byte = !input;
            if (reset) {
                state = 0;
            }
        }
    }
};
}

extern "C" int32_t fox_bc7_entropy(const uint8_t *input, size_t input_size,
    const uint16_t *frequencies, size_t frequency_count,
    uint8_t *records, size_t records_size)
{
    if ((input_size != 0 && !input) || !frequencies || frequency_count != 128 * 9 ||
        !records || !records_size || records_size % record_size != 0) {
        return 1;
    }
    std::array<Model, 128> models{};
    for (size_t index = 0; index < models.size(); ++index) {
        auto& model = models[index];
        model.boundary.fill(65536);
        uint32_t total = 0;
        for (size_t bucket = 0; bucket < index / 16 + 2; ++bucket) {
            const auto frequency = frequencies[index * 9 + bucket];
            if (!frequency) {
                return 1;
            }
            model.frequency[bucket] = frequency;
            model.reciprocal[bucket] = ((uint64_t{1} << 32) + frequency - 1) / frequency;
            model.boundary[bucket] = total;
            total += static_cast<uint32_t>(frequency) << (bucket == 0 ? 0 : bucket - 1);
        }
        if (total != 65536) {
            return 1;
        }
        size_t bucket = 0;
        for (size_t window = 0; window < model.window.size(); ++window) {
            while (model.boundary[bucket + 1] <= (window << 8)) {
                ++bucket;
            }
            model.window[window] = static_cast<uint8_t>(bucket);
        }
    }

    std::array<Lane, widths.size()> lanes{};
    size_t read = 0;
    size_t position = 0;
    uint32_t delivered = 0;
    unsigned idle = 0;
    while (position < records_size / 16) {
        const auto initial_read = read;
        unsigned taken = 0;
        bool progress = false;
        for (size_t j = 0; j < lanes.size(); ++j) {
            auto& lane = lanes[j];
            const auto bit = 1u << j;
            if (!lane.stalled) {
                lane.step(widths[j], models);
            }
            const bool waiting = lane.symbol && (delivered & bit);
            const bool round_full = taken == 8;
            if (lane.wants_byte && !waiting && !round_full && read < input_size) {
                lane.input = input[read++];
                ++taken;
            }
            lane.stalled = waiting || (lane.wants_byte && round_full);
            if (lane.symbol && !lane.stalled) {
                records[(position / 2) * record_size + j * 2 + position % 2] = *lane.symbol;
                lane.symbol.reset();
                delivered |= bit;
                progress = true;
            }
        }
        if (delivered == 0xffffu) {
            ++position;
            delivered = 0;
            progress = true;
        }
        idle = progress || read != initial_read ? 0 : idle + 1;
        if (idle > 3) {
            return 2;
        }
    }
    return 0;
}
