// Host probe for tests/pipeline_colour_check.py. Reads hexadecimal pipeline keys on stdin; for the key on line N
// (tile slot N) prints "<key> <colour> <first vertex> <decoded>", where decoded is 1 when all six vertex ids of
// the tile decode back to the colour and the slot (N % tile_slots).
#include "startup_stubs/pipeline_colour.h"

#include <cstdio>

int main()
{
    namespace pc = x2w_startup::pipeline_colour;
    static_assert(pc::colour(0) == pc::colour(0), "colour is usable in constant expressions");
    unsigned long long key = 0;
    std::uint32_t slot = 0;
    while (std::scanf("%llx", &key) == 1) {
        const std::uint32_t rgb = pc::colour(key);
        const std::uint32_t first = pc::first_vertex(rgb, slot);
        bool decoded = true;
        for (std::uint32_t corner = 0; corner < 6; ++corner)
            decoded = decoded && pc::decoded_rgb(first + corner) == rgb && pc::decoded_slot(first + corner) == slot % pc::tile_slots;
        std::printf("%016llx %06x %u %u\n", key, static_cast<unsigned>(rgb), static_cast<unsigned>(first), decoded ? 1u : 0u);
        ++slot;
    }
    return 0;
}
