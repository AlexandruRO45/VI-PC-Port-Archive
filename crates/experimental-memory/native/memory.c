#include "bc7_blocks.h"
#include "bc7_decode.h"
#include "bc7_entropy.h"

int32_t fox_bc7_decode(const uint8_t *input, size_t input_size,
    const uint16_t *frequencies, size_t frequency_count,
    const uint8_t *controls, size_t control_size,
    const uint8_t *dictionary, size_t dictionary_size,
    uint8_t *scratch, size_t scratch_size, uint8_t *output, size_t output_size)
{
    if (!output || output_size == 0 || output_size % 16 != 0 ||
        output_size > scratch_size / 2 ||
        !controls || control_size != 1024 || !dictionary || dictionary_size != 255 * 116) {
        return 1;
    }
    const size_t record_size = output_size * 2;
    const int32_t status = fox_bc7_entropy(input, input_size, frequencies,
        frequency_count, scratch, record_size);
    if (status != 0) {
        return status;
    }
    return fox_bc7_blocks(scratch, record_size, controls, control_size,
        dictionary, dictionary_size, output, output_size);
}
