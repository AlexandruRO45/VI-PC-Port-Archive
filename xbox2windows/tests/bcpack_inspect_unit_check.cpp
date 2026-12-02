// Portable C++17 unit and header-mutation tests for
// x2w_bcpack::inspect_layout, inspect_class,
// inspect_class_name and inspect_bcpack
// (src/startup_stubs/bcpack_inspect.h, Refs #1149, #1198).
//
// The header names the class of a failed BCPack request and
// what the lanes had done when it stopped, by running the
// same lane decode on the cold path with a LaneReport. The
// cases below pin the layouts for BC1 through BC7 (and the
// refusal of formats 0 and 8), the LaneFailure to
// InspectClass mapping and every class name, the argument
// guards (null or empty input, zero or over-cap output),
// the unsupported-format and destination-misaligned
// refusals, and the lane failure classes a stream can
// produce: header_invalid, fragment_not_home,
// end_state_invalid, trailing_input, truncated_in_fragment,
// request_longer_than_stream, request_shorter_than_stream
// and cycle_limit through inspect_bcpack itself, plus
// bc6_mode_invalid and control_code_unmapped through the
// BC6/BC7 block stage. It needs no device, no loader and no
// title data: every stream is either a synthetic vector
// already in the repository (the BC1 and BC7 hex vectors
// from tests/bcpack_inspect_check.cpp) or built by the
// test-only encoder in tests/bcpack_encoder.h and the
// fixtures in tests/bcpack_format_fixtures.h, so it
// compiles and runs with any C++17 compiler. No temporary
// files are used, and every constant the cases share is
// static constexpr, so no lambda-capture constant rule can
// bite under MSVC.
//
// Usage: bcpack_inspect_unit_check [--case] <case>
// (no argument runs all cases). Every mismatch prints
// "FAIL: <case>: ..." to stderr and exits non-zero, so a
// WILL_FAIL mutation control fails loudly instead of passing
// silently.
#include "bcpack_encoder.h"
#include "bcpack_format_fixtures.h"
#include "startup_stubs/bcpack_inspect.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using x2w_bcpack::InspectClass;
using x2w_bcpack::InspectResult;
using x2w_bcpack::LaneFailure;
using x2w_bcpack::LaneReport;
using Bytes = std::vector<unsigned char>;

int g_failures = 0;

void fail(const char* name, const std::string& what)
{
    std::fprintf(stderr, "FAIL: %s: %s\n", name, what.c_str());
    ++g_failures;
}

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) fail(name, what);
}

Bytes from_hex(const std::string& text)
{
    Bytes out;
    for (std::size_t i = 0; i + 1 < text.size(); i += 2)
        out.push_back(static_cast<unsigned char>(std::stoi(text.substr(i, 2), nullptr, 16)));
    return out;
}

// 64 BC1 blocks, 515 bytes: tools/_bcpack_rans/vectors/synthetic_11.json.
const std::string bc1_hex =
    "15141b1bdf1013143d3e0911032814030101f51c011005117117b7af000ffd546cd2eaa47468dc766c102bed1d6501f4"
    "1b1891e3c1741b181c27031cd50549282123f3a681061d6bab65db8a93dca83da80466f51a543ddf1a934a771b363c93"
    "6022312ac4a3259f97e1fca17966d0bba11828c4c727ae63d6dc02edbb720a0a2faef42ae4ec11a791d6c23d1f5fe9e9"
    "f57134c7521acb80d40a22fd095bf964ef543aaa20930639841501ff6dc74cba235d2b5d255e3db2451915498be65eb9"
    "082a450c74da1af0d71601bcce47f079f31a58e96adf0377271173850de4830100636bbf674385cd75223f3b0c4d0bea"
    "dcf70903010cf50ba316883d93202516b7d82c59e89f04872e7e04c16b42fc1597b515132b1860017207c456e012a7f4"
    "c79c8e7bfbfba01196077c347d05db970b3299dff62cdef05d2149643d6a7e206bf9b1792220b694644fa3d20d841e44"
    "7009518b3e6736077a9abb357994030f248f7711afcd1d0534df3985578986c5a27ad4139aed76526f2c253de0231df3"
    "a2ee66b84e333af3caa4422c882bb43fd1916af12750045d96b6c41feb95caf603010448119f6d23f61e50817efb9118"
    "0eb7a84e5609f6e835e1f352170a01ae4b3defff85a559da2e66066ff630362d99b05f8625d5b3462762f2d0d287f796"
    "009c35d22b8814856b20888760f0c10c7772d3d32003e53d9720463194e0a4c080f64c";

// One BC7 mode 6 block, 104 bytes: tests/bcpack_mode6_vector.py.
const std::string bc7_one_hex =
    "101010101010101004040303030304040101010101010140000000000000024002027546281800000101df5f4b7c0341"
    "0202024110101010040404031010101040041001030303044001080001010104000000080000000041020994e4db27a4"
    "410511fe6b020005";

// Two BC7 mode 6 blocks, 132 bytes: tests/bc7_mode6_multiblock_check.py.
const std::string bc7_two_hex =
    "101010101010101005050505050506060101010101010110000000000000042002027546281800000303df5f4b7c0521"
    "0303507823370431101010101010101006050605050505051010010101010110200801000000000400000008e4db27a4"
    "21090294fe6b020431330404c4fb37250202bd19500f034141050934f4cb070502414111";

InspectResult inspect(const Bytes& input, unsigned format, std::size_t output_size)
{
    return x2w_bcpack::inspect_bcpack(input.data(), input.size(), format, output_size);
}

bool decodes(const Bytes& input, unsigned format, std::size_t output_size)
{
    Bytes out(output_size ? output_size : 1);
    std::size_t produced = 0;
    return x2w_bcpack::decode_bcpack(input.data(), input.size(), format, out.data(), output_size, &produced);
}

// One case: the class, and the agreement with decode_bcpack
// (it decodes exactly when the class is ok).
void expect_class(const char* name, const Bytes& input, unsigned format, std::size_t output_size,
                  InspectClass cls, const char* what)
{
    const InspectResult got = inspect(input, format, output_size);
    if (got.cls != cls) {
        fail(name, std::string(what) + ": class " + x2w_bcpack::inspect_class_name(got.cls) + ", want " +
                       x2w_bcpack::inspect_class_name(cls));
    }
    if (decodes(input, format, output_size) != (cls == InspectClass::ok)) {
        fail(name, std::string(what) + ": disagrees with decode_bcpack");
    }
}

// One case: the class and the lane counts.
void expect_full(const char* name, const Bytes& input, unsigned format, std::size_t output_size,
                 InspectClass cls, std::size_t bytes_read, std::uint32_t min_symbols,
                 std::uint32_t max_symbols, std::uint32_t target, const char* what)
{
    const InspectResult got = inspect(input, format, output_size);
    if (got.cls != cls) {
        fail(name, std::string(what) + ": class " + x2w_bcpack::inspect_class_name(got.cls) + ", want " +
                       x2w_bcpack::inspect_class_name(cls));
    }
    if (got.bytes_read != bytes_read) {
        fail(name, std::string(what) + ": bytes_read " + std::to_string(got.bytes_read) + ", want " +
                       std::to_string(bytes_read));
    }
    if (got.min_symbols_per_lane != min_symbols || got.max_symbols_per_lane != max_symbols) {
        fail(name, std::string(what) + ": symbols per lane " +
                       std::to_string(got.min_symbols_per_lane) + "-" +
                       std::to_string(got.max_symbols_per_lane) + ", want " +
                       std::to_string(min_symbols) + "-" + std::to_string(max_symbols));
    }
    if (got.target_symbols_per_lane != target) {
        fail(name, std::string(what) + ": target " + std::to_string(got.target_symbols_per_lane) +
                       ", want " + std::to_string(target));
    }
    if (decodes(input, format, output_size) != (cls == InspectClass::ok)) {
        fail(name, std::string(what) + ": disagrees with decode_bcpack");
    }
}

Bytes truncated(Bytes input, std::size_t length)
{
    input.resize(length);
    return input;
}

Bytes padded(Bytes input, unsigned char byte, std::size_t count)
{
    input.insert(input.end(), count, byte);
    return input;
}

Bytes with_byte(Bytes input, std::size_t index, unsigned char value)
{
    input[index] = value;
    return input;
}

// ---------------------------------------------------------- layout_formats

bool layout_formats()
{
    const char* name = "layout_formats";
    expect_true(name, sizeof(x2w_bcpack::INSPECT_LAYOUTS) / sizeof(x2w_bcpack::INSPECT_LAYOUTS[0]) == 7,
                "seven layouts, one per format BC1 through BC7");
    for (unsigned format = 1; format <= 7; ++format) {
        const x2w_bcpack::InspectLayout* layout = x2w_bcpack::inspect_layout(format);
        const std::string tag = "bc" + std::to_string(format);
        expect_true(name, layout != nullptr, (tag + " layout exists").c_str());
        if (!layout) continue;
        expect_true(name, layout->format == format, (tag + " layout names its own format").c_str());
        expect_true(name, layout == &x2w_bcpack::INSPECT_LAYOUTS[format - 1],
                    (tag + " layout is the table entry for its format").c_str());
        expect_true(name, layout->lanes == bcpack_fixture::lanes(format),
                    (tag + " lane count").c_str());
        expect_true(name, layout->block_bytes == bcpack_fixture::block_bytes(format),
                    (tag + " block size").c_str());
        expect_true(name, layout->symbols_per_block == bcpack_fixture::per(format),
                    (tag + " symbols per block").c_str());
        for (std::size_t lane = 0; lane < layout->lanes; ++lane) {
            expect_true(name, layout->alphabet_bits[lane] == bcpack_fixture::AB[format - 1][lane],
                        (tag + " lane " + std::to_string(lane) + " alphabet index").c_str());
        }
    }
    // No layout outside BC1 through BC7, including the
    // neighbours of the range and a large format number.
    for (unsigned format : {0u, 8u, 9u, 255u}) {
        expect_true(name, x2w_bcpack::inspect_layout(format) == nullptr,
                    ("format " + std::to_string(format) + " has no layout").c_str());
    }
    return true;
}

// ---------------------------------------------------------- class_and_names

struct ClassMap {
    LaneFailure failure;
    InspectClass cls;
};

static constexpr ClassMap kClassMaps[] = {
    {LaneFailure::none, InspectClass::ok},
    {LaneFailure::bad_arguments, InspectClass::bad_arguments},
    {LaneFailure::header_invalid, InspectClass::header_invalid},
    {LaneFailure::fragment_not_home, InspectClass::fragment_not_home},
    {LaneFailure::end_state_invalid, InspectClass::end_state_invalid},
    {LaneFailure::trailing_input, InspectClass::trailing_input},
    {LaneFailure::request_shorter, InspectClass::request_shorter_than_stream},
    {LaneFailure::request_longer, InspectClass::request_longer_than_stream},
    {LaneFailure::truncated, InspectClass::truncated_in_fragment},
    {LaneFailure::no_progress, InspectClass::cycle_limit},
};

struct ClassName {
    InspectClass cls;
    const char* name;
};

static constexpr ClassName kClassNames[] = {
    {InspectClass::ok, "ok"},
    {InspectClass::bad_arguments, "bad_arguments"},
    {InspectClass::unsupported_format, "unsupported_format"},
    {InspectClass::destination_misaligned, "destination_misaligned"},
    {InspectClass::header_invalid, "header_invalid"},
    {InspectClass::fragment_not_home, "fragment_not_home"},
    {InspectClass::end_state_invalid, "end_state_invalid"},
    {InspectClass::trailing_input, "trailing_input"},
    {InspectClass::request_shorter_than_stream, "request_shorter_than_stream"},
    {InspectClass::request_longer_than_stream, "request_longer_than_stream"},
    {InspectClass::truncated_in_fragment, "truncated_in_fragment"},
    {InspectClass::cycle_limit, "cycle_limit"},
    {InspectClass::bc6_mode_invalid, "bc6_mode_invalid"},
    {InspectClass::control_code_unmapped, "control_code_unmapped"},
};

bool class_and_names()
{
    const char* name = "class_and_names";
    for (const ClassMap& entry : kClassMaps) {
        expect_true(name, x2w_bcpack::inspect_class(entry.failure) == entry.cls,
                    "inspect_class maps the lane failure to its class");
    }
    for (const ClassName& entry : kClassNames) {
        expect_true(name, std::strcmp(x2w_bcpack::inspect_class_name(entry.cls), entry.name) == 0,
                    ("inspect_class_name names " + std::string(entry.name)).c_str());
    }
    // Every class has exactly one name, and a value outside
    // the enumeration reads as unknown rather than as a class.
    expect_true(name, sizeof(kClassNames) / sizeof(kClassNames[0]) == 14, "fourteen classes named");
    expect_true(name,
                std::strcmp(x2w_bcpack::inspect_class_name(static_cast<InspectClass>(99)), "unknown") == 0,
                "an out-of-range class reads as unknown");
    return true;
}

// ------------------------------------------------------------ bad_arguments

bool bad_arguments()
{
    const char* name = "bad_arguments";
    using C = InspectClass;
    const Bytes bc1 = from_hex(bc1_hex);
    expect_true(name, bc1.size() == 515, "bc1 vector size");
    const Bytes bc7_tiny = from_hex(bc7_one_hex);
    expect_true(name, bc7_tiny.size() == 104, "bc7 vector size");
    expect_true(name, x2w_bcpack::inspect_bcpack(nullptr, 515, 1, 512).cls == C::bad_arguments,
                "null input");
    expect_true(name, x2w_bcpack::inspect_bcpack(bc1.data(), 0, 1, 512).cls == C::bad_arguments,
                "empty input");
    expect_true(name, x2w_bcpack::inspect_bcpack(bc1.data(), bc1.size(), 1, 0).cls == C::bad_arguments,
                "zero destination");
    // The argument check runs before the format check.
    expect_true(name, x2w_bcpack::inspect_bcpack(nullptr, 515, 8, 512).cls == C::bad_arguments,
                "null input with an unsupported format is still bad_arguments");
    expect_true(name, x2w_bcpack::inspect_bcpack(bc1.data(), 0, 8, 512).cls == C::bad_arguments,
                "empty input with an unsupported format is still bad_arguments");
    // The cap is the 16 MiB decoded-chunk cap, and one byte
    // over it is refused before anything is allocated: the
    // result carries no lane counts at all.
    expect_true(name, x2w_bcpack::inspect_max_output == (std::size_t{16} << 20),
                "inspection cap is the 16 MiB chunk window");
    for (const std::size_t declared : {x2w_bcpack::inspect_max_output + 1,
                                       x2w_bcpack::inspect_max_output + 8}) {
        const InspectResult over = x2w_bcpack::inspect_bcpack(bc1.data(), bc1.size(), 1, declared);
        expect_true(name,
                    over.cls == C::bad_arguments && over.bytes_read == 0 &&
                        over.target_symbols_per_lane == 0,
                    ("bc1 declared " + std::to_string(declared) + " bytes refused before scratch").c_str());
    }
    // A tiny source declaring a 256 MiB BC7 output is refused
    // before the ~1 GiB lane-symbol allocation.
    for (const std::size_t declared : {std::size_t{256} << 20, x2w_bcpack::inspect_max_output + 16}) {
        const InspectResult over = x2w_bcpack::inspect_bcpack(bc7_tiny.data(), bc7_tiny.size(), 7, declared);
        expect_true(name,
                    over.cls == C::bad_arguments && over.bytes_read == 0 &&
                        over.target_symbols_per_lane == 0,
                    ("bc7 declared " + std::to_string(declared) + " bytes refused before scratch").c_str());
    }
    return true;
}

// -------------------------------------------------------- unsupported_format

bool unsupported_format()
{
    const char* name = "unsupported_format";
    using C = InspectClass;
    const Bytes bc1 = from_hex(bc1_hex);
    const Bytes bc7 = from_hex(bc7_one_hex);
    for (unsigned format : {0u, 8u, 9u}) {
        expect_class(name, bc1, format, 512, C::unsupported_format,
                     ("bc1 stream read as format " + std::to_string(format)).c_str());
    }
    expect_class(name, bc7, 8, 16, C::unsupported_format, "bc7 stream read as format 8");
    // The refusal happens before the lanes run: no lane
    // counts are reported.
    const InspectResult got = inspect(bc1, 8, 512);
    expect_true(name, got.bytes_read == 0 && got.target_symbols_per_lane == 0,
                "an unsupported format reports no lane counts");
    return true;
}

// --------------------------------------------------- destination_misaligned

bool destination_misaligned()
{
    const char* name = "destination_misaligned";
    using C = InspectClass;
    const Bytes bc1 = from_hex(bc1_hex);
    const Bytes bc7 = from_hex(bc7_one_hex);
    expect_class(name, bc1, 1, 510, C::destination_misaligned, "bc1 510 bytes");
    expect_class(name, bc1, 1, 12, C::destination_misaligned, "bc1 12 bytes (one and a half blocks)");
    expect_class(name, bc1, 1, 1, C::destination_misaligned, "bc1 1 byte");
    expect_class(name, bc7, 7, 15, C::destination_misaligned, "bc7 15 bytes");
    expect_class(name, bc7, 7, 24, C::destination_misaligned, "bc7 24 bytes (one and a half blocks)");
    // The block size is the format's, not the stream's: the
    // same BC1 bytes are misaligned as a 16-byte-block format.
    expect_class(name, bc1, 2, 24, C::destination_misaligned, "bc1 stream as bc2, 24 bytes");
    expect_class(name, bc1, 6, 8, C::destination_misaligned, "bc1 stream as bc6, 8 bytes");
    // The refusal happens before the lanes run: no lane
    // counts are reported.
    const InspectResult got = inspect(bc1, 1, 510);
    expect_true(name, got.bytes_read == 0 && got.target_symbols_per_lane == 0,
                "a misaligned destination reports no lane counts");
    return true;
}

// ------------------------------------------------------------ bc1_ok_counts

bool bc1_ok_counts()
{
    const char* name = "bc1_ok_counts";
    using C = InspectClass;
    const Bytes bc1 = from_hex(bc1_hex);
    expect_full(name, bc1, 1, 512, C::ok, 515, 64, 64, 64, "bc1 exact");
    expect_full(name, padded(bc1, 0, 4), 1, 512, C::ok, 515, 64, 64, 64, "bc1 zero padding");
    // A request for the first part of a longer stream: every
    // lane stops at the requested count.
    expect_full(name, bc1, 1, 8, C::request_shorter_than_stream, 91, 1, 1, 1, "bc1 1 block of 64");
    expect_full(name, bc1, 1, 128, C::request_shorter_than_stream, 196, 16, 16, 16,
                "bc1 16 blocks of 64");
    expect_full(name, bc1, 1, 504, C::request_shorter_than_stream, 515, 63, 63, 63,
                "bc1 63 blocks of 64");
    // A request for more than the stream holds: every lane
    // ends at the stream's own count.
    expect_full(name, bc1, 1, 520, C::request_longer_than_stream, 515, 64, 64, 65,
                "bc1 65 blocks of 64");
    expect_full(name, bc1, 1, 8000, C::request_longer_than_stream, 515, 64, 64, 1000,
                "bc1 1000 blocks of 64");
    return true;
}

// --------------------------------------------------------- bc1_lane_failures

bool bc1_lane_failures()
{
    const char* name = "bc1_lane_failures";
    using C = InspectClass;
    const Bytes bc1 = from_hex(bc1_hex);
    // A cut stream: the input ends inside a fragment.
    expect_full(name, truncated(bc1, 514), 1, 512, C::truncated_in_fragment, 514, 63, 64, 64,
                "bc1 cut at 514");
    expect_full(name, truncated(bc1, 300), 1, 512, C::truncated_in_fragment, 300, 31, 32, 64,
                "bc1 cut at 300");
    expect_full(name, truncated(bc1, 100), 1, 512, C::truncated_in_fragment, 100, 2, 3, 64,
                "bc1 cut at 100");
    expect_full(name, truncated(bc1, 1), 1, 512, C::truncated_in_fragment, 1, 0, 0, 64, "bc1 cut at 1");
    // Damaged streams.
    expect_full(name, padded(bc1, 0x5a, 1), 1, 512, C::trailing_input, 515, 64, 64, 64,
                "bc1 one byte after the end");
    expect_class(name, with_byte(bc1, 0, 0), 1, 512, C::fragment_not_home, "bc1 first byte 0");
    expect_class(name, with_byte(bc1, 2, 11), 1, 512, C::cycle_limit, "bc1 byte 2 set to 11");
    expect_class(name, with_byte(bc1, 382, static_cast<unsigned char>(bc1[382] ^ 0x80)), 1, 512,
                 C::end_state_invalid, "bc1 byte 382 flipped");
    // A BC1 stream read with the BC7 lane layout.
    expect_full(name, bc1, 7, 1024, C::fragment_not_home, 133, 4, 4, 128, "bc1 stream as bc7");
    return true;
}

// ---------------------------------------------------------- bc7_ok_failures

bool bc7_ok_failures()
{
    const char* name = "bc7_ok_failures";
    using C = InspectClass;
    const Bytes one = from_hex(bc7_one_hex), two = from_hex(bc7_two_hex);
    expect_true(name, one.size() == 104 && two.size() == 132, "bc7 vector sizes");
    expect_full(name, one, 7, 16, C::ok, 104, 2, 2, 2, "bc7 one block exact");
    expect_full(name, padded(one, 0, 3), 7, 16, C::ok, 104, 2, 2, 2, "bc7 one block zero padding");
    expect_full(name, two, 7, 32, C::ok, 132, 4, 4, 4, "bc7 two blocks exact");
    expect_full(name, padded(two, 0x5a, 1), 7, 32, C::trailing_input, 132, 4, 4, 4,
                "bc7 two blocks one byte after the end");
    expect_full(name, two, 7, 16, C::request_shorter_than_stream, 132, 2, 2, 2, "bc7 1 block of 2");
    expect_full(name, one, 7, 32, C::request_longer_than_stream, 104, 2, 2, 4, "bc7 2 blocks of 1");
    expect_full(name, one, 7, 160, C::request_longer_than_stream, 104, 2, 2, 20, "bc7 10 blocks of 1");
    expect_full(name, two, 7, 48, C::request_longer_than_stream, 132, 4, 4, 6, "bc7 3 blocks of 2");
    expect_full(name, truncated(one, 103), 7, 16, C::truncated_in_fragment, 103, 0, 1, 2,
                "bc7 cut at 103");
    expect_full(name, truncated(one, 60), 7, 16, C::truncated_in_fragment, 60, 0, 1, 2,
                "bc7 cut at 60");
    expect_full(name, truncated(one, 1), 7, 16, C::truncated_in_fragment, 1, 0, 0, 2, "bc7 cut at 1");
    expect_class(name, with_byte(one, 0, 1), 7, 16, C::end_state_invalid, "bc7 first byte 1");
    expect_class(name, with_byte(one, 8, 0), 7, 16, C::fragment_not_home, "bc7 byte 8 zero");
    expect_full(name, two, 1, 64, C::fragment_not_home, 132, 6, 6, 8, "bc7 stream as bc1");
    // The single mode 6 block decodes to the block the vector
    // was made from.
    Bytes out(16);
    std::size_t produced = 0;
    const Bytes block = from_hex("40317204a56819be023456789abcdef0");
    expect_true(name,
                x2w_bcpack::decode_bcpack(one.data(), one.size(), 7, out.data(), out.size(), &produced) &&
                    produced == 16 && out == block,
                "bc7 one block decodes to the vector's block");
    return true;
}

// --------------------------------------------------- bc345_encoder_streams

bool bc345_encoder_streams()
{
    const char* name = "bc345_encoder_streams";
    using C = InspectClass;
    struct Layout {
        unsigned format;
        std::size_t lanes, block_bytes, symbols_per_block;
        std::uint8_t ab[12];
    };
    const Layout layouts[3] = {
        {3, 12, 16, 2, {3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7}},
        {4, 12, 8, 1, {7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5}},
        {5, 12, 16, 2, {3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5}},
    };
    bcpack_test::Rng rng{77};
    for (const Layout& l : layouts) {
        const std::string tag = "bc" + std::to_string(l.format);
        const std::size_t blocks = 40, size = blocks * l.block_bytes;
        bcpack_test::Options options;
        options.unflushed = true;
        Bytes stream;
        std::vector<std::uint16_t> symbols;
        expect_true(name,
                    bcpack_test::make_stream(l.ab, l.lanes, blocks * l.symbols_per_block, rng, options,
                                             stream, symbols),
                    (tag + " encoder").c_str());
        const InspectResult exact = inspect(stream, l.format, size);
        expect_true(name,
                    exact.cls == C::ok && exact.bytes_read == stream.size() &&
                        exact.min_symbols_per_lane == blocks * l.symbols_per_block &&
                        exact.max_symbols_per_lane == blocks * l.symbols_per_block,
                    (tag + " exact").c_str());
        expect_class(name, stream, l.format, size, C::ok, (tag + " exact agrees").c_str());
        expect_class(name, stream, l.format, size / 2, C::request_shorter_than_stream,
                     (tag + " half the blocks").c_str());
        expect_class(name, padded(stream, 0x5a, 1), l.format, size, C::trailing_input,
                     (tag + " one byte after the end").c_str());
        expect_class(name, stream, l.format, size - 1, C::destination_misaligned,
                     (tag + " misaligned").c_str());
        const InspectResult longer = inspect(stream, l.format, size * 2);
        expect_true(name,
                    (longer.cls == C::request_longer_than_stream ||
                     longer.cls == C::truncated_in_fragment) &&
                        !decodes(stream, l.format, size * 2),
                    (tag + " twice the blocks: " + x2w_bcpack::inspect_class_name(longer.cls)).c_str());
        const InspectResult cut = inspect(truncated(stream, stream.size() / 2), l.format, size);
        expect_true(name,
                    (cut.cls == C::truncated_in_fragment ||
                     cut.cls == C::request_longer_than_stream) &&
                        !decodes(truncated(stream, stream.size() / 2), l.format, size),
                    (tag + " half the stream: " + x2w_bcpack::inspect_class_name(cut.cls)).c_str());
        // A stream of another format is named by the lanes,
        // not refused as a format.
        expect_true(name, inspect(stream, l.format == 4 ? 5 : 4, size).cls != C::unsupported_format,
                    (tag + " read as another format").c_str());
    }
    return true;
}

// --------------------------------------------------- bc2_bc6_bc7_fixtures

bool bc2_bc6_bc7_fixtures()
{
    const char* name = "bc2_bc6_bc7_fixtures";
    using C = InspectClass;
    for (unsigned format : {2u, 6u}) {
        const unsigned mode = format == 6 ? 13 : 0;
        const auto symbols = bcpack_fixture::reference_symbols(format, 0, 0, mode);
        Bytes stream;
        expect_true(name, bcpack_fixture::encode(format, symbols, 1, stream),
                    ("bc" + std::to_string(format) + " fixture encoder").c_str());
        expect_class(name, stream, format, bcpack_fixture::block_bytes(format), C::ok,
                     ("bc" + std::to_string(format) + " exact").c_str());
    }

    const auto invalid_mode_symbols = bcpack_fixture::reference_symbols(6, 0, 0, 14);
    Bytes invalid_mode;
    expect_true(name, bcpack_fixture::encode(6, invalid_mode_symbols, 1, invalid_mode),
                "bc6 invalid mode fixture encoder");
    expect_class(name, invalid_mode, 6, 16, C::bc6_mode_invalid, "bc6 undefined mode");

    auto invalid_control_symbols = bcpack_fixture::reference_symbols(7, 0, 0, 0);
    invalid_control_symbols[30] = 31;
    invalid_control_symbols[31] = 3;
    Bytes invalid_control;
    expect_true(name, bcpack_fixture::encode(7, invalid_control_symbols, 1, invalid_control),
                "bc7 unmapped control fixture encoder");
    expect_class(name, invalid_control, 7, 16, C::control_code_unmapped, "bc7 unmapped control 0x07f");
    return true;
}

// ------------------------------------------------------------- lane_report

// A fragment header whose first byte names an alphabet index
// above 8 cannot come from the BC1 through BC7 layouts,
// whose indices never go below 3, so header_invalid is
// reached here through decode_lanes directly, with a
// one-lane decode at alphabet index 2.
bool lane_report()
{
    const char* name = "lane_report";
    std::vector<std::uint16_t> symbols;
    LaneReport report;
    const std::uint8_t narrow[1] = {2};
    const std::uint8_t input[3] = {0xC0, 0x00, 0x00};
    expect_true(name,
                !x2w_bcpack::decode_lanes(input, sizeof(input), narrow, 1, 1, symbols, &report) &&
                    report.failure == LaneFailure::header_invalid,
                "lane report: header names an alphabet index above 8");
    expect_true(name, x2w_bcpack::inspect_class(report.failure) == InspectClass::header_invalid,
                "lane report: header_invalid maps to header_invalid");
    expect_true(name,
                !x2w_bcpack::decode_lanes(input, sizeof(input), narrow, 0, 1, symbols, &report) &&
                    report.failure == LaneFailure::bad_arguments,
                "lane report: no lanes");
    const std::uint8_t above_limit[1] = {9};
    expect_true(name,
                !x2w_bcpack::decode_lanes(input, sizeof(input), above_limit, 1, 1, symbols, &report) &&
                    report.failure == LaneFailure::bad_arguments,
                "lane report: alphabet index above 8");
    // Without a report the call answers as before.
    expect_true(name, !x2w_bcpack::decode_lanes(input, sizeof(input), narrow, 1, 1, symbols),
                "lane decode without a report");
    return true;
}

// -------------------------------------------------- inspection_cap_boundary

bool inspection_cap_boundary()
{
    const char* name = "inspection_cap_boundary";
    using C = InspectClass;
    const Bytes bc1 = from_hex(bc1_hex);
    // Exactly at the cap the request is inspected, not
    // refused: the 515-byte stream holds 64 blocks and the
    // request asks for 2,097,152.
    expect_full(name, bc1, 1, x2w_bcpack::inspect_max_output, C::request_longer_than_stream, 515, 64, 64,
                2097152, "bc1 at exactly the inspection cap");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"layout_formats", layout_formats},
    {"class_and_names", class_and_names},
    {"bad_arguments", bad_arguments},
    {"unsupported_format", unsupported_format},
    {"destination_misaligned", destination_misaligned},
    {"bc1_ok_counts", bc1_ok_counts},
    {"bc1_lane_failures", bc1_lane_failures},
    {"bc7_ok_failures", bc7_ok_failures},
    {"bc345_encoder_streams", bc345_encoder_streams},
    {"bc2_bc6_bc7_fixtures", bc2_bc6_bc7_fixtures},
    {"lane_report", lane_report},
    {"inspection_cap_boundary", inspection_cap_boundary},
};

}  // namespace

int main(int argc, char** argv)
{
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: bcpack_inspect_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: bcpack_inspect_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: bcpack_inspect_unit: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: bcpack_inspect_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
