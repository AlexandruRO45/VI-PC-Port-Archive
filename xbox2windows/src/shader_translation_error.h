#pragma once
#include <stdexcept>
#include <string>

namespace x2w {
class UnsupportedComputeShader : public std::runtime_error {
public:
    static constexpr char internal_code[] = "internal";

    explicit UnsupportedComputeShader(const std::string &message, const char *reason_code = nullptr)
        : std::runtime_error(message), code(reason_code) {}
    const char *code;
};
} // namespace x2w
