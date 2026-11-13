#pragma once

#include <array>

namespace maizvision {

inline constexpr int kModelNumClasses = 5;
inline constexpr int kModelInputSize = 224;

inline constexpr std::array<const char*, kModelNumClasses> kModelClassNames = {
    "Common rust",
    "Gray leaf spot",
    "Healthy",
    "Leaf blight",
    "Maize streak virus",
};

}  // namespace maizvision
