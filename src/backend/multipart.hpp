#pragma once

#include <string>
#include <vector>

namespace maizvision::backend {

struct MultipartPart {
    std::string name;
    std::string filename;
    std::string contentType;
    std::string data;
};

std::string extractBoundary(const std::string& contentType);

std::vector<MultipartPart> parseMultipart(const std::string& body, const std::string& boundary);

}  // namespace maizvision::backend
