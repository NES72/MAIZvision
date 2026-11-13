#include "backend/multipart.hpp"

#include <algorithm>
#include <cctype>

namespace maizvision::backend {

namespace {

std::string toLower(std::string value) {
    for (char& character : value) {
        character = static_cast<char>(
            std::tolower(static_cast<unsigned char>(character)));
    }
    return value;
}

std::string trim(const std::string& value) {
    std::size_t start = 0;
    std::size_t end = value.size();
    while (start < end && std::isspace(static_cast<unsigned char>(value[start]))) {
        ++start;
    }
    while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return value.substr(start, end - start);
}

std::string extractQuoted(const std::string& value, const std::string& key) {
    const std::size_t position = value.find(key + "=\"");
    if (position == std::string::npos) {
        return {};
    }
    const std::size_t start = position + key.size() + 2;
    const std::size_t end = value.find('"', start);
    if (end == std::string::npos) {
        return {};
    }
    return value.substr(start, end - start);
}

}  // namespace

std::string extractBoundary(const std::string& contentType) {
    const std::string lowered = toLower(contentType);
    if (lowered.find("multipart/form-data") == std::string::npos) {
        return {};
    }
    const std::size_t position = lowered.find("boundary=");
    if (position == std::string::npos) {
        return {};
    }
    std::string boundary = trim(contentType.substr(position + 9));
    if (boundary.size() >= 2 && boundary.front() == '"' && boundary.back() == '"') {
        boundary = boundary.substr(1, boundary.size() - 2);
    }
    const std::size_t semicolon = boundary.find(';');
    if (semicolon != std::string::npos) {
        boundary = trim(boundary.substr(0, semicolon));
    }
    return boundary;
}

std::vector<MultipartPart> parseMultipart(const std::string& body, const std::string& boundary) {
    std::vector<MultipartPart> parts;
    if (boundary.empty()) {
        return parts;
    }

    const std::string delimiter = "--" + boundary;
    std::size_t cursor = body.find(delimiter);
    if (cursor == std::string::npos) {
        return parts;
    }

    while (cursor != std::string::npos) {
        const std::size_t partStart = cursor + delimiter.size();
        if (body.compare(partStart, 2, "--") == 0) {
            break;
        }

        std::size_t contentStart = partStart;
        while (contentStart < body.size() &&
               (body[contentStart] == '\r' || body[contentStart] == '\n')) {
            ++contentStart;
        }

        const std::size_t headerEnd = body.find("\r\n\r\n", contentStart);
        if (headerEnd == std::string::npos) {
            break;
        }

        const std::string headers = body.substr(contentStart, headerEnd - contentStart);
        const std::size_t contentBegin = headerEnd + 4;

        const std::size_t nextDelimiter = body.find("\r\n" + delimiter, contentBegin);
        const std::size_t contentEnd =
            nextDelimiter == std::string::npos ? body.size() : nextDelimiter;

        MultipartPart part;
        part.data = body.substr(contentBegin, contentEnd - contentBegin);

        std::size_t lineStart = 0;
        while (lineStart < headers.size()) {
            std::size_t lineEnd = headers.find("\r\n", lineStart);
            if (lineEnd == std::string::npos) {
                lineEnd = headers.size();
            }
            const std::string line = headers.substr(lineStart, lineEnd - lineStart);
            lineStart = lineEnd + 2;

            const std::size_t separator = line.find(':');
            if (separator == std::string::npos) {
                continue;
            }
            const std::string name = toLower(trim(line.substr(0, separator)));
            const std::string value = trim(line.substr(separator + 1));
            if (name == "content-disposition") {
                part.name = extractQuoted(value, "name");
                part.filename = extractQuoted(value, "filename");
            } else if (name == "content-type") {
                part.contentType = value;
            }
        }

        parts.push_back(std::move(part));

        if (nextDelimiter == std::string::npos) {
            break;
        }
        cursor = nextDelimiter + 2;
    }

    return parts;
}

}  // namespace maizvision::backend
