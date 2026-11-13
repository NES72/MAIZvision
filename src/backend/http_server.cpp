#include "backend/http_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <iostream>
#include <thread>

namespace maizvision::backend {

namespace {

constexpr int kReadTimeoutSeconds = 60;
constexpr std::size_t kChunkSize = 16384;

std::string statusReason(int status) {
    switch (status) {
        case 200:
            return "OK";
        case 204:
            return "No Content";
        case 400:
            return "Bad Request";
        case 404:
            return "Not Found";
        case 405:
            return "Method Not Allowed";
        case 409:
            return "Conflict";
        case 413:
            return "Payload Too Large";
        case 415:
            return "Unsupported Media Type";
        case 422:
            return "Unprocessable Entity";
        case 500:
            return "Internal Server Error";
        case 503:
            return "Service Unavailable";
        case 504:
            return "Gateway Timeout";
        default:
            return "OK";
    }
}

std::string toLower(std::string value) {
    for (char& character : value) {
        if (character >= 'A' && character <= 'Z') {
            character = static_cast<char>(character - 'A' + 'a');
        }
    }
    return value;
}

bool sendAll(int socketFd, const std::string& payload) {
    std::size_t sent = 0;
    while (sent < payload.size()) {
        const ssize_t written =
            ::send(socketFd, payload.data() + sent, payload.size() - sent, MSG_NOSIGNAL);
        if (written <= 0) {
            if (written < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        sent += static_cast<std::size_t>(written);
    }
    return true;
}

}  // namespace

std::string HttpRequest::header(const std::string& name) const {
    const std::string target = toLower(name);
    for (const auto& entry : headers) {
        if (entry.first == target) {
            return entry.second;
        }
    }
    return {};
}

HttpServer::HttpServer(std::string bindAddress, int port, std::size_t maxBodyBytes,
                       Handler handler)
    : bindAddress_(std::move(bindAddress)),
      port_(port),
      maxBodyBytes_(maxBodyBytes),
      handler_(std::move(handler)) {}

void HttpServer::run() {
    const int serverFd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (serverFd < 0) {
        throw std::runtime_error("No se pudo crear el socket del servidor: " +
                                 std::string(std::strerror(errno)));
    }

    int reuse = 1;
    ::setsockopt(serverFd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port_));
    if (::inet_pton(AF_INET, bindAddress_.c_str(), &address.sin_addr) != 1) {
        ::close(serverFd);
        throw std::runtime_error("Dirección de escucha inválida: " + bindAddress_);
    }

    if (::bind(serverFd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
        const std::string message = std::strerror(errno);
        ::close(serverFd);
        throw std::runtime_error("No se pudo enlazar el puerto " + std::to_string(port_) +
                                 ": " + message);
    }

    if (::listen(serverFd, 32) != 0) {
        const std::string message = std::strerror(errno);
        ::close(serverFd);
        throw std::runtime_error("No se pudo escuchar en el puerto " + std::to_string(port_) +
                                 ": " + message);
    }

    std::cout << "[backend] escuchando en http://" << bindAddress_ << ":" << port_ << std::endl;

    while (true) {
        sockaddr_in clientAddress{};
        socklen_t clientLength = sizeof(clientAddress);
        const int clientFd =
            ::accept(serverFd, reinterpret_cast<sockaddr*>(&clientAddress), &clientLength);
        if (clientFd < 0) {
            if (errno == EINTR) {
                continue;
            }
            std::cerr << "[backend] error al aceptar conexión: " << std::strerror(errno)
                      << std::endl;
            continue;
        }
        std::thread(&HttpServer::handleConnection, this, clientFd).detach();
    }
}

void HttpServer::handleConnection(int clientFd) {
    timeval timeout{};
    timeout.tv_sec = kReadTimeoutSeconds;
    ::setsockopt(clientFd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    ::setsockopt(clientFd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));

    std::string buffer;
    std::size_t headerEnd = std::string::npos;
    char chunk[kChunkSize];

    while (headerEnd == std::string::npos) {
        const ssize_t received = ::recv(clientFd, chunk, sizeof(chunk), 0);
        if (received <= 0) {
            if (received < 0 && errno == EINTR) {
                continue;
            }
            ::close(clientFd);
            return;
        }
        buffer.append(chunk, static_cast<std::size_t>(received));
        headerEnd = buffer.find("\r\n\r\n");
        if (buffer.size() > maxBodyBytes_ + 65536) {
            break;
        }
    }

    HttpResponse response;
    if (headerEnd == std::string::npos) {
        response.status = 400;
        response.body = "{\"error\":\"Solicitud incompleta\"}";
    } else {
        HttpRequest request;
        const std::string head = buffer.substr(0, headerEnd);
        std::size_t lineStart = 0;
        bool firstLine = true;

        while (lineStart < head.size()) {
            std::size_t lineEnd = head.find("\r\n", lineStart);
            if (lineEnd == std::string::npos) {
                lineEnd = head.size();
            }
            const std::string line = head.substr(lineStart, lineEnd - lineStart);
            lineStart = lineEnd + 2;

            if (firstLine) {
                firstLine = false;
                const std::size_t firstSpace = line.find(' ');
                const std::size_t secondSpace =
                    firstSpace == std::string::npos ? std::string::npos : line.find(' ', firstSpace + 1);
                if (firstSpace != std::string::npos) {
                    request.method = line.substr(0, firstSpace);
                    request.target = secondSpace == std::string::npos
                                         ? line.substr(firstSpace + 1)
                                         : line.substr(firstSpace + 1, secondSpace - firstSpace - 1);
                }
                continue;
            }

            const std::size_t separator = line.find(':');
            if (separator == std::string::npos) {
                continue;
            }
            std::string name = toLower(line.substr(0, separator));
            std::string value = line.substr(separator + 1);
            while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
                value.erase(value.begin());
            }
            request.headers.emplace_back(std::move(name), std::move(value));
        }

        const std::size_t queryStart = request.target.find('?');
        if (queryStart == std::string::npos) {
            request.path = request.target;
        } else {
            request.path = request.target.substr(0, queryStart);
            request.query = request.target.substr(queryStart + 1);
        }

        const std::string contentLengthText = request.header("content-length");
        std::size_t contentLength = 0;
        if (!contentLengthText.empty()) {
            try {
                contentLength = static_cast<std::size_t>(std::stoull(contentLengthText));
            } catch (const std::exception&) {
                contentLength = 0;
            }
        }

        if (contentLength > maxBodyBytes_) {
            response.status = 413;
            response.body =
                "{\"error\":\"El cuerpo de la solicitud supera el límite permitido\"}";
        } else {
            request.body = buffer.substr(headerEnd + 4);
            while (request.body.size() < contentLength) {
                const ssize_t received = ::recv(clientFd, chunk, sizeof(chunk), 0);
                if (received <= 0) {
                    if (received < 0 && errno == EINTR) {
                        continue;
                    }
                    break;
                }
                request.body.append(chunk, static_cast<std::size_t>(received));
            }
            if (request.body.size() > contentLength) {
                request.body.resize(contentLength);
            }
            response = handler_(request);
        }
    }

    std::string head = "HTTP/1.1 " + std::to_string(response.status) + " " +
                       statusReason(response.status) + "\r\n";
    head += "Content-Type: " + response.contentType + "\r\n";
    head += "Content-Length: " + std::to_string(response.body.size()) + "\r\n";
    for (const auto& entry : response.extraHeaders) {
        head += entry.first + ": " + entry.second + "\r\n";
    }
    head += "Connection: close\r\n\r\n";

    sendAll(clientFd, head);
    if (!response.body.empty()) {
        sendAll(clientFd, response.body);
    }
    ::close(clientFd);
}

}  // namespace maizvision::backend
