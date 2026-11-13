#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace maizvision::backend {

struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string query;
    std::string body;
    std::vector<std::pair<std::string, std::string>> headers;

    std::string header(const std::string& name) const;
};

struct HttpResponse {
    int status = 200;
    std::string contentType = "application/json; charset=utf-8";
    std::string body;
    std::vector<std::pair<std::string, std::string>> extraHeaders;
};

class HttpServer {
public:
    using Handler = std::function<HttpResponse(const HttpRequest&)>;

    HttpServer(std::string bindAddress, int port, std::size_t maxBodyBytes, Handler handler);

    void run();

private:
    void handleConnection(int clientFd);

    std::string bindAddress_;
    int port_;
    std::size_t maxBodyBytes_;
    Handler handler_;
};

}  // namespace maizvision::backend
