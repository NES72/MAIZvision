#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <atomic>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <mpi.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "backend/analyzer.hpp"
#include "backend/http_server.hpp"
#include "backend/multipart.hpp"
#include "inference/model_metadata.hpp"
#include "inference/onnx_classifier.hpp"
#include "pipeline/quality_gate.hpp"
#include "pipeline/ring.hpp"
#include "pipeline/dispatcher.hpp"
#include "pipeline/leaf_detector.hpp"
#include "vision/image_preprocessor.hpp"

using namespace maizvision;
using namespace maizvision::backend;
using namespace maizvision::pipeline;

double clockMs() { return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Metricas del pipeline (F6).
std::atomic<long long> g_totalFrames{0};
std::atomic<long long> g_acceptedFrames{0};
std::atomic<long long> g_rejectedFrames{0};
std::atomic<long long> g_droppedFrames{0};
std::mutex g_timingMutex;
double g_totalWallMs = 0.0;
double g_minWallMs = 1e9;
double g_maxWallMs = 0.0;
std::chrono::steady_clock::time_point g_startTime = std::chrono::steady_clock::now();

std::string jsonString(const std::string& value) {
    std::string result = "\"";
    for (char c : value) {
        if (c == '"') result += "\\\"";
        else if (c == '\\') result += "\\\\";
        else if (c == '\n') result += "\\n";
        else result += c;
    }
    result += "\"";
    return result;
}

std::string jsonNumber(double value) {
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(6) << value;
    std::string result = stream.str();
    if (result == "-0.000000") result = "0.000000";
    return result;
}

std::string jsonInteger(long long value) { return std::to_string(value); }

std::string normalizePath(const std::string& path) {
    if (path.rfind("/api", 0) == 0) {
        const std::string trimmed = path.substr(4);
        return trimmed.empty() ? "/" : trimmed;
    }
    return path;
}

std::string environmentValue(const std::string& name, const std::string& fallback) {
    const char* value = std::getenv(name.c_str());
    return (value != nullptr && value[0] != '\0') ? std::string(value) : fallback;
}

int environmentNumber(const std::string& name, int fallback) {
    const char* value = std::getenv(name.c_str());
    if (value == nullptr || value[0] == '\0') return fallback;
    try { return std::stoi(value); } catch (...) { return fallback; }
}

// Worker1 loop.
void runWorker1() {
    std::unique_ptr<LeafDetector> detector;
    std::unique_ptr<OnnxClassifier> binary;
    try { binary=std::make_unique<OnnxClassifier>(environmentValue("MAIZVISION_LEAF_GATE","/cluster/fase27/leaf_gate/leaf_gate.onnx"),1,2,std::vector<std::string>{"HOJA_MAIZ","NO_HOJA_MAIZ"}); }
    catch(const std::exception& e) { std::cerr << "[worker1] " << e.what() << std::endl; }
    try { detector=std::make_unique<LeafDetector>(environmentValue("MAIZVISION_DETECTOR","/cluster/fase27/leaf_detector.onnx")); }
    catch(const std::exception& e) { std::cerr << "[worker1] " << e.what() << std::endl; }
    const bool benchmarkOnly=environmentValue("MAIZVISION_FULL_FRAME_BENCHMARK","0")=="1";
    const bool contextCheck=environmentValue("MAIZVISION_CONTEXT_CHECK","0")=="1";
    const float minScore=std::stof(environmentValue("MAIZVISION_DETECTOR_SCORE","0.25"));
    while (true) {
        FrameHeader frame{};
        std::vector<std::uint8_t> jpeg;
        if (!recvFrame(0, frame, jpeg)) break;
        if (frame.frameId < 0) {
            TensorHeader end{}; end.frameId=-1; end.channels=0; sendTensor(2,end,{});
            break;
        }

        const auto t0 = std::chrono::steady_clock::now();
        ResultHeader rh{};
        rh.worker1Start = clockMs();
        rh.frameId = frame.frameId;
        rh.valid = 0;
        std::strncpy(rh.reason, "decode_error", 63);
        std::strncpy(rh.className, "", 63);

        cv::Mat rgb;
        try {
            const cv::Mat bgr = cv::imdecode(jpeg, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
            if (bgr.empty()) throw std::runtime_error("decode failed");
            cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        } catch (...) {
            const auto t1 = std::chrono::steady_clock::now();
            rh.stageMs[0] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            sendResult(0, rh);
            continue;
        }

        QualityGateResult gate = evaluateQuality(rgb, QualityGateConfig{});
        if (!gate.valid) {
            const auto t1 = std::chrono::steady_clock::now();
            rh.valid = 0;
            std::strncpy(rh.reason, gate.reason.c_str(), 63);
            rh.stageMs[0] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            sendResult(0, rh);
            continue;
        }

        ImageTensor tensor;
        cv::Rect roi(0,0,rgb.cols,rgb.rows);
        try {
            std::string rejection;
            if (detector) {
                auto start=clockMs(); auto box=detector->detect(rgb,minScore,rh.trace.detectorScore);
                rh.trace.detectorMs=clockMs()-start;
                if (box) {roi=*box; rh.bbox[0]=roi.x;rh.bbox[1]=roi.y;rh.bbox[2]=roi.width;rh.bbox[3]=roi.height;} else rejection="detector_no_leaf";
            } else if (!benchmarkOnly) rejection="detector_unavailable";
            if (rejection.empty()) {
                tensor = preprocessRgb(rgb(roi), PreprocessConfig{});
                if (!binary) rejection="validation_unavailable";
                else {
                    auto start=clockMs(); auto pred=binary->predict(tensor); rh.trace.maizeScore=pred.probabilities.at(0);
                    if (pred.classId!=0) rejection="not_maize";
                    else if(contextCheck && detector && roi!=cv::Rect(0,0,rgb.cols,rgb.rows)) {
                        auto context=binary->predict(preprocessRgb(rgb,PreprocessConfig{}));
                        rh.trace.contextScore=context.probabilities.at(0);
                        if(context.classId!=0) rejection="context_uncertain";
                    }
                    rh.trace.binaryMs=clockMs()-start;
                }
            }
            if (!rejection.empty()) {
                std::strncpy(rh.reason,rejection.c_str(),63); rh.stageMs[0]=clockMs()-rh.worker1Start;
                sendResult(0,rh); continue;
            }
        } catch (...) {
            const auto t1 = std::chrono::steady_clock::now();
            rh.valid = 0;
            std::strncpy(rh.reason, "preprocess_error", 63);
            rh.stageMs[0] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            sendResult(0, rh);
            continue;
        }

        TensorHeader th{};
        th.trace=rh.trace;
        th.worker1Start=rh.worker1Start; th.worker1Ms=clockMs()-rh.worker1Start;
        if (detector) { th.bbox[0]=roi.x; th.bbox[1]=roi.y; th.bbox[2]=roi.width; th.bbox[3]=roi.height; }
        th.frameId = frame.frameId;
        th.channels = tensor.channels;
        th.height = tensor.height;
        th.width = tensor.width;
        sendTensor(2, th, tensor.values);
    }
}

void runWorker2(const std::string& modelPath) {
    std::vector<std::string> classNames(maizvision::kModelClassNames.begin(), maizvision::kModelClassNames.end());
    OnnxClassifier classifier(modelPath, 1, maizvision::kModelNumClasses, classNames);
    const float minConfidence=std::stof(environmentValue("MAIZVISION_DISEASE_CONFIDENCE","0.5"));
    while (true) {
        TensorHeader th{};
        std::vector<float> values;
        if (!recvTensor(1, th, values)) break;
        if (th.frameId < 0) break;

        const auto t0 = std::chrono::steady_clock::now();
        ResultHeader rh{};
        rh.frameId = th.frameId;
        rh.trace=th.trace;
        rh.worker1Start=th.worker1Start; rh.stageMs[0]=th.worker1Ms; rh.worker2Start=clockMs();
        std::copy_n(th.bbox,4,rh.bbox);

        if (th.channels == 0) {
            rh.valid = 0;
            std::strncpy(rh.reason, "rejected_by_worker1", 63);
            std::strncpy(rh.className, "", 63);
            rh.classId = -1;
            const auto t1 = std::chrono::steady_clock::now();
            rh.stageMs[1] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            sendResult(0, rh);
            continue;
        }

        ImageTensor tensor;
        tensor.channels = th.channels;
        tensor.height = th.height;
        tensor.width = th.width;
        tensor.values = std::move(values);

        try {
            Prediction pred = classifier.predict(tensor);
            rh.trace.diseaseScore=pred.confidence;
            if (!(pred.confidence>=minConfidence)) {
                std::strncpy(rh.reason,"uncertain",63); rh.stageMs[1]=clockMs()-rh.worker2Start; sendResult(0,rh); continue;
            }
            rh.valid = 1;
            std::strncpy(rh.reason, "ok", 63);
            std::strncpy(rh.className, pred.className.c_str(), 63);
            rh.classId = pred.classId;
            for (int i = 0; i < 5; ++i) {
                rh.probabilities[i] = pred.probabilities[i];
            }
        } catch (...) {
            rh.valid = 0;
            std::strncpy(rh.reason, "inference_error", 63);
            rh.classId = -1;
        }

        const auto t1 = std::chrono::steady_clock::now();
        rh.stageMs[1] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        sendResult(0, rh);
    }
}

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);

    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (provided<MPI_THREAD_SERIALIZED || size!=3) { std::cerr << "Pipeline requires 3 ranks and MPI_THREAD_SERIALIZED\n"; MPI_Abort(MPI_COMM_WORLD,1); }
    cv::setNumThreads(1);

    std::string modelPath = "/cluster/fase27/model.onnx";
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            modelPath = argv[++i];
        }
    }

    if (rank == 1) {
        runWorker1();
        MPI_Finalize();
        return 0;
    }
    if (rank == 2) {
        runWorker2(modelPath);
        MPI_Finalize();
        return 0;
    }

    // Rank 0: Master with HTTP server.
    AnalyzerConfig config;
    config.modelPath = environmentValue("MAIZVISION_MODEL", config.modelPath);
    config.binDir = environmentValue("MAIZVISION_BIN_DIR", config.binDir);
    config.uploadDir = environmentValue("MAIZVISION_UPLOAD_DIR", config.uploadDir);
    config.hostfile = environmentValue("MAIZVISION_MPI_HOSTFILE", config.hostfile);
    config.mpiRanks = environmentNumber("MAIZVISION_MPI_RANKS", config.mpiRanks);
    config.timeoutSeconds = environmentNumber("MAIZVISION_TIMEOUT_SECONDS", config.timeoutSeconds);

    const int port = environmentNumber("MAIZVISION_BACKEND_PORT", 8000);
    const std::string bindAddress = environmentValue("MAIZVISION_BACKEND_HOST", "0.0.0.0");
    const std::size_t maxBodyBytes = 12ULL * 1024ULL * 1024ULL;

    std::cout << "[pipeline] master ready, ranks=" << size << std::endl;

    std::atomic<int> frameCounter{0};
    Dispatcher dispatcher;

    HttpServer server(bindAddress, port, maxBodyBytes,
        [&config, &frameCounter, &dispatcher, size]
        (const HttpRequest& request) -> HttpResponse {
            HttpResponse response;
            const std::string origin = request.header("origin");
            std::istringstream allowed(environmentValue("MAIZVISION_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173"));
            for (std::string value; std::getline(allowed,value,',');) if (!origin.empty() && value==origin) {
                response.extraHeaders.emplace_back("Access-Control-Allow-Origin",origin);
                response.extraHeaders.emplace_back("Vary","Origin"); break;
            }
            response.extraHeaders.emplace_back("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            response.extraHeaders.emplace_back("Access-Control-Allow-Headers", "Content-Type");

            if (request.method == "OPTIONS") {
                response.status = 204;
                response.contentType = "text/plain; charset=utf-8";
                return response;
            }

            const std::string path = normalizePath(request.path);

            if (request.method == "GET" && path == "/metrics") {
                response.status = 200;
                const auto now = std::chrono::steady_clock::now();
                const double elapsed = std::chrono::duration<double>(now - g_startTime).count();
                double avgWall = 0, minWall = 0, maxWall = 0;
                {
                    std::lock_guard<std::mutex> tlock(g_timingMutex);
                    long long total = g_totalFrames.load();
                    avgWall = total > 0 ? g_totalWallMs / total : 0.0;
                    minWall = (g_minWallMs < 1e9) ? g_minWallMs : 0.0;
                    maxWall = g_maxWallMs;
                }
                std::ostringstream m;
                m << "{\"service\":\"maizvision-pipeline\""
                  << ",\"uptime_s\":" << std::fixed << std::setprecision(1) << elapsed
                  << ",\"frames_total\":" << g_totalFrames.load()
                  << ",\"frames_accepted\":" << g_acceptedFrames.load()
                  << ",\"frames_rejected\":" << g_rejectedFrames.load()
                  << ",\"frames_dropped\":" << dispatcher.dropped.load()
                  << ",\"fps\":" << std::setprecision(2) << (elapsed > 0 ? (double)g_totalFrames.load() / elapsed : 0.0)
                  << ",\"latency_ms\":{\"avg\":" << std::setprecision(3) << avgWall
                  << ",\"min\":" << minWall
                  << ",\"max\":" << maxWall << "}"
                  << ",\"ranks\":" << size << "}";
                response.body = m.str();
                return response;
            }

            if (request.method == "GET" && path == "/health") {
                response.status = 200;
                std::ostringstream h;
                h << "{\"status\":\"ok\",\"service\":\"maizvision-pipeline\","
                  << "\"mpi\":{\"ranks\":" << size << "},"
                   << "\"dropped_frames\":" << dispatcher.dropped.load() << "}";
                response.body = h.str();
                return response;
            }

            if (request.method == "POST" && path == "/analyze") {
                const std::string contentType = request.header("content-type");
                const std::string boundary = extractBoundary(contentType);
                if (boundary.empty()) {
                    response.status = 415;
                    response.body = "{\"error\":\"Se requiere multipart/form-data con la imagen\"}";
                    return response;
                }
                const std::vector<MultipartPart> parts = parseMultipart(request.body, boundary);
                const MultipartPart* imagePart = nullptr;
                std::string mode;
                for (const auto& part : parts) {
                    if (part.name == "image" && !part.filename.empty()) imagePart = &part;
                    else if (part.name == "mode") mode = part.data;
                }
                if (imagePart == nullptr) {
                    response.status = 422;
                    response.body = "{\"error\":\"No se recibio el campo 'image'\"}";
                    return response;
                }
                if (mode.empty()) mode = "sequential";
                if (imagePart->data.empty()) {
                    response.status = 422;
                    response.body = "{\"error\":\"El archivo de imagen esta vacio\"}";
                    return response;
                }

                const int frameId = ++frameCounter;
                FrameHeader fh{};
                fh.frameId = frameId;
                fh.jpegSize = static_cast<int>(imagePart->data.size());
                fh.timestamp = std::chrono::duration<double>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();

                std::vector<std::uint8_t> jpeg(imagePart->data.begin(), imagePart->data.end());

                const double started=clockMs();
                ResultHeader result{};
                auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::seconds(config.timeoutSeconds);
                auto reply=dispatcher.submit(fh,std::move(jpeg),deadline);
                if (reply.wait_until(deadline)!=std::future_status::ready) {
                    response.status = 504;
                    response.body = "{\"error\":\"Timeout esperando resultado del pipeline\"}";
                    return response;
                }
                try { result=reply.get(); } catch(const std::exception&) {
                    response.status=429; response.body="{\"error\":\"Fotograma descartado\"}"; return response;
                }
                const double wall=clockMs()-started;

                // Registrar metricas (F6).
                g_totalFrames.fetch_add(1);
                if (result.valid) g_acceptedFrames.fetch_add(1);
                else g_rejectedFrames.fetch_add(1);
                {
                    std::lock_guard<std::mutex> tlock(g_timingMutex);
                    double w = wall;
                    g_totalWallMs += w;
                    if (w < g_minWallMs) g_minWallMs = w;
                    if (w > g_maxWallMs) g_maxWallMs = w;
                }

                std::ostringstream body;
                body << "{\"valid\":" << (result.valid ? "true" : "false")
                     << ",\"reason\":" << jsonString(std::string(result.reason))
                     << ",\"class_id\":" << result.classId
                     << ",\"class_name\":" << jsonString(std::string(result.className))
                     << ",\"confidence\":" << jsonNumber(result.probabilities[result.classId >= 0 && result.classId < 5 ? result.classId : 0])
                     << ",\"probabilities\":[";
                for (int i = 0; i < 5; ++i) {
                    if (i > 0) body << ",";
                    body << "{\"class_name\":" << jsonString(std::string(kModelClassNames[i]))
                         << ",\"probability\":" << jsonNumber(result.probabilities[i]) << "}";
                }
                body << "],\"mode\":\"pipeline\""
                     << ",\"detector_score\":" << jsonNumber(result.trace.detectorScore) << ",\"detector_ms\":" << jsonNumber(result.trace.detectorMs)
                     << ",\"maize_score\":" << jsonNumber(result.trace.maizeScore) << ",\"context_maize_score\":" << jsonNumber(result.trace.contextScore)
                     << ",\"binary_ms\":" << jsonNumber(result.trace.binaryMs) << ",\"disease_score\":" << jsonNumber(result.trace.diseaseScore)
                     << ",\"leaf_roi_verified\":" << (result.valid && result.bbox[2]>0 && result.bbox[3]>0 ? "true":"false")
                     << ",\"work_ms\":" << jsonNumber(result.stageMs[1])
                     << ",\"wall_ms\":" << jsonNumber(wall)
                     << ",\"frame_id\":" << frameId << ",\"worker1_start_ms\":" << jsonNumber(result.worker1Start)
                     << ",\"worker1_ms\":" << jsonNumber(result.stageMs[0]) << ",\"worker2_start_ms\":" << jsonNumber(result.worker2Start)
                     << ",\"bbox\":" << (result.bbox[2] ? ("["+std::to_string(result.bbox[0])+","+std::to_string(result.bbox[1])+","+std::to_string(result.bbox[2])+","+std::to_string(result.bbox[3])+"]") : "null")
                     << ",\"model_load_ms\":0"
                     << ",\"ranks\":" << size
                     << ",\"filename\":" << jsonString(imagePart->filename)
                     << "}";
                response.status = 200;
                response.body = body.str();
                return response;
            }

            response.status = 404;
            response.body = "{\"error\":\"Ruta no encontrada\"}";
            return response;
        });

    std::thread owner([&]{dispatcher.pump();});
    server.run();
    dispatcher.stopping=true; owner.join();

    // Shutdown: send shutdown to workers.
    FrameHeader sh{}; sh.frameId = -1;
    MPI_Send(&sh, sizeof(FrameHeader), MPI_BYTE, 1, kTagFrame, MPI_COMM_WORLD);
    // Worker2 accepts tensors only from Worker1 (which forwards termination).

    MPI_Finalize();
    return 0;
}
