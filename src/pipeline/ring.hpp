#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <mpi.h>

#include "vision/image_preprocessor.hpp"

namespace maizvision::pipeline {

// Identificadores de mensaje para el anillo MPI (Master -> Worker1 -> Worker2 -> Master).
constexpr int kTagFrame = 10;   // Master -> Worker1: fotograma (cabecera + JPEG)
constexpr int kTagTensor = 20;  // Worker1 -> Worker2: tensor preprocesado
constexpr int kTagResult = 30;  // Worker2 -> Master: resultado (o rechazo reenviado)
constexpr int kTagShutdown = 99; // Master -> todos: apagado ordenado

// Cabecera de un fotograma (Master -> Worker1).
struct FrameHeader {
    std::int32_t frameId = 0;
    std::int32_t width = 0;
    std::int32_t height = 0;
    std::int32_t jpegSize = 0;
    double timestamp = 0.0;
};

// Cabecera de un tensor (Worker1 -> Worker2).
struct StageTrace {
    float detectorScore=-1, maizeScore=-1, contextScore=-1, diseaseScore=-1;
    double detectorMs=0, binaryMs=0;
};
struct TensorHeader {
    StageTrace trace;
    double worker1Start = 0, worker1Ms = 0;
    int bbox[4] = {};
    std::int32_t frameId = 0;
    std::int32_t channels = 3;
    std::int32_t height = 224;
    std::int32_t width = 224;
};

// Resultado (Worker2 -> Master), incluyendo rechazos reenviados por Worker2.
struct ResultHeader {
    StageTrace trace;
    double worker1Start = 0, worker2Start = 0;
    int bbox[4] = {};
    std::int32_t frameId = 0;
    std::int32_t valid = 0;        // 1 = diagnostico valido
    char reason[64] = {};
    char className[64] = {};
    std::int32_t classId = -1;
    float probabilities[5] = {};
    double stageMs[3] = {};        // worker1, worker2, total
};

// --- Envio/recepcion de fotogramas (Master <-> Worker1) ----------------------

// Master: envia un fotograma a Worker1. Bloqueante.
void sendFrame(int dest, const FrameHeader& header, const std::vector<std::uint8_t>& jpeg);

// Worker1: recibe un fotograma de Master. Bloqueante. Devuelve false si es shutdown.
bool recvFrame(int src, FrameHeader& header, std::vector<std::uint8_t>& jpeg);

// --- Envio/recepcion de tensores (Worker1 <-> Worker2) -----------------------

// Worker1: envia un tensor preprocesado a Worker2.
void sendTensor(int dest, const TensorHeader& header, const std::vector<float>& values);

// Worker2: recibe un tensor de Worker1. Bloqueante.
bool recvTensor(int src, TensorHeader& header, std::vector<float>& values);

// --- Envio/recepcion de resultados (Worker2 -> Master) -----------------------

// Worker2: envia un resultado a Master.
void sendResult(int dest, const ResultHeader& header);

// Master: recibe un resultado de Worker2. Bloqueante.
bool recvResult(int src, ResultHeader& header);

// --- Apagado -----------------------------------------------------------------

void sendShutdown(int dest);

}  // namespace maizvision::pipeline
