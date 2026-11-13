#include "pipeline/ring.hpp"

#include <cstring>

namespace maizvision::pipeline {

void sendFrame(int dest, const FrameHeader& header, const std::vector<std::uint8_t>& jpeg) {
    MPI_Send(&header, sizeof(FrameHeader), MPI_BYTE, dest, kTagFrame, MPI_COMM_WORLD);
    if (header.jpegSize > 0) {
        MPI_Send(jpeg.data(), header.jpegSize, MPI_BYTE, dest, kTagFrame, MPI_COMM_WORLD);
    }
}

bool recvFrame(int src, FrameHeader& header, std::vector<std::uint8_t>& jpeg) {
    MPI_Status status;
    MPI_Recv(&header, sizeof(FrameHeader), MPI_BYTE, src, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
    if (status.MPI_TAG == kTagShutdown) {
        return false;
    }
    jpeg.resize(header.jpegSize > 0 ? static_cast<std::size_t>(header.jpegSize) : 0);
    if (header.jpegSize > 0) {
        MPI_Recv(jpeg.data(), header.jpegSize, MPI_BYTE, src, kTagFrame, MPI_COMM_WORLD, &status);
    }
    return true;
}

void sendTensor(int dest, const TensorHeader& header, const std::vector<float>& values) {
    MPI_Send(&header, sizeof(TensorHeader), MPI_BYTE, dest, kTagTensor, MPI_COMM_WORLD);
    const int count = header.channels * header.height * header.width;
    if (count > 0 && !values.empty()) {
        MPI_Send(values.data(), count, MPI_FLOAT, dest, kTagTensor, MPI_COMM_WORLD);
    }
}

bool recvTensor(int src, TensorHeader& header, std::vector<float>& values) {
    MPI_Status status;
    MPI_Recv(&header, sizeof(TensorHeader), MPI_BYTE, src, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
    if (status.MPI_TAG == kTagShutdown) {
        return false;
    }
    const int count = header.channels * header.height * header.width;
    values.assign(count > 0 ? static_cast<std::size_t>(count) : 0, 0.0F);
    if (count > 0) {
        MPI_Recv(values.data(), count, MPI_FLOAT, src, kTagTensor, MPI_COMM_WORLD, &status);
    }
    return true;
}

void sendResult(int dest, const ResultHeader& header) {
    MPI_Send(&header, sizeof(ResultHeader), MPI_BYTE, dest, kTagResult, MPI_COMM_WORLD);
}

bool recvResult(int src, ResultHeader& header) {
    MPI_Status status;
    MPI_Recv(&header, sizeof(ResultHeader), MPI_BYTE, src, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
    if (status.MPI_TAG == kTagShutdown) {
        return false;
    }
    return true;
}

void sendShutdown(int dest) {
    FrameHeader h{};
    h.frameId = -1;
    MPI_Send(&h, sizeof(FrameHeader), MPI_BYTE, dest, kTagShutdown, MPI_COMM_WORLD);
}

}  // namespace maizvision::pipeline