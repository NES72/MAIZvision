#include "inference/distributed_runner.hpp"

int main(int argc, char** argv) {
    return runDistributedInference(argc, argv, false);
}
