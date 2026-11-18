#include "inference/distributed_runner.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpi.h>
#include <omp.h>

#include "core/metrics.hpp"
#include "inference/distributed_common.hpp"
#include "inference/model_metadata.hpp"
#include "inference/onnx_classifier.hpp"

namespace {

using maizvision::distributed::ImageRun;
using maizvision::distributed::ManifestRow;
using maizvision::distributed::Options;
using maizvision::distributed::ResultRecord;
using maizvision::distributed::Task;
using maizvision::distributed::Timing;
using maizvision::distributed::WorkerStats;

constexpr int kTaskTag = 100;
constexpr int kStatsTag = 200;
constexpr int kResultTag = 201;

void copyText(char* destination, std::size_t size, const std::string& text) {
    if (size == 0) {
        return;
    }
    std::snprintf(destination, size, "%s", text.c_str());
}

Task makeTask(int index, const ManifestRow& row) {
    if (row.imagePath.size() >= maizvision::distributed::kMaxTaskPath) {
        throw std::runtime_error("Ruta de imagen demasiado larga para MPI: " + row.imagePath);
    }
    Task task;
    task.index = index;
    task.trueId = row.trueId;
    copyText(task.imagePath, sizeof(task.imagePath), row.imagePath);
    return task;
}

std::string processorName() {
    char name[MPI_MAX_PROCESSOR_NAME]{};
    int length = 0;
    MPI_Get_processor_name(name, &length);
    return std::string(name, static_cast<std::size_t>(length));
}

void printCsv(std::ostream& output, const std::vector<ManifestRow>& rows,
              const std::vector<ResultRecord>& results, int total) {
    maizvision::distributed::writeCsvHeader(output);
    for (int index = 0; index < total; ++index) {
        if (results[static_cast<std::size_t>(index)].index != index) {
            throw std::runtime_error("Faltan resultados para el indice " + std::to_string(index));
        }
        const ImageRun run =
            maizvision::distributed::makeImageRun(results[static_cast<std::size_t>(index)]);
        maizvision::distributed::writeCsvRow(output, rows[static_cast<std::size_t>(index)], run);
    }
}

double macroF1(const maizvision::ClassificationMetrics& metrics) {
    if (metrics.f1Score.empty()) {
        return 0.0;
    }
    const double sum =
        std::accumulate(metrics.f1Score.begin(), metrics.f1Score.end(), 0.0);
    return sum / static_cast<double>(metrics.f1Score.size());
}

}

int runDistributedInference(int argc, char** argv, bool hybrid) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const double programStart = MPI_Wtime();
    const std::string host = processorName();

    try {
        const Options options = maizvision::distributed::parseOptions(argc, argv, hybrid);
        if (options.help) {
            if (rank == 0) {
                maizvision::distributed::printUsage(
                    hybrid ? "maizvision_inference_hybrid" : "maizvision_inference_mpi", hybrid);
            }
            MPI_Finalize();
            return 0;
        }

        if (size <= 0) {
            throw std::runtime_error("MPI no reporto ningun proceso");
        }

        std::vector<ManifestRow> rows;
        if (rank == 0) {
            rows = maizvision::distributed::readManifest(options.manifest);
            if (options.limit > 0 && static_cast<int>(rows.size()) > options.limit) {
                rows.resize(static_cast<std::size_t>(options.limit));
            }
        }

        int total = rank == 0 ? static_cast<int>(rows.size()) : 0;
        MPI_Bcast(&total, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (total <= 0) {
            throw std::runtime_error("El manifiesto no contiene imagenes");
        }

        const std::vector<int> counts = maizvision::distributed::computeCounts(total, size);
        const std::vector<int> displacements =
            maizvision::distributed::computeDisplacements(counts);
        const int localCount = counts[static_cast<std::size_t>(rank)];

        const auto modelStart = MPI_Wtime();
        std::vector<std::string> classNames(maizvision::kModelClassNames.begin(), maizvision::kModelClassNames.end());
    maizvision::OnnxClassifier classifier(options.model, 1, maizvision::kModelNumClasses, classNames);
        const double modelLoadMs = (MPI_Wtime() - modelStart) * 1000.0;

        MPI_Barrier(MPI_COMM_WORLD);
        const double distributedStart = MPI_Wtime();
        const double distributionStart = MPI_Wtime();

        std::vector<Task> tasks(static_cast<std::size_t>(localCount));
        if (rank == 0) {
            for (int target = 0; target < size; ++target) {
                const int targetCount = counts[static_cast<std::size_t>(target)];
                std::vector<Task> targetTasks(static_cast<std::size_t>(targetCount));
                for (int index = 0; index < targetCount; ++index) {
                    const int globalIndex =
                        displacements[static_cast<std::size_t>(target)] + index;
                    targetTasks[static_cast<std::size_t>(index)] =
                        makeTask(globalIndex, rows[static_cast<std::size_t>(globalIndex)]);
                }
                if (target == rank) {
                    tasks = std::move(targetTasks);
                } else if (targetCount > 0) {
                    MPI_Send(targetTasks.data(),
                             static_cast<int>(targetTasks.size() * sizeof(Task)),
                             MPI_BYTE, target, kTaskTag, MPI_COMM_WORLD);
                }
            }
        } else if (localCount > 0) {
            MPI_Recv(tasks.data(), static_cast<int>(tasks.size() * sizeof(Task)), MPI_BYTE, 0,
                     kTaskTag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        const double distributionMs = (MPI_Wtime() - distributionStart) * 1000.0;

        int actualThreads = 1;
        if (hybrid) {
            omp_set_dynamic(0);
            omp_set_num_threads(options.threads);
#pragma omp parallel num_threads(options.threads)
            {
#pragma omp single
                actualThreads = omp_get_num_threads();
            }
        }

        std::vector<ResultRecord> localResults(static_cast<std::size_t>(localCount));
        std::vector<std::string> localErrors(static_cast<std::size_t>(localCount));
        const double processStart = MPI_Wtime();

        if (hybrid) {
#pragma omp parallel for schedule(static) num_threads(options.threads)
            for (int index = 0; index < localCount; ++index) {
                try {
                    const Task& task = tasks[static_cast<std::size_t>(index)];
                    const std::string path =
                        maizvision::distributed::resolveImagePath(options.imageRoot,
                                                                   task.imagePath);
                    const ImageRun run = maizvision::distributed::runImage(path, classifier);
                    localResults[static_cast<std::size_t>(index)] =
                        maizvision::distributed::makeResultRecord(task.index, run);
                } catch (const std::exception& error) {
                    localErrors[static_cast<std::size_t>(index)] = error.what();
                }
            }
        } else {
            for (int index = 0; index < localCount; ++index) {
                try {
                    const Task& task = tasks[static_cast<std::size_t>(index)];
                    const std::string path =
                        maizvision::distributed::resolveImagePath(options.imageRoot,
                                                                   task.imagePath);
                    const ImageRun run = maizvision::distributed::runImage(path, classifier);
                    localResults[static_cast<std::size_t>(index)] =
                        maizvision::distributed::makeResultRecord(task.index, run);
                } catch (const std::exception& error) {
                    localErrors[static_cast<std::size_t>(index)] = error.what();
                }
            }
        }

        const double processMs = (MPI_Wtime() - processStart) * 1000.0;

        WorkerStats localStats;
        localStats.rank = rank;
        localStats.images = localCount;
        localStats.requestedThreads = hybrid ? options.threads : 1;
        localStats.actualThreads = actualThreads;
        localStats.modelLoadMs = modelLoadMs;
        localStats.processMs = processMs;
        localStats.maxRssKb = maizvision::distributed::maximumResidentSetKb();
        localStats.cgroupPeakBytes =
            maizvision::distributed::readUint64File("/sys/fs/cgroup/memory.peak");
        copyText(localStats.host, sizeof(localStats.host), host);
        for (const std::string& error : localErrors) {
            if (!error.empty()) {
                localStats.errors++;
                if (localStats.firstError[0] == '\0') {
                    copyText(localStats.firstError, sizeof(localStats.firstError), error);
                }
            }
        }

        const double gatherStart = MPI_Wtime();
        std::vector<ResultRecord> globalResults(static_cast<std::size_t>(total));
        std::vector<WorkerStats> allStats(static_cast<std::size_t>(size));
        allStats[static_cast<std::size_t>(rank)] = localStats;

        if (rank == 0) {
            for (int index = 0; index < localCount; ++index) {
                const ResultRecord& record = localResults[static_cast<std::size_t>(index)];
                if (record.index >= 0 && record.index < total) {
                    globalResults[static_cast<std::size_t>(record.index)] = record;
                }
            }

            for (int source = 1; source < size; ++source) {
                WorkerStats remoteStats;
                MPI_Recv(&remoteStats, static_cast<int>(sizeof(WorkerStats)), MPI_BYTE, source,
                         kStatsTag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                allStats[static_cast<std::size_t>(source)] = remoteStats;

                const int sourceCount = counts[static_cast<std::size_t>(source)];
                if (sourceCount > 0) {
                    std::vector<ResultRecord> remoteResults(
                        static_cast<std::size_t>(sourceCount));
                    MPI_Recv(remoteResults.data(),
                             static_cast<int>(remoteResults.size() * sizeof(ResultRecord)),
                             MPI_BYTE, source, kResultTag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    for (const ResultRecord& record : remoteResults) {
                        if (record.index >= 0 && record.index < total) {
                            globalResults[static_cast<std::size_t>(record.index)] = record;
                        }
                    }
                }
            }
        } else {
            MPI_Send(&localStats, static_cast<int>(sizeof(WorkerStats)), MPI_BYTE, 0,
                     kStatsTag, MPI_COMM_WORLD);
            if (localCount > 0) {
                MPI_Send(localResults.data(),
                         static_cast<int>(localResults.size() * sizeof(ResultRecord)), MPI_BYTE,
                         0, kResultTag, MPI_COMM_WORLD);
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);
        const double gatherMs = rank == 0 ? (MPI_Wtime() - gatherStart) * 1000.0 : 0.0;
        const double distributedMs = rank == 0 ? (MPI_Wtime() - distributedStart) * 1000.0 : 0.0;

        int totalErrors = 0;
        double maxModelLoadMs = 0.0;
        double maxProcessMs = 0.0;
        long maxRssKb = 0;
        for (const WorkerStats& stats : allStats) {
            totalErrors += stats.errors;
            maxModelLoadMs = std::max(maxModelLoadMs, stats.modelLoadMs);
            maxProcessMs = std::max(maxProcessMs, stats.processMs);
            maxRssKb = std::max(maxRssKb, stats.maxRssKb);
        }

        if (rank == 0) {
            if (totalErrors > 0) {
                std::cerr << "Errores de inferencia: " << totalErrors << "\n";
                for (const WorkerStats& stats : allStats) {
                    if (stats.errors > 0) {
                        std::cerr << "rank=" << stats.rank << " errors=" << stats.errors
                                  << " first_error=" << stats.firstError << "\n";
                    }
                }
                MPI_Abort(MPI_COMM_WORLD, 2);
            }

            std::ofstream outputFile;
            std::ostream* output = &std::cout;
            if (!options.output.empty()) {
                outputFile.open(options.output);
                if (!outputFile) {
                    throw std::runtime_error("No se pudo abrir la salida: " + options.output);
                }
                output = &outputFile;
            }

            printCsv(*output, rows, globalResults, total);
            outputFile.close();

            Timing aggregate;
            std::vector<int> predictions;
            std::vector<int> truths;
            for (int index = 0; index < total; ++index) {
                const ResultRecord& record = globalResults[static_cast<std::size_t>(index)];
                aggregate.readMs += record.readMs;
                aggregate.preprocessMs += record.preprocessMs;
                aggregate.inferenceMs += record.inferenceMs;
                if (rows[static_cast<std::size_t>(index)].trueId >= 0) {
                    predictions.push_back(record.classId);
                    truths.push_back(rows[static_cast<std::size_t>(index)].trueId);
                }
            }

            const maizvision::ClassificationMetrics metrics =
                maizvision::evaluatePredictions(predictions, truths);
            const double macroF1Value = macroF1(metrics);
            const double totalProgramMs = (MPI_Wtime() - programStart) * 1000.0;

            std::cout << std::fixed << std::setprecision(3)
                      << "mode=" << (hybrid ? "hybrid" : "mpi") << "\n"
                      << "ranks=" << size << "\n"
                      << "images=" << total << "\n"
                      << "requested_threads=" << (hybrid ? options.threads : 1) << "\n"
                      << "onnx_intra_threads=1\n"
                      << "model_load_ms=" << maxModelLoadMs << "\n"
                      << "distribution_ms=" << distributionMs << "\n"
                      << "gather_ms=" << gatherMs << "\n"
                      << "distributed_ms=" << distributedMs << "\n"
                      << "total_program_ms=" << totalProgramMs << "\n"
                      << "aggregate_read_ms=" << aggregate.readMs << "\n"
                      << "aggregate_preprocess_ms=" << aggregate.preprocessMs << "\n"
                      << "aggregate_inference_ms=" << aggregate.inferenceMs << "\n"
                      << "max_process_ms=" << maxProcessMs << "\n";
            if (distributedMs > 0.0) {
                std::cout << "images_per_second="
                          << static_cast<double>(total) / (distributedMs / 1000.0) << "\n";
            }
            std::cout.unsetf(std::ios::fixed);
            std::cout << std::setprecision(6)
                      << "correct=" << metrics.correct << "\n"
                      << "accuracy=" << metrics.accuracy << "\n"
                      << "macro_f1=" << macroF1Value << "\n"
                      << "max_rss_kb=" << maxRssKb << "\n"
                      << "cgroup_memory_peak_bytes="
                      << maizvision::distributed::readUint64File(
                             "/sys/fs/cgroup/memory.peak")
                      << "\n";

            for (const WorkerStats& stats : allStats) {
                std::cout << "rank=" << stats.rank << " host=" << stats.host
                          << " images=" << stats.images << " errors=" << stats.errors
                          << " requested_threads=" << stats.requestedThreads
                          << " actual_threads=" << stats.actualThreads
                          << " model_load_ms=" << std::fixed << std::setprecision(3)
                          << stats.modelLoadMs << " process_ms=" << stats.processMs
                          << " max_rss_kb=" << stats.maxRssKb
                          << " cgroup_memory_peak_bytes=" << stats.cgroupPeakBytes << "\n";
                std::cout.unsetf(std::ios::fixed);
                std::cout << std::setprecision(6);
            }
        }
    } catch (const std::exception& error) {
        if (rank == 0) {
            std::cerr << "Error: " << error.what() << "\n";
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    MPI_Finalize();
    return 0;
}
