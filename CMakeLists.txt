cmake_minimum_required(VERSION 3.16)

project(MaizVision
    VERSION 0.1.0
    DESCRIPTION "Deteccion de enfermedades en hojas de maiz con vision artificial paralela y distribuida"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Tipo de build" FORCE)
endif()

option(MAIZVISION_BUILD_TESTS "Compilar pruebas" ON)
option(MAIZVISION_USE_OPENCV "Habilitar OpenCV (camara y procesamiento)" ON)
option(MAIZVISION_USE_ONNXRUNTIME "Habilitar ONNX Runtime (inferencia)" ON)
option(MAIZVISION_USE_OPENMP "Habilitar OpenMP (paralelismo de hilos)" ON)
option(MAIZVISION_USE_MPI "Habilitar MPI (procesamiento distribuido)" ON)

if(MAIZVISION_USE_OPENCV)
    find_package(OpenCV QUIET)
    if(OpenCV_FOUND)
        message(STATUS "[MaizVision] OpenCV encontrado: ${OpenCV_VERSION}")
    else()
        message(STATUS "[MaizVision] OpenCV NO encontrado (se omite por ahora)")
    endif()
endif()

if(MAIZVISION_USE_ONNXRUNTIME)
    find_package(onnxruntime QUIET CONFIG)
    if(NOT onnxruntime_FOUND)
        find_package(OnnxRuntime QUIET CONFIG)
    endif()
    if(onnxruntime_FOUND OR OnnxRuntime_FOUND)
        message(STATUS "[MaizVision] ONNX Runtime encontrado")
    else()
        message(STATUS "[MaizVision] ONNX Runtime NO encontrado (se omite por ahora)")
    endif()
endif()

if(MAIZVISION_USE_OPENMP)
    find_package(OpenMP REQUIRED)
    message(STATUS "[MaizVision] OpenMP encontrado")
endif()

if(MAIZVISION_USE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    message(STATUS "[MaizVision] MPI encontrado")
endif()

add_library(maizvision_core
    src/core/dataset.cpp
    src/core/centroid_classifier.cpp
    src/core/metrics.cpp
)
target_include_directories(maizvision_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(maizvision_core PUBLIC cxx_std_17)

add_executable(maizvision_sequential src/sequential/main.cpp)
target_link_libraries(maizvision_sequential PRIVATE maizvision_core)

add_library(maizvision_openmp_core src/openmp/centroid_classifier_omp.cpp)
target_include_directories(maizvision_openmp_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(maizvision_openmp_core PUBLIC maizvision_core OpenMP::OpenMP_CXX)

add_executable(maizvision_openmp src/openmp/main.cpp)
target_link_libraries(maizvision_openmp PRIVATE maizvision_openmp_core)

add_executable(maizvision_benchmark src/benchmark/main.cpp)
target_link_libraries(maizvision_benchmark PRIVATE maizvision_openmp_core)

add_library(maizvision_mpi_core src/mpi/centroid_classifier_mpi.cpp)
target_include_directories(maizvision_mpi_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(maizvision_mpi_core PUBLIC maizvision_core MPI::MPI_CXX)

add_executable(maizvision_mpi src/mpi/main.cpp)
target_link_libraries(maizvision_mpi PRIVATE maizvision_mpi_core)

add_library(maizvision_hybrid_core src/hybrid/centroid_classifier_hybrid.cpp)
target_include_directories(maizvision_hybrid_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(maizvision_hybrid_core PUBLIC maizvision_core OpenMP::OpenMP_CXX MPI::MPI_CXX)

add_executable(maizvision_hybrid src/hybrid/main.cpp)
target_link_libraries(maizvision_hybrid PRIVATE maizvision_hybrid_core maizvision_mpi_core)

if(MAIZVISION_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
