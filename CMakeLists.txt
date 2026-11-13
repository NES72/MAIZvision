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

if(MAIZVISION_USE_ONNXRUNTIME AND NOT MAIZVISION_USE_OPENCV)
    message(FATAL_ERROR
        "[MaizVision] MAIZVISION_USE_ONNXRUNTIME=ON requiere MAIZVISION_USE_OPENCV=ON: "
        "la inferencia usa el preprocesamiento de OpenCV. Desactive ONNX Runtime o active OpenCV.")
endif()

if(MAIZVISION_USE_OPENCV)
    find_package(OpenCV REQUIRED)
    message(STATUS "[MaizVision] OpenCV encontrado: ${OpenCV_VERSION}")

    foreach(_maizvision_opencv_target opencv_core opencv_imgproc opencv_imgcodecs)
        if(NOT TARGET ${_maizvision_opencv_target})
            message(FATAL_ERROR
                "[MaizVision] OpenCV se encontro, pero falta el target "
                "'${_maizvision_opencv_target}'. Verifique una instalacion de OpenCV 4.x "
                "con core, imgproc e imgcodecs.")
        endif()
    endforeach()
else()
    message(STATUS "[MaizVision] OpenCV deshabilitado")
endif()

set(MAIZVISION_ONNXRUNTIME_TARGET "")
if(MAIZVISION_USE_ONNXRUNTIME)
    find_package(onnxruntime QUIET CONFIG)
    find_package(OnnxRuntime QUIET CONFIG)

    if(TARGET onnxruntime::onnxruntime)
        set(MAIZVISION_ONNXRUNTIME_TARGET onnxruntime::onnxruntime)
    elseif(TARGET OnnxRuntime::onnxruntime)
        set(MAIZVISION_ONNXRUNTIME_TARGET OnnxRuntime::onnxruntime)
    endif()

    find_path(MAIZVISION_ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        HINTS ENV ONNXRUNTIME_ROOT
        PATH_SUFFIXES include)

    if(NOT MAIZVISION_ONNXRUNTIME_TARGET)
        find_library(MAIZVISION_ONNXRUNTIME_LIBRARY
            NAMES onnxruntime
            HINTS ENV ONNXRUNTIME_ROOT
            PATH_SUFFIXES lib lib64)

        if(MAIZVISION_ONNXRUNTIME_INCLUDE_DIR AND MAIZVISION_ONNXRUNTIME_LIBRARY)
            add_library(maizvision_onnxruntime UNKNOWN IMPORTED)
            set_target_properties(maizvision_onnxruntime PROPERTIES
                IMPORTED_LOCATION "${MAIZVISION_ONNXRUNTIME_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${MAIZVISION_ONNXRUNTIME_INCLUDE_DIR}")
            set(MAIZVISION_ONNXRUNTIME_TARGET maizvision_onnxruntime)
        endif()
    else()
        get_target_property(_maizvision_onnx_include_dirs
            "${MAIZVISION_ONNXRUNTIME_TARGET}" INTERFACE_INCLUDE_DIRECTORIES)
        if(NOT _maizvision_onnx_include_dirs)
            set(_maizvision_onnx_include_dirs "")
        endif()

        set(_maizvision_onnx_valid_include_dirs "")
        foreach(_maizvision_onnx_dir IN LISTS _maizvision_onnx_include_dirs)
            if(IS_DIRECTORY "${_maizvision_onnx_dir}")
                list(APPEND _maizvision_onnx_valid_include_dirs "${_maizvision_onnx_dir}")
            endif()
        endforeach()

        if(MAIZVISION_ONNXRUNTIME_INCLUDE_DIR)
            list(APPEND _maizvision_onnx_valid_include_dirs
                "${MAIZVISION_ONNXRUNTIME_INCLUDE_DIR}")
        endif()
        list(REMOVE_DUPLICATES _maizvision_onnx_valid_include_dirs)

        if(NOT _maizvision_onnx_valid_include_dirs)
            message(FATAL_ERROR
                "[MaizVision] ONNX Runtime se encontro, pero no se localizo el directorio "
                "que contiene onnxruntime_cxx_api.h.")
        endif()

        set_target_properties("${MAIZVISION_ONNXRUNTIME_TARGET}" PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${_maizvision_onnx_valid_include_dirs}")
    endif()

    if(NOT MAIZVISION_ONNXRUNTIME_TARGET)
        message(FATAL_ERROR
            "[MaizVision] ONNX Runtime 1.31.1 no encontrado. Se esperaba un paquete CMake "
            "onnxruntime/OnnxRuntime o los archivos onnxruntime_cxx_api.h y libonnxruntime "
            "en /usr/local (o en ONNXRUNTIME_ROOT). Desactive MAIZVISION_USE_ONNXRUNTIME "
            "para compilar sin inferencia.")
    endif()

    message(STATUS "[MaizVision] ONNX Runtime encontrado: ${MAIZVISION_ONNXRUNTIME_TARGET}")
else()
    message(STATUS "[MaizVision] ONNX Runtime deshabilitado")
endif()

if(MAIZVISION_USE_OPENMP)
    find_package(OpenMP REQUIRED)
    message(STATUS "[MaizVision] OpenMP encontrado")
else()
    message(STATUS "[MaizVision] OpenMP deshabilitado")
endif()

if(MAIZVISION_USE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    message(STATUS "[MaizVision] MPI encontrado")
else()
    message(STATUS "[MaizVision] MPI deshabilitado")
endif()

if(MAIZVISION_USE_MPI AND NOT MAIZVISION_USE_OPENMP)
    message(STATUS
        "[MaizVision] La inferencia MPI solo se compilara con OpenMP habilitado; "
        "el target MPI de Hito 2 (maizvision_mpi) si estara disponible.")
endif()

add_library(maizvision_core
    src/core/dataset.cpp
    src/core/centroid_classifier.cpp
    src/core/metrics.cpp
)
target_include_directories(maizvision_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(maizvision_core PUBLIC cxx_std_17)

if(MAIZVISION_USE_OPENCV)
    add_library(maizvision_vision
        src/vision/image_preprocessor.cpp
    )
    target_include_directories(maizvision_vision PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(maizvision_vision PUBLIC
        opencv_core
        opencv_imgproc
        opencv_imgcodecs
    )
    target_compile_features(maizvision_vision PUBLIC cxx_std_17)
endif()

if(TARGET maizvision_vision AND MAIZVISION_ONNXRUNTIME_TARGET)
    add_library(maizvision_inference
        src/inference/onnx_classifier.cpp
    )
    target_include_directories(maizvision_inference PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(maizvision_inference PUBLIC
        maizvision_vision
        ${MAIZVISION_ONNXRUNTIME_TARGET}
    )
    target_compile_features(maizvision_inference PUBLIC cxx_std_17)

    add_executable(maizvision_inference_sequential src/inference/main.cpp)
    target_link_libraries(maizvision_inference_sequential PRIVATE
        maizvision_inference
        maizvision_core
    )

    if(MAIZVISION_USE_OPENMP AND TARGET OpenMP::OpenMP_CXX)
        add_executable(maizvision_inference_openmp src/inference/openmp_main.cpp)
        target_link_libraries(maizvision_inference_openmp PRIVATE
            maizvision_inference
            maizvision_core
            OpenMP::OpenMP_CXX
        )
    endif()

    if(MAIZVISION_USE_MPI AND MAIZVISION_USE_OPENMP AND TARGET MPI::MPI_CXX AND TARGET OpenMP::OpenMP_CXX)
        add_library(maizvision_distributed_inference
            src/inference/distributed_common.cpp
            src/inference/distributed_runner.cpp
        )
        target_include_directories(maizvision_distributed_inference PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(maizvision_distributed_inference PUBLIC
            maizvision_inference
            maizvision_core
            MPI::MPI_CXX
            OpenMP::OpenMP_CXX
        )
        target_compile_features(maizvision_distributed_inference PUBLIC cxx_std_17)

        add_executable(maizvision_inference_mpi src/inference/mpi_main.cpp)
        target_link_libraries(maizvision_inference_mpi PRIVATE
            maizvision_distributed_inference
        )

        add_executable(maizvision_inference_hybrid src/inference/hybrid_main.cpp)
        target_link_libraries(maizvision_inference_hybrid PRIVATE
            maizvision_distributed_inference
        )
    endif()
endif()

add_executable(maizvision_sequential src/sequential/main.cpp)
target_link_libraries(maizvision_sequential PRIVATE maizvision_core)

if(MAIZVISION_USE_OPENMP)
    add_library(maizvision_openmp_core src/openmp/centroid_classifier_omp.cpp)
    target_include_directories(maizvision_openmp_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(maizvision_openmp_core PUBLIC maizvision_core OpenMP::OpenMP_CXX)

    add_executable(maizvision_openmp src/openmp/main.cpp)
    target_link_libraries(maizvision_openmp PRIVATE maizvision_openmp_core)

    add_executable(maizvision_benchmark src/benchmark/main.cpp)
    target_link_libraries(maizvision_benchmark PRIVATE maizvision_openmp_core)
endif()

if(MAIZVISION_USE_MPI)
    add_library(maizvision_mpi_core src/mpi/centroid_classifier_mpi.cpp)
    target_include_directories(maizvision_mpi_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(maizvision_mpi_core PUBLIC maizvision_core MPI::MPI_CXX)

    add_executable(maizvision_mpi src/mpi/main.cpp)
    target_link_libraries(maizvision_mpi PRIVATE maizvision_mpi_core)
endif()

if(MAIZVISION_USE_MPI AND MAIZVISION_USE_OPENMP)
    add_library(maizvision_hybrid_core src/hybrid/centroid_classifier_hybrid.cpp)
    target_include_directories(maizvision_hybrid_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(maizvision_hybrid_core PUBLIC
        maizvision_core
        OpenMP::OpenMP_CXX
        MPI::MPI_CXX
    )

    add_executable(maizvision_hybrid src/hybrid/main.cpp)
    target_link_libraries(maizvision_hybrid PRIVATE
        maizvision_hybrid_core
        maizvision_mpi_core
    )
endif()

# Biblioteca del pipeline: gate de calidad de Worker1 (OpenCV).
if(MAIZVISION_USE_OPENCV)
    add_library(maizvision_pipeline STATIC src/pipeline/quality_gate.cpp)
    target_include_directories(maizvision_pipeline PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(maizvision_pipeline PUBLIC maizvision_vision)
endif()

if(MAIZVISION_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Backend HTTP para la interfaz web.
add_executable(maizvision_backend
    src/backend/main.cpp
    src/backend/http_server.cpp
    src/backend/multipart.cpp
    src/backend/analyzer.cpp
)
target_include_directories(maizvision_backend PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(maizvision_backend PRIVATE cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(maizvision_backend PRIVATE Threads::Threads)
if(TARGET maizvision_vision)
    target_link_libraries(maizvision_backend PRIVATE maizvision_vision)
endif()
if(TARGET maizvision_inference)
    target_link_libraries(maizvision_backend PRIVATE maizvision_inference)
endif()
if(TARGET maizvision_pipeline)
    target_link_libraries(maizvision_backend PRIVATE maizvision_pipeline)
endif()

# Ejecutable del pipeline distribuido (MPI, 3 ranks).
if(MAIZVISION_USE_MPI AND MAIZVISION_USE_OPENMP AND TARGET maizvision_vision)
    add_executable(maizvision_pipeline_bin
        src/pipeline/pipeline_main.cpp
        src/pipeline/ring.cpp
        src/backend/http_server.cpp
        src/backend/multipart.cpp
    )
    target_include_directories(maizvision_pipeline_bin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(maizvision_pipeline_bin PRIVATE cxx_std_17)
    target_link_libraries(maizvision_pipeline_bin PRIVATE
        maizvision_vision maizvision_pipeline maizvision_inference
        MPI::MPI_CXX OpenMP::OpenMP_CXX Threads::Threads)
endif()
