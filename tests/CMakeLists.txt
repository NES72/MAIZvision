function(maizvision_add_test target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE maizvision_core)
    add_test(NAME ${target} COMMAND ${target})
endfunction()

maizvision_add_test(test_dataset unit/test_dataset.cpp)
maizvision_add_test(test_centroid_classifier unit/test_centroid_classifier.cpp)
maizvision_add_test(test_metrics unit/test_metrics.cpp)
maizvision_add_test(test_sequential_pipeline integration/test_sequential_pipeline.cpp)

if(TARGET maizvision_openmp_core)
    add_executable(test_openmp_classifier unit/test_openmp_classifier.cpp)
    target_link_libraries(test_openmp_classifier PRIVATE maizvision_openmp_core)
    add_test(NAME test_openmp_classifier COMMAND test_openmp_classifier)

    add_test(NAME openmp_binary
        COMMAND $<TARGET_FILE:maizvision_openmp>
        --train 20000
        --test 4000
        --seed 42
        --features 32
        --threads 2)
endif()

if(TARGET maizvision_mpi_core)
    add_executable(test_mpi_distribution unit/test_mpi_distribution.cpp)
    target_link_libraries(test_mpi_distribution PRIVATE maizvision_mpi_core)
    add_test(NAME test_mpi_distribution COMMAND test_mpi_distribution)
endif()

if(TARGET maizvision_hybrid_core AND TARGET maizvision_mpi_core)
    add_executable(test_hybrid_distribution unit/test_hybrid_distribution.cpp)
    target_link_libraries(test_hybrid_distribution PRIVATE
        maizvision_hybrid_core
        maizvision_mpi_core
    )
    add_test(NAME test_hybrid_distribution COMMAND test_hybrid_distribution)
endif()

add_test(NAME sequential_binary
    COMMAND $<TARGET_FILE:maizvision_sequential>
    --train 1000
    --test 200
    --seed 7
    --features 32)

if(TARGET maizvision_vision)
    add_executable(test_image_preprocessor unit/test_image_preprocessor.cpp)
    target_link_libraries(test_image_preprocessor PRIVATE maizvision_vision)
    add_test(NAME test_image_preprocessor COMMAND test_image_preprocessor)
endif()

if(TARGET maizvision_pipeline)
    add_executable(test_quality_gate unit/test_quality_gate.cpp)
    target_link_libraries(test_quality_gate PRIVATE maizvision_pipeline)
    add_test(NAME test_quality_gate COMMAND test_quality_gate)
endif()

if(TARGET maizvision_inference)
    add_executable(test_onnx_softmax unit/test_onnx_softmax.cpp)
    target_link_libraries(test_onnx_softmax PRIVATE maizvision_inference)
    add_test(NAME test_onnx_softmax COMMAND test_onnx_softmax)

    set(MAIZVISION_FASE14_ONNX_MODEL
        "${CMAKE_SOURCE_DIR}/results/inference/fase14_onnx_20261110_103324/model.onnx")
    set(MAIZVISION_FASE15_SMOKE_IMAGE
        "${CMAKE_SOURCE_DIR}/dataset/processed/test/images/Corn_Common_Rust-1026-_JPG_jpg.rf.27364fe8d25fc7d2a8cb520a631b79e9.jpg")
    if(EXISTS "${MAIZVISION_FASE14_ONNX_MODEL}" AND EXISTS "${MAIZVISION_FASE15_SMOKE_IMAGE}")
        add_test(NAME inference_sequential_smoke
            COMMAND $<TARGET_FILE:maizvision_inference_sequential>
            --model "${MAIZVISION_FASE14_ONNX_MODEL}"
            --image "${MAIZVISION_FASE15_SMOKE_IMAGE}"
            --threads 2)

        if(TARGET maizvision_inference_openmp)
            add_test(NAME inference_openmp_smoke
                COMMAND $<TARGET_FILE:maizvision_inference_openmp>
                --model "${MAIZVISION_FASE14_ONNX_MODEL}"
                --image "${MAIZVISION_FASE15_SMOKE_IMAGE}"
                --threads 2)
        endif()

        if(TARGET maizvision_inference_mpi)
            add_test(NAME inference_mpi_smoke
                COMMAND ${MPIEXEC_EXECUTABLE} --allow-run-as-root -np 1
                $<TARGET_FILE:maizvision_inference_mpi>
                --model "${MAIZVISION_FASE14_ONNX_MODEL}"
                --manifest "${CMAKE_SOURCE_DIR}/results/inference/fase14_onnx_20261110_103324/comparison.csv"
                --image-root "${CMAKE_SOURCE_DIR}"
                --limit 1
                --output /tmp/maizvision_inference_mpi_smoke.csv)
            set_tests_properties(inference_mpi_smoke PROPERTIES
                ENVIRONMENT "OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1")
        endif()

        if(TARGET maizvision_inference_hybrid)
            add_test(NAME inference_hybrid_smoke
                COMMAND ${MPIEXEC_EXECUTABLE} --allow-run-as-root -np 1
                $<TARGET_FILE:maizvision_inference_hybrid>
                --model "${MAIZVISION_FASE14_ONNX_MODEL}"
                --manifest "${CMAKE_SOURCE_DIR}/results/inference/fase14_onnx_20261110_103324/comparison.csv"
                --image-root "${CMAKE_SOURCE_DIR}"
                --limit 1
                --threads 2
                --output /tmp/maizvision_inference_hybrid_smoke.csv)
            set_tests_properties(inference_hybrid_smoke PROPERTIES
                ENVIRONMENT "OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1")
        endif()
    endif()
endif()
