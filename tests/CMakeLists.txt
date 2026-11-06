function(maizvision_add_test target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE maizvision_core)
    add_test(NAME ${target} COMMAND ${target})
endfunction()

maizvision_add_test(test_dataset unit/test_dataset.cpp)
maizvision_add_test(test_centroid_classifier unit/test_centroid_classifier.cpp)
maizvision_add_test(test_metrics unit/test_metrics.cpp)
maizvision_add_test(test_sequential_pipeline integration/test_sequential_pipeline.cpp)

add_executable(test_openmp_classifier unit/test_openmp_classifier.cpp)
target_link_libraries(test_openmp_classifier PRIVATE maizvision_openmp_core)
add_test(NAME test_openmp_classifier COMMAND test_openmp_classifier)

add_executable(test_mpi_distribution unit/test_mpi_distribution.cpp)
target_link_libraries(test_mpi_distribution PRIVATE maizvision_mpi_core)
add_test(NAME test_mpi_distribution COMMAND test_mpi_distribution)

add_executable(test_hybrid_distribution unit/test_hybrid_distribution.cpp)
target_link_libraries(test_hybrid_distribution PRIVATE maizvision_hybrid_core maizvision_mpi_core)
add_test(NAME test_hybrid_distribution COMMAND test_hybrid_distribution)

add_test(NAME openmp_binary
    COMMAND $<TARGET_FILE:maizvision_openmp>
    --train 20000
    --test 4000
    --seed 42
    --features 32
    --threads 2)

add_test(NAME sequential_binary
    COMMAND $<TARGET_FILE:maizvision_sequential>
    --train 1000
    --test 200
    --seed 7
    --features 32)
