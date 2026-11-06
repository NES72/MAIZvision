function(maizvision_add_test target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE maizvision_core)
    add_test(NAME ${target} COMMAND ${target})
endfunction()

maizvision_add_test(test_dataset unit/test_dataset.cpp)
maizvision_add_test(test_centroid_classifier unit/test_centroid_classifier.cpp)
maizvision_add_test(test_metrics unit/test_metrics.cpp)
maizvision_add_test(test_sequential_pipeline integration/test_sequential_pipeline.cpp)

add_test(NAME sequential_binary
    COMMAND $<TARGET_FILE:maizvision_sequential>
    --train 1000
    --test 200
    --seed 7
    --features 32)
