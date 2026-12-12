find_package(Catch2 3 REQUIRED)

add_executable(CellClusteringBenchmarks
    bench_graph.cpp
)

target_include_directories(CellClusteringBenchmarks
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../src/"
)

target_link_libraries(CellClusteringBenchmarks
    PRIVATE
        CellClustering::CellClustering
        Catch2::Catch2WithMain
        Boost::graph
)

target_compile_features(CellClusteringBenchmarks
    PRIVATE
        cxx_std_20
)

if(MSVC)
    target_compile_options(CellClusteringBenchmarks PRIVATE /MP /W4 /Zc:__cplusplus /Zc:preprocessor)
else()
    target_compile_options(CellClusteringBenchmarks PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(CELLCLUSTERING_BUILD_SHARED_LIBS AND WIN32)
    add_custom_command(TARGET CellClusteringBenchmarks POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              $<TARGET_RUNTIME_DLLS:CellClusteringBenchmarks>
              $<TARGET_FILE_DIR:CellClusteringBenchmarks>
      COMMAND_EXPAND_LISTS
    )
endif()

# Benchmarks are intentionally not registered with CTest.
