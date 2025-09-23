cmake_minimum_required(VERSION 3.16)

# Enable CUDA language support and set architectures
enable_language(CUDA)
set(CMAKE_CUDA_ARCHITECTURES 86)

project(StableFluids3D LANGUAGES CXX CUDA)

# Set C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDA REQUIRED)

# Use the included Eigen library
set(EIGEN3_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Include directories
include_directories(include)
include_directories(visualize)
include_directories(${CUDA_INCLUDE_DIRS})

# Source files
set(SOURCES
    main.cpp
    src/fluid_simulator.cpp
    src/fluid_simulator_cuda.cu
    visualize/colorramp.cpp
)

# Add main executable
add_executable(main ${SOURCES})

# Set target properties for CUDA
set_target_properties(main PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}"
)

# Link CUDA libraries
target_link_libraries(main ${CUDA_LIBRARIES})

# Set compiler flags for optimization
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    if(MSVC)
        target_compile_options(main PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2>)
        target_compile_options(main PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
    else()
        target_compile_options(main PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native>)
        target_compile_options(main PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
    endif()
endif()

# Set CUDA compilation flags
set_property(TARGET main PROPERTY CUDA_SEPARABLE_COMPILATION ON)

# Print build information
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CXX Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "CUDA Compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "CUDA Version: ${CUDA_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Using included Eigen library")
message(STATUS "Target: main")
