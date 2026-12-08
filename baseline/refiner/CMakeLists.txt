project(refiner CXX)

set(CMAKE_CXX_STANDARD 20)

find_package (Threads REQUIRED)
find_package(gemmi CONFIG REQUIRED)
find_package(Eigen3 REQUIRED)
#include_directories(${CMAKE_SOURCE_DIR}/baseline/predictor)


# Refiner compiled once and linked, rather than source-included.
add_library(refiner STATIC
    ${CMAKE_SOURCE_DIR}/baseline/refiner/beam_parameterisation.cc 
    ${CMAKE_SOURCE_DIR}/baseline/refiner/cell_parameterisation.cc
    ${CMAKE_SOURCE_DIR}/baseline/refiner/detector_parameterisation.cc 
    ${CMAKE_SOURCE_DIR}/baseline/refiner/gradients_calculator.cc 
    ${CMAKE_SOURCE_DIR}/baseline/refiner/stills_gradients_calculator.cc
    ${CMAKE_SOURCE_DIR}/baseline/refiner/stills_target.cc
    ${CMAKE_SOURCE_DIR}/baseline/refiner/target.cc
    ${CMAKE_SOURCE_DIR}/baseline/refiner/refinement_utils.cc 
    ${CMAKE_SOURCE_DIR}/baseline/refiner/orientation_parameterisation.cc
)
target_include_directories(refiner PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/baseline/predictor)
target_link_libraries(refiner
    PUBLIC
    fmt::fmt
    dx2
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    ffs_common
    Eigen3::Eigen
    gemmi::gemmi_cpp
    predictor
)

add_subdirectory(tests)
