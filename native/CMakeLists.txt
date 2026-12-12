# Native (C++) core of qis, the QuantInvestStrats package by Artur Sepp. MIT License.
#
# The core library and its C++ tests, independent of Python. The Python extension is built by
# setup.py (pybind11) from the same sources.
#
#   cmake -S native -B <build-dir> && cmake --build <build-dir> --config Release
#   ctest --test-dir <build-dir> -C Release
cmake_minimum_required(VERSION 3.16)
project(qis_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

file(GLOB QIS_NATIVE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
add_library(qis_native STATIC ${QIS_NATIVE_SOURCES})
target_include_directories(qis_native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(MSVC)
    target_compile_options(qis_native PRIVATE /W4)
else()
    target_compile_options(qis_native PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()
file(GLOB QIS_NATIVE_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp)
foreach(test_source ${QIS_NATIVE_TESTS})
    get_filename_component(test_name ${test_source} NAME_WE)
    add_executable(${test_name} ${test_source})
    target_link_libraries(${test_name} PRIVATE qis_native)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
