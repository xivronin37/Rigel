cmake_minimum_required(VERSION 3.15)
project(Rigel)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1. Force pybind11 to use CMake's FindPython3 locked to your Windows Python 3.14
set(PYBIND11_FINDPYTHON ON)
set(Python3_ROOT_DIR "C:/Users/swint/AppData/Local/Python/pythoncore-3.14-64")
set(Python3_EXECUTABLE "${Python3_ROOT_DIR}/python.exe")
set(Python3_FIND_REGISTRY NEVER)
set(Python3_FIND_STRATEGY LOCATION)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 REQUIRED)

file(GLOB_RECURSE ALL_SOURCES "src/*.cpp")
list(REMOVE_ITEM ALL_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/bindings.cpp")

add_executable(Rigel ${ALL_SOURCES})
target_include_directories(Rigel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(Rigel PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

pybind11_add_module(rigel_cpp src/bindings.cpp src/tokenizer.cpp)
target_include_directories(rigel_cpp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Always optimize the tokenizer extension even if building Debug
target_compile_options(rigel_cpp PRIVATE -O3 -DNDEBUG)
target_link_options(rigel_cpp PRIVATE -static)

set_target_properties(rigel_cpp PROPERTIES
    SUFFIX ".pyd"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/model"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/model"
)