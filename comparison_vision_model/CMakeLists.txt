cmake_minimum_required(VERSION 3.16)
project(nanotrack_v2_cpp_repro LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Protobuf QUIET CONFIG)
if(NOT TARGET protobuf::libprotobuf)
    find_package(Protobuf QUIET)
endif()
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui dnn video tracking)

add_executable(nanotrack_v2_tracker
    src/main.cpp
)

target_include_directories(nanotrack_v2_tracker PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(nanotrack_v2_tracker PRIVATE
    ${OpenCV_LIBS}
)

if(WIN32)
    target_link_libraries(nanotrack_v2_tracker PRIVATE ws2_32)
    if(MINGW)
        target_compile_options(nanotrack_v2_tracker PRIVATE -O3 -Wall -Wextra)
        target_link_options(nanotrack_v2_tracker PRIVATE -static-libgcc -static-libstdc++)
    endif()
endif()
