cmake_minimum_required(VERSION 3.16)
project(handumi_survive C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(LIBSURVIVE_SOURCE_DIR "" CACHE PATH "libsurvive 源码目录路径")
set(LIBSURVIVE_BUILD_DIR "" CACHE PATH "libsurvive 编译输出目录路径")

if(NOT LIBSURVIVE_SOURCE_DIR OR NOT EXISTS "${LIBSURVIVE_SOURCE_DIR}/include/libsurvive/survive.h")
    message(FATAL_ERROR "请通过 -DLIBSURVIVE_SOURCE_DIR 指定有效的 libsurvive 源码目录")
endif()

if(NOT LIBSURVIVE_BUILD_DIR)
    set(LIBSURVIVE_BUILD_DIR "${LIBSURVIVE_SOURCE_DIR}/build")
endif()

find_library(
    SURVIVE_LIBRARY
    NAMES survive
    PATHS "${LIBSURVIVE_BUILD_DIR}"
    NO_DEFAULT_PATH
    REQUIRED
)

add_library(handumi_survive SHARED handumi_survive.c)

target_include_directories(
    handumi_survive
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LIBSURVIVE_SOURCE_DIR}/include/libsurvive"
        "${LIBSURVIVE_SOURCE_DIR}/include"
        "${LIBSURVIVE_SOURCE_DIR}/redist"
        "${LIBSURVIVE_SOURCE_DIR}/libs/cnmatrix/include"
        "${LIBSURVIVE_SOURCE_DIR}/libs/cnkalman/include"
)

target_link_libraries(handumi_survive PRIVATE "${SURVIVE_LIBRARY}" m)

# 将 RPATH 指向 libsurvive.so 所在目录，使运行时无需手工设置 LD_LIBRARY_PATH。
set_target_properties(
    handumi_survive
    PROPERTIES
        BUILD_RPATH "${LIBSURVIVE_BUILD_DIR}"
        INSTALL_RPATH "${LIBSURVIVE_BUILD_DIR}"
        C_VISIBILITY_PRESET default
)
