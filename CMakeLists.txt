cmake_minimum_required(VERSION 3.20)
project(Basylisk VERSION 1.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
option(BASYLISK_NATIVE "Optimize for the CPU used to build the engine" OFF)
option(BASYLISK_DOWNLOAD_NNUE "Download the pinned Stockfish 2026 NNUE network" ON)

set(BASYLISK_NNUE_SOURCE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/data/eval.nnue")
set(BASYLISK_NNUE_FILE "${CMAKE_CURRENT_BINARY_DIR}/data/eval.nnue")
set(BASYLISK_NNUE_URL "https://data.stockfishchess.org/nn/nn-bddd9d57eb87.nnue")
set(BASYLISK_NNUE_SHA256 "bddd9d57eb87bf09a6c4e1a3b3f1cc18855c83ee45fdbe18018ac3763b56b38e")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/data")
if(BASYLISK_DOWNLOAD_NNUE)
    if(NOT EXISTS "${BASYLISK_NNUE_FILE}" AND EXISTS "${BASYLISK_NNUE_SOURCE_FILE}")
        file(SHA256 "${BASYLISK_NNUE_SOURCE_FILE}" BASYLISK_NNUE_SOURCE_SHA256)
        if(BASYLISK_NNUE_SOURCE_SHA256 STREQUAL BASYLISK_NNUE_SHA256)
            configure_file("${BASYLISK_NNUE_SOURCE_FILE}" "${BASYLISK_NNUE_FILE}" COPYONLY)
        endif()
    endif()

    if(EXISTS "${BASYLISK_NNUE_FILE}")
        file(SHA256 "${BASYLISK_NNUE_FILE}" BASYLISK_NNUE_ACTUAL_SHA256)
        if(NOT BASYLISK_NNUE_ACTUAL_SHA256 STREQUAL BASYLISK_NNUE_SHA256)
            message(FATAL_ERROR "The cached Stockfish NNUE does not match the pinned network")
        endif()
    else()
        message(STATUS "Downloading pinned Stockfish NNUE network (about 132 MB)")
        file(DOWNLOAD "${BASYLISK_NNUE_URL}" "${BASYLISK_NNUE_FILE}"
            EXPECTED_HASH "SHA256=${BASYLISK_NNUE_SHA256}"
            STATUS BASYLISK_NNUE_DOWNLOAD_STATUS
            TIMEOUT 600
            TLS_VERIFY ON
            SHOW_PROGRESS)
        list(GET BASYLISK_NNUE_DOWNLOAD_STATUS 0 BASYLISK_NNUE_DOWNLOAD_RESULT)
        if(NOT BASYLISK_NNUE_DOWNLOAD_RESULT EQUAL 0)
            list(GET BASYLISK_NNUE_DOWNLOAD_STATUS 1 BASYLISK_NNUE_DOWNLOAD_MESSAGE)
            file(REMOVE "${BASYLISK_NNUE_FILE}")
            message(FATAL_ERROR "Stockfish NNUE download failed: ${BASYLISK_NNUE_DOWNLOAD_MESSAGE}")
        endif()
    endif()
endif()

add_executable(Basylisk
    src/main.cpp
    src/bitboard.cpp
    src/movegen.cpp
    src/position.cpp
    src/tt.cpp
    src/eval.cpp
    src/strategy.cpp
    src/search.cpp
    src/uci.cpp
    src/nnue.cpp
    src/nnue_stockfish.cpp
    src/tbprobe.cpp
    src/book.cpp
    src/params.cpp
    src/perft.cpp
)

# Fathom (Syzygy probing) is plain C; compile it into the engine target.
set_source_files_properties(external/Fathom-master/src/tbprobe.c PROPERTIES LANGUAGE CXX)
target_sources(Basylisk PRIVATE external/Fathom-master/src/tbprobe.c)
target_include_directories(Basylisk PRIVATE external/Fathom-master/src)
target_link_libraries(Basylisk PRIVATE Threads::Threads)

set(BASYLISK_BOOK_FILE "${CMAKE_CURRENT_SOURCE_DIR}/data/book.bin")
if(EXISTS "${BASYLISK_BOOK_FILE}")
    file(READ "${BASYLISK_BOOK_FILE}" BASYLISK_BOOK_HEADER LIMIT 64)
    if(BASYLISK_BOOK_HEADER MATCHES "^version https://git-lfs.github.com/spec/v1")
        message(WARNING "data/book.bin is an unresolved Git LFS pointer; the opening book will be disabled")
    else()
        add_custom_command(TARGET Basylisk POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${BASYLISK_BOOK_FILE}"
                "$<TARGET_FILE_DIR:Basylisk>/book.bin"
        )
    endif()
endif()
if(EXISTS "${BASYLISK_NNUE_FILE}")
    add_custom_command(TARGET Basylisk POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${BASYLISK_NNUE_FILE}"
            "$<TARGET_FILE_DIR:Basylisk>/eval.nnue"
    )
endif()

if(MSVC)
    target_compile_options(Basylisk PRIVATE /O2 /W4 /GL)
    target_link_options(Basylisk PRIVATE /LTCG /STACK:8388608)
else()
    target_compile_options(Basylisk PRIVATE -O3 -Wall -Wextra -Wpedantic)
    if(BASYLISK_NATIVE)
        target_compile_options(Basylisk PRIVATE -march=native)
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_test(NAME perft COMMAND Basylisk --perft)
endif()
