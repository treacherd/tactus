cmake_minimum_required(VERSION 3.20)
project(tactus LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

if(MSVC)
  set(TACTUS_WARNINGS /W4)
else()
  set(TACTUS_WARNINGS -Wall -Wextra -Wpedantic)
endif()

# ── the detector, as a library any program links: pure signal processing,
#    no audio device, no files, nothing that allocates in process() ──────────
add_library(tactus_core STATIC src/tactus.cpp src/frontend.cpp src/pll.cpp src/mel.cpp
            src/hitnet.cpp src/hitnet_weights.cpp)
target_include_directories(tactus_core PUBLIC src)
target_compile_options(tactus_core PRIVATE ${TACTUS_WARNINGS})
# the network runs every 5 ms: its loops get the compiler's full effort
# (vectorised, fused multiply-adds) whatever the build type
if(NOT MSVC)
  set_source_files_properties(src/hitnet.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=fast")
endif()

# ── audio in for the command: files, and a live input device. A program
#    that links tactus brings its own audio and needs none of this. Through
#    miniaudio when it is there -- precession's vendored copy, so nothing is
#    duplicated or installed; without it, WAV files only and no live input ───
set(TACTUS_MINIAUDIO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../precession/app/third_party/miniaudio-0.11.21"
    CACHE PATH "the folder holding miniaudio.h")
add_library(tactus_io STATIC src/wav.cpp src/io.cpp)
target_include_directories(tactus_io PUBLIC src)
target_compile_options(tactus_io PRIVATE ${TACTUS_WARNINGS})
if(EXISTS "${TACTUS_MINIAUDIO_DIR}/miniaudio.h")
  add_library(tactus_miniaudio STATIC src/miniaudio_impl.c)
  target_include_directories(tactus_miniaudio PUBLIC "${TACTUS_MINIAUDIO_DIR}")
  if(NOT MSVC)
    target_compile_options(tactus_miniaudio PRIVATE -w)  # its warnings are not ours
  endif()
  if(APPLE)
    target_link_libraries(tactus_miniaudio PUBLIC "-framework CoreFoundation" "-framework CoreAudio"
                          "-framework AudioToolbox")
  elseif(WIN32)
    target_link_libraries(tactus_miniaudio PUBLIC ole32)
  else()
    target_link_libraries(tactus_miniaudio PUBLIC dl m pthread)
  endif()
  target_link_libraries(tactus_io PUBLIC tactus_miniaudio)
  target_compile_definitions(tactus_io PRIVATE TACTUS_HAVE_MINIAUDIO)
  message(STATUS "tactus: live input and MP3/FLAC through miniaudio (${TACTUS_MINIAUDIO_DIR})")
else()
  message(STATUS "tactus: no miniaudio at ${TACTUS_MINIAUDIO_DIR}: WAV files only, no live input")
endif()

# ── the command ─────────────────────────────────────────────────────────────
find_package(Threads REQUIRED)
add_executable(tactus src/main.cpp)
target_link_libraries(tactus PRIVATE tactus_core tactus_io Threads::Threads)
target_compile_options(tactus PRIVATE ${TACTUS_WARNINGS})
if(WIN32)
  target_compile_definitions(tactus PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# ── tests: only when tactus is built on its own -- a program that takes it in
#    with add_subdirectory (scenelab) does not build them, so its ctest must
#    not list them ───────────────────────────────────────────────────────────
if(NOT PROJECT_IS_TOP_LEVEL)
  return()
endif()
enable_testing()
# the detector against a groove made in the test
add_executable(test_detector tests/test_detector.cpp)
target_link_libraries(test_detector PRIVATE tactus_core)
add_test(NAME detector COMMAND test_detector)
# process() never allocates; a small output buffer loses nothing; stereo is mid
add_executable(test_realtime tests/test_realtime.cpp)
target_link_libraries(test_realtime PRIVATE tactus_core)
add_test(NAME realtime COMMAND test_realtime)
# the trained network's input on its own: bands, rates, blocks, no allocation
add_executable(test_mel tests/test_mel.cpp)
target_link_libraries(test_mel PRIVATE tactus_core)
add_test(NAME mel COMMAND test_mel)
# the phase check: a loop half a beat out on a broken kick pattern moved back; a right one never
add_executable(test_phase tests/test_phase.cpp)
target_link_libraries(test_phase PRIVATE tactus_core)
add_test(NAME phase COMMAND test_phase)
# the trained network on its own: built-in weights, a kick heard, a bad file refused, no allocation
add_executable(test_hitnet tests/test_hitnet.cpp)
target_link_libraries(test_hitnet PRIVATE tactus_core)
add_test(NAME hitnet COMMAND test_hitnet)
