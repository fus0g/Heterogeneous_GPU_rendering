cmake_minimum_required(VERSION 3.20)
project(hybrid_upscale CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Vulkan REQUIRED COMPONENTS glslc)
find_package(Threads REQUIRED)
find_package(glfw3 3.3 QUIET)

set(FSR_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/fsr1)
set(SPV_DIR ${CMAKE_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SPV_DIR})

set(SPV)
function(shader src out)
  add_custom_command(
    OUTPUT ${SPV_DIR}/${out}.spv
    COMMAND Vulkan::glslc --target-env=vulkan1.2 -O -I ${FSR_DIR} ${ARGN}
            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${src} -o ${SPV_DIR}/${out}.spv
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${src} ${FSR_DIR}/ffx_a.h ${FSR_DIR}/ffx_fsr1.h
    VERBATIM)
  set(SPV ${SPV} ${SPV_DIR}/${out}.spv PARENT_SCOPE)
endfunction()

shader(scene.comp scene)
shader(scene_demo.comp scene_demo)
shader(bilinear.comp bilinear)
shader(easu.comp easu_fp32)
shader(easu.comp easu_fp16 -DUSE_FP16=1)
shader(rcas.comp rcas_fp32)
shader(rcas.comp rcas_fp16 -DUSE_FP16=1)
add_custom_target(shaders DEPENDS ${SPV})

add_executable(hybrid_upscale src/main.cpp src/vk.cpp src/pipeline.cpp src/probe.cpp src/window.cpp src/suite.cpp src/demo.cpp src/hud.cpp)
add_dependencies(hybrid_upscale shaders)
target_include_directories(hybrid_upscale SYSTEM PRIVATE ${FSR_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/stb)
target_link_libraries(hybrid_upscale PRIVATE Vulkan::Vulkan Threads::Threads)
target_compile_definitions(hybrid_upscale PRIVATE SHADER_DIR="${SPV_DIR}")
target_compile_options(hybrid_upscale PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
if(glfw3_FOUND)
  target_link_libraries(hybrid_upscale PRIVATE glfw)
  target_compile_definitions(hybrid_upscale PRIVATE HAVE_GLFW=1)
endif()
