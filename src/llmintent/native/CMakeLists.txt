cmake_minimum_required(VERSION 3.20)
project(llmintent LANGUAGES CXX)
find_program(CARGO cargo REQUIRED)
include(CTest)

set(crate "${CMAKE_CURRENT_SOURCE_DIR}")
set(target_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo" CACHE PATH "Cargo build directory")
set(lib_name "${CMAKE_SHARED_LIBRARY_PREFIX}llmintent_native${CMAKE_SHARED_LIBRARY_SUFFIX}")
set(library "${target_dir}/release/${lib_name}")
set(engine "${target_dir}/release/llmintent-engine${CMAKE_EXECUTABLE_SUFFIX}")
set(products "${library}" "${engine}")
if(WIN32)
    if(MSVC)
        set(implib "llmintent_native.dll.lib")
    else()
        set(implib "libllmintent_native.dll.a")
    endif()
    list(APPEND products "${target_dir}/release/${implib}")
endif()

add_custom_command(OUTPUT ${products}
    COMMAND "${CARGO}" build --release --locked --target-dir "${target_dir}"
    WORKING_DIRECTORY "${crate}"
    DEPENDS Cargo.lock Cargo.toml build.rs src/lib.rs src/ffi.rs src/tools.rs
            src/mcp.rs src/research.rs src/measure.rs src/language.rs src/registry.json
            src/fixture.rs src/gpu.rs src/decoder.cl src/analysis.rs src/compute.rs src/main.rs src/weights.rs src/model.rs src/inference.rs src/catalog.json
    VERBATIM)
add_custom_target(llmintent_build ALL DEPENDS ${products})
add_library(llmintent::native SHARED IMPORTED GLOBAL)
set_target_properties(llmintent::native PROPERTIES
    IMPORTED_LOCATION "${library}"
    INTERFACE_INCLUDE_DIRECTORIES "${crate}/include"
    INTERFACE_COMPILE_FEATURES cxx_std_17)
if(APPLE)
    # Cargo creates the dylib after configuration, too late for CMake to
    # inspect its install name and infer a runtime search path on its own.
    set_property(TARGET llmintent::native PROPERTY IMPORTED_SONAME "@rpath/${lib_name}")
    target_link_options(llmintent::native INTERFACE "LINKER:-rpath,${target_dir}/release")
endif()
if(WIN32)
    set_property(TARGET llmintent::native PROPERTY IMPORTED_IMPLIB "${target_dir}/release/${implib}")
    install(FILES "${target_dir}/release/${implib}" DESTINATION lib)
    set(runtime_dir bin)
else()
    set(runtime_dir lib)
endif()
add_dependencies(llmintent::native llmintent_build)
install(FILES "${library}" DESTINATION "${runtime_dir}")
install(PROGRAMS "${engine}" DESTINATION bin)
install(FILES include/llmintent.h include/llmintent.hpp DESTINATION include)
configure_file(llmintentConfig.cmake.in llmintentConfig.cmake @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/llmintentConfig.cmake" DESTINATION lib/cmake/llmintent)

if(BUILD_TESTING)
    add_executable(llmintent_smoke tests/smoke.cpp)
    target_link_libraries(llmintent_smoke PRIVATE llmintent::native)
    if(WIN32)
        add_custom_command(TARGET llmintent_smoke POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${library}" "$<TARGET_FILE_DIR:llmintent_smoke>")
    endif()
    add_test(NAME cpu_interventions COMMAND llmintent_smoke)
endif()
