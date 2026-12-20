cmake_minimum_required(VERSION 3.20)
project(llmintent_consumer LANGUAGES CXX)
find_package(llmintent CONFIG REQUIRED)
add_executable(consumer "${LLMINTENT_EXAMPLE}")
target_link_libraries(consumer PRIVATE llmintent::native)
if(WIN32)
    add_custom_command(TARGET consumer POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:llmintent::native>" "$<TARGET_FILE_DIR:consumer>")
endif()
enable_testing()
add_test(NAME installed_sdk COMMAND consumer "${LLMINTENT_PYTHON}")
