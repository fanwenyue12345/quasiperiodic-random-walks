cmake_minimum_required(VERSION 3.17)
project(localmc_pbc CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(localmc_pbc main_localmc_pbc.cpp)

# Per-platform linker flags (pthread needed on Linux)
if(UNIX)
    target_link_libraries(localmc_pbc PRIVATE pthread)
endif()
