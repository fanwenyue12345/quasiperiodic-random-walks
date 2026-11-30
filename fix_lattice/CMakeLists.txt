cmake_minimum_required(VERSION 3.17)
project(lattice_increment)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(lattice_increment main_increment.cpp
        lattice.h
        lattice.cpp
        gs_online.h
        gs_online.cpp
)
