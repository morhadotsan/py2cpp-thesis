#!/bin/sh
# Builds the fast program; needs a C++17 compiler and OpenBLAS (libopenblas-dev), which is
# linked statically, so the program itself still needs no library at run time.
g++ -std=c++17 -O3 -march=native -I. -I/usr/include/x86_64-linux-gnu/openblas-pthread prog.cpp -o prog /usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.a -lpthread
