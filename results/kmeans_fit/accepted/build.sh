#!/bin/sh
# Builds the standalone program; needs only a C++17 compiler.
g++ -std=c++17 -O2 -I. prog.cpp -o prog
