# make                         build with -O2
# make OPT="-O0"               no optimization (slowest, easiest to debug)
# make OPT="-O3 -march=native" let the compiler use every instruction your CPU has
# make OPT="-O3 -march=native -fopenmp"            add OpenMP threads (Exercise 8)
# make OPT="-O1 -g -fsanitize=address,undefined"  catch out-of-bounds reads and writes
CXX ?= g++
OPT ?= -O2
CXXFLAGS = -std=c++17 -Wall -Wextra $(OPT)

all: test_ops gpt2

test_ops: test_ops.cpp ops.cpp ops.hpp testlib.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_ops.cpp ops.cpp

gpt2: main.cpp gpt2.cpp ops.cpp gpt2.hpp ops.hpp testlib.hpp
	$(CXX) $(CXXFLAGS) -o $@ main.cpp gpt2.cpp ops.cpp

clean:
	rm -f test_ops gpt2

.PHONY: all clean
