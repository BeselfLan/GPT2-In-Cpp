// ops.cpp: Exercises 3 and 5. Implement each operation, then run ./test_ops.
#include "ops.hpp"

#include <cmath>

#include "testlib.hpp"

void matmul(float* out, const float* x, const float* W, const float* b, int T, int C, int OC) {
    PROFILE("matmul");
    // TODO (Exercise 3): out[t][o] = b[o] + sum over c of x[t][c] * W[c][o]
}

void layernorm(float* out, const float* x, const float* gamma, const float* beta, int T, int C) {
    PROFILE("layernorm");
    // TODO (Exercise 3)
}

void gelu(float* out, const float* x, int N) {
    PROFILE("gelu");
    // TODO (Exercise 3)
}

void softmax(float* out, const float* x, int N) {
    // TODO (Exercise 3). No PROFILE here: attention calls this thousands of times.
}

void attention(float* out, const float* qkv, int T, int C, int NH) {
    PROFILE("attention");
    // TODO (Exercise 5)
}

void lm_head(float* logits, const float* x, const float* wte, int T, int C, int V) {
    PROFILE("lm_head");
    // TODO (Exercise 3)
}

void add(float* out, const float* a, const float* b, int N) {
    for (int i = 0; i < N; i++) out[i] = a[i] + b[i];
}
