// ops.cpp: Exercises 3 and 5. Implement each operation, then run ./test_ops.
#include "ops.hpp"

#include <cmath>
#include <cstring>
#include <vector>

#include "testlib.hpp"

using namespace std;

// x: [T, C] W: [C, OC] b[OC,]
void matmul(float* out, const float* x, const float* W, const float* b, int T, int C, int OC) {
    PROFILE("matmul");
    // TODO (Exercise 3): out[t][o] = b[o] + sum over c of x[t][c] * W[c][o]
    float sum;
    for (int t = 0; t < T; t++) {
        for (int o = 0; o < OC; o++) {
            sum = 0.0f;
            for (int c = 0; c < C; c++) {
                sum += x[t * C + c] * W[c * OC + o];
            }
            out[t * OC + o] += sum + b[o];
        }
    }
}

// out [T, C], g [C,], b [C,]
void layernorm(float* out, const float* x, const float* gamma, const float* beta, int T, int C) {
    PROFILE("layernorm");
    // TODO (Exercise 3)

    vector<float> mean(T, 0.0f);

    for (int t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) {
            mean[t] += x[t * C + c];
        }
        mean[t] /= C;
    }

    vector<float> var(T, 0.0f);
    float diff;

    for (int t = 0; t < T; t++)
    {
        for (int c = 0; c < C; c++) {
            diff = x[t * C + c] - mean[t];
            var[t] += diff * diff;
        }
        var[t] /= C;
    }

    for (int t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) {
            out[t * C + c] = ((x[t * C + c] - mean[t]) / sqrt(var[t] + 1e-5)) * gamma[c] + beta[c];
        }
    }
    
}

// X [T, C]
void gelu(float* out, const float* x, int N) {
    PROFILE("gelu");
    // TODO (Exercise 3)

    for (int n = 0; n < N; n++) {
        out[n] = 0.5 * x[n] * (1 + tanh(sqrt(2 / M_PI) * (x[n] + 0.044715f * x[n] * x[n] * x[n])));
    }
}

// call on each row length N
void softmax(float* out, const float* x, int N) {
    // TODO (Exercise 3). No PROFILE here: attention calls this thousands of times.

    float e_max = x[0];
    float e_sum = 0;

    for (int n = 1; n < N; n++) {
        if (x[n] > e_max) {
            e_max = x[n];
        }
    }

    for (int n = 0; n < N; n++) {
        out[n] = exp(x[n] - e_max);
        e_sum += out[n];
    }

    for (int n = 0; n < N; n++) {
        out[n] /= e_sum;
    }
}

void attention(float* out, const float* qkv, int T, int C, int NH) {
    PROFILE("attention");
    // TODO (Exercise 5)
}

// x: [T, C], wte: [V, C]
void lm_head(float* logits, const float* x, const float* wte, int T, int C, int V) {
    PROFILE("lm_head");
    // TODO (Exercise 3)

    float sum;

    for (int t = 0; t < T; t++) {
        for (int v = 0; v < V; v++) {
            sum = 0.0f;
            for (int c = 0; c < C; c++) {
                sum += x[t * C + c] * wte[v * C + c];
            }
            logits[t * V + v] += sum;
        }
    }    
}

void add(float* out, const float* a, const float* b, int N) {
    for (int i = 0; i < N; i++) out[i] = a[i] + b[i];
}
