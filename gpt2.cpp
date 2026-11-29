// gpt2.cpp: Exercises 4, 6 and 9.
#include "gpt2.hpp"

#include <cstdio>
#include <cstdlib>

#include "ops.hpp"

using namespace std;

void GPT2::load(const string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s (run make_refs.py first)\n", path.c_str());
        exit(1);
    }

    int header[8];
    if (fread(header, sizeof(int), 8, f) != 8 || header[0] != 20261126) {
        fprintf(stderr, "%s: bad header\n", path.c_str());
        exit(1);
    }
    cfg = {header[1], header[2], header[3], header[4], header[5]};

    fseek(f, 0, SEEK_END);
    size_t n_floats = (ftell(f) - sizeof(header)) / sizeof(float);
    fseek(f, sizeof(header), SEEK_SET);
    params.resize(n_floats);
    if (fread(params.data(), sizeof(float), n_floats, f) != n_floats) {
        fprintf(stderr, "%s: truncated\n", path.c_str());
        exit(1);
    }
    fclose(f);

    // take(n) returns a pointer to the next n floats of params and moves past them.
    const float* p = params.data();
    auto take = [&p](size_t n) {
        const float* start = p;
        p += n;
        return start;
    };
    const size_t C = cfg.C, V = cfg.V, maxT = cfg.max_T;
    layers.resize(cfg.L);

    // TODO (Exercise 4): point wte, wpe, every field of layers[i], lnf_w and lnf_b into params,
    // in the order make_refs.py wrote them.  For example:  wte = take(V * C);

    wte = take(V * C);
    wpe = take(maxT * C);

    for (int i = 0; i < cfg.L; i++) {
        LayerWeights& l = layers[i];
        l.ln1_w = take(C);
        l.ln1_b = take(C);
        l.qkv_w = take(C * 3 * C);
        l.qkv_b = take(3 * C);
        l.proj_w = take(C * C);
        l.proj_b = take(C);
        l.ln2_w = take(C);
        l.ln2_b = take(C);
        l.fc_w = take(C * 4 * C);
        l.fc_b = take(4 * C);
        l.fcproj_w = take(4 * C * C);
        l.fcproj_b = take(C);
    }

    lnf_w = take(C);
    lnf_b = take(C);

    if (p != params.data() + params.size()) {
        fprintf(stderr, "load: used %td of %zu floats, so the order or a size is wrong\n",
        p - params.data(), params.size());
        exit(1);
    }
    printf("loaded %zu parameters: L=%d NH=%d C=%d V=%d\n", params.size(), cfg.L, cfg.NH, cfg.C, cfg.V);
}

void GPT2::forward(const int* tokens, int T, float* logits, float* trace) {
    // TODO (Exercise 6)
}

void GPT2::forward_step(int token, int pos, float* logits) {
    // TODO (Exercise 9)
}
