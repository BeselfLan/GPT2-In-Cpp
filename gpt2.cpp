// gpt2.cpp: Exercises 4, 6 and 9.
#include "gpt2.hpp"

#include <cstdio>
#include <cstdlib>

#include "ops.hpp"

void GPT2::load(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s (run make_refs.py first)\n", path.c_str()); std::exit(1); }
    int header[8];
    if (std::fread(header, sizeof(int), 8, f) != 8 || header[0] != 20261126) {
        std::fprintf(stderr, "%s: bad header\n", path.c_str());
        std::exit(1);
    }
    cfg = {header[1], header[2], header[3], header[4], header[5]};
    std::fseek(f, 0, SEEK_END);
    size_t n_floats = (std::ftell(f) - sizeof(header)) / sizeof(float);
    std::fseek(f, sizeof(header), SEEK_SET);
    params.resize(n_floats);
    if (std::fread(params.data(), sizeof(float), n_floats, f) != n_floats) {
        std::fprintf(stderr, "%s: truncated\n", path.c_str());
        std::exit(1);
    }
    std::fclose(f);

    const float* p = params.data();
    auto take = [&p](size_t n) { const float* start = p; p += n; return start; };
    const size_t C = cfg.C, V = cfg.V, maxT = cfg.max_T;
    layers.resize(cfg.L);

    // TODO (Exercise 4): point wte, wpe, every field of layers[i], lnf_w and lnf_b into params,
    // in the order make_refs.py wrote them.  For example:  wte = take(V * C);

    if (p != params.data() + params.size()) {
        std::fprintf(stderr, "load: used %td of %zu floats, so the order or a size is wrong\n",
                     p - params.data(), params.size());
        std::exit(1);
    }
    std::printf("loaded %zu parameters: L=%d NH=%d C=%d V=%d\n", params.size(), cfg.L, cfg.NH, cfg.C, cfg.V);
}

void GPT2::forward(const int* tokens, int T, float* logits, float* trace) {
    // TODO (Exercise 6)
}

void GPT2::forward_step(int token, int pos, float* logits) {
    // TODO (Exercise 9)
}
