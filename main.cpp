// main.cpp: test, generate and benchmark.
//   ./gpt2 test                     compare every layer with PyTorch (ref_model.bin)
//   ./gpt2 generate N ids...        greedy-generate N tokens after the prompt ids
//   ./gpt2 generate-kv N ids...     same, using forward_step (KV cache)
//   ./gpt2 bench                    time the forward pass on 64 tokens, with a per-operation profile
#include <algorithm>
#include <cstring>

#include "gpt2.hpp"
#include "testlib.hpp"

static int argmax(const float* x, int n) { return int(std::max_element(x, x + n) - x); }

static std::vector<int> generate(GPT2& m, std::vector<int> tokens, int n_new, bool kv) {
    std::vector<float> logits;
    int V = m.cfg.V;
    if (kv) {
        logits.resize(V);
        for (int pos = 0; pos < (int)tokens.size(); pos++) m.forward_step(tokens[pos], pos, logits.data());
        for (int i = 0; i < n_new; i++) {
            tokens.push_back(argmax(logits.data(), V));
            if (i + 1 < n_new) m.forward_step(tokens.back(), (int)tokens.size() - 1, logits.data());
        }
    } else {
        for (int i = 0; i < n_new; i++) {
            int T = (int)tokens.size();
            logits.resize((size_t)T * V);
            m.forward(tokens.data(), T, logits.data());
            tokens.push_back(argmax(&logits[(size_t)(T - 1) * V], V));
        }
    }
    return tokens;
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "test";
    GPT2 model;
    model.load("gpt2_124M.bin");
    const Config& c = model.cfg;

    if (mode == "test" || mode == "test-kv") {
        auto r = load_refs("ref_model.bin");
        std::vector<int> tokens(r["tokens"].data.begin(), r["tokens"].data.end());
        int T = (int)tokens.size();
        size_t TC = (size_t)T * c.C;
        std::vector<float> logits((size_t)T * c.V), trace((size_t)(c.L + 1) * TC);
        model.forward(tokens.data(), T, logits.data(), trace.data());
        // Check layer by layer and stop at the first failure: that's where the bug is.
        bool ok = check("embedding", trace.data(), r["embed"].data.data(), TC, 1e-6);
        for (int i = 0; ok && i < c.L; i++) {
            std::string name = "block" + std::to_string(i);
            ok = check(name.c_str(), &trace[(i + 1) * TC], r[name].data.data(), TC, 1e-3);
        }
        if (ok) ok = check("logits", logits.data(), r["logits"].data.data(), logits.size(), 1e-3);
        int agree = 0;
        for (int t = 0; t < T; t++)
            agree += argmax(&logits[(size_t)t * c.V], c.V) == argmax(&r["logits"].data[(size_t)t * c.V], c.V);

        std::printf("top-1 prediction matches PyTorch at %d of %d positions\n", agree, T);
        std::printf(ok ? "MODEL TEST PASSED\n" : "MODEL TEST FAILED\n");

        if (mode == "test-kv") {
            std::vector<float> kvlogits(c.V);
            bool kv_ok = true;
            for (int pos = 0; kv_ok && pos < T; pos++) {
                model.forward_step(tokens[pos], pos, kvlogits.data());
                std::string name = "kv pos " + std::to_string(pos);
                kv_ok = check(name.c_str(), kvlogits.data(), &r["logits"].data[(size_t)pos * c.V], c.V, 1e-3);
            }
            std::printf(kv_ok ? "KV TEST PASSED\n" : "KV TEST FAILED\n");
            ok = ok && kv_ok;
        }

        return !ok;
    }

    if (mode == "generate" || mode == "generate-kv") {
        if (argc < 4) { std::fprintf(stderr, "usage: ./gpt2 %s N token_ids...\n", mode.c_str()); return 1; }
        std::vector<int> prompt;
        for (int i = 3; i < argc; i++) prompt.push_back(std::atoi(argv[i]));
        int n_new = std::atoi(argv[2]);
        Timer t;
        auto out = generate(model, prompt, n_new, mode == "generate-kv");
        double ms = t.ms();
        for (int id : out) std::printf("%d ", id);
        std::printf("\n");
        std::fprintf(stderr, "%d tokens in %.0f ms: %.2f tokens/s\n", n_new, ms, n_new * 1000.0 / ms);
        return 0;
    }

    if (mode == "bench") {
        // A 64-token input made by repeating the test prompt.
        auto r = load_refs("ref_model.bin");
        std::vector<int> prompt(r["tokens"].data.begin(), r["tokens"].data.end()), tokens;
        while (tokens.size() < 64) tokens.push_back(prompt[tokens.size() % prompt.size()]);
        std::vector<float> logits(64 * (size_t)c.V);
        model.forward(tokens.data(), 64, logits.data());  // warm-up run, not timed
        profile_table().clear();
        std::vector<double> runs;
        for (int i = 0; i < 3; i++) {
            Timer t;
            model.forward(tokens.data(), 64, logits.data());
            runs.push_back(t.ms());
        }
        std::sort(runs.begin(), runs.end());
        std::printf("forward pass, 64 tokens: median %.0f ms over 3 runs (min %.0f, max %.0f) = %.1f tokens/s\n",
                    runs[1], runs[0], runs[2], 64 * 1000.0 / runs[1]);
        double total = 0;
        for (auto& [name, ms] : profile_table()) total += ms;
        for (auto& [name, ms] : profile_table())
            std::printf("  %-10s %5.1f%% of profiled time (%.0f ms per run)\n", name.c_str(), 100 * ms / total, ms / 3);
        return 0;
    }
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
