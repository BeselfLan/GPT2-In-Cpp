// test_ops.cpp: checks each operation in ops.cpp against PyTorch (ref_ops.bin).
#include "ops.hpp"
#include "testlib.hpp"

int main() {
    auto r = load_refs("ref_ops.bin");
    int failed = 0;
    auto run = [&](const char* name, const std::vector<float>& got, double tol) {
        std::string key = std::string(name) + ".out";
        if (!check(name, got.data(), r[key].data.data(), got.size(), tol)) failed++;
    };
    {
        auto &x = r["matmul.x"], &W = r["matmul.W"], &b = r["matmul.b"];
        int T = x.shape[0], C = x.shape[1], OC = W.shape[1];
        std::vector<float> out((size_t)T * OC);
        matmul(out.data(), x.data.data(), W.data.data(), b.data.data(), T, C, OC);
        run("matmul", out, 1e-5);
    }
    {
        auto &x = r["layernorm.x"], &g = r["layernorm.g"], &b = r["layernorm.b"];
        int T = x.shape[0], C = x.shape[1];
        std::vector<float> out((size_t)T * C);
        layernorm(out.data(), x.data.data(), g.data.data(), b.data.data(), T, C);
        run("layernorm", out, 1e-5);
    }
    {
        auto& x = r["gelu.x"];
        std::vector<float> out(x.data.size());
        gelu(out.data(), x.data.data(), (int)x.data.size());
        run("gelu", out, 1e-6);
    }
    {
        auto& x = r["softmax.x"];
        int rows = x.shape[0], N = x.shape[1];
        std::vector<float> out(x.data.size());
        for (int i = 0; i < rows; i++) softmax(&out[(size_t)i * N], &x.data[(size_t)i * N], N);
        run("softmax", out, 1e-6);
    }
    {
        auto& qkv = r["attention.qkv"];
        int T = qkv.shape[0], C = qkv.shape[1] / 3;
        std::vector<float> out((size_t)T * C);
        attention(out.data(), qkv.data.data(), T, C, 12);
        run("attention", out, 1e-5);
    }
    {
        auto &x = r["lm_head.x"], &wte = r["lm_head.wte"];
        int T = x.shape[0], C = x.shape[1], V = wte.shape[0];
        std::vector<float> out((size_t)T * V);
        lm_head(out.data(), x.data.data(), wte.data.data(), T, C, V);
        run("lm_head", out, 1e-5);
    }
    std::printf(failed ? "%d operation(s) failed\n" : "all operations passed\n", failed);
    return failed != 0;
}
