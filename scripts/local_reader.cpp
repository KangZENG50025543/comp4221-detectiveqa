// Greedy GGUF reader for the development diagnostic. Offline, no HTTP server.
// Windows x64 with llama.cpp b13267. Compile against that release's headers.
// stdin contains one UTF-8 file path per line. stdout is a tab-delimited
// receipt with prompt length, sampled length, stop status and hex output.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T>
static T symbol(HMODULE library, const char * name) {
    auto fn = GetProcAddress(library, name);
    if (!fn) throw std::runtime_error(std::string("Missing runtime symbol ") + name);
    return reinterpret_cast<T>(fn);
}
static void check(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}
int main(int argc, char ** argv) try {
    check(argc == 2, "Usage: local-reader model.gguf");
    check(SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32 |
                                 LOAD_LIBRARY_SEARCH_USER_DIRS) != 0, "DLL path");
    const auto gg = LoadLibraryW(L"ggml.dll");
    const auto lm = LoadLibraryW(L"llama.dll");
    check(gg && lm, "Missing ggml or llama runtime");
    symbol<decltype(&::ggml_backend_load_all)>(gg, "ggml_backend_load_all")();
#define BIND(f) const auto f = symbol<decltype(&::f)>(lm, #f)
    BIND(llama_backend_init); BIND(llama_backend_free); BIND(llama_supports_gpu_offload);
    BIND(llama_model_default_params); BIND(llama_model_load_from_file); BIND(llama_model_get_vocab);
    BIND(llama_context_default_params); BIND(llama_init_from_model);
    BIND(llama_free); BIND(llama_model_free); BIND(llama_get_memory); BIND(llama_memory_clear);
    BIND(llama_vocab_n_tokens); BIND(llama_vocab_is_eog); BIND(llama_tokenize); BIND(llama_token_to_piece);
    BIND(llama_batch_ext_init); BIND(llama_batch_ext_free); BIND(llama_batch_ext_clear);
    BIND(llama_batch_ext_add_token); BIND(llama_batch_ext_set_pos); BIND(llama_batch_ext_set_output_logits);
    BIND(llama_process); BIND(llama_get_logits_ith);
#undef BIND
    llama_backend_init();
    check(llama_supports_gpu_offload(), "No GPU offload backend");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto model = llama_model_load_from_file(argv[1], mp);
    check(model, "Model load failed");
    auto vocab = llama_model_get_vocab(model);
    int vocab_size = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = 1024; cp.n_ubatch = 512;
    cp.n_seq_max = 1; cp.n_threads = 4; cp.n_threads_batch = 4;
    auto ctx = llama_init_from_model(model, cp);
    check(ctx, "Context creation failed");
    auto batch = llama_batch_ext_init(ctx);
    check(batch, "Batch init failed");
    std::cout << "READY" << std::endl;
    std::string file;
    constexpr int limit = 48;
    while (std::getline(std::cin, file)) {
        std::ifstream stream(file, std::ios::binary);
        check(static_cast<bool>(stream), "Missing input");
        std::string prompt((std::istreambuf_iterator<char>(stream)), {});
        check(!prompt.empty() && prompt.size() < 500000, "Prompt size");
        std::vector<llama_token> tokens(cp.n_ctx);
        int n = llama_tokenize(vocab, prompt.data(), int(prompt.size()), tokens.data(), int(tokens.size()), false, true);
        check(n > 0 && n + limit < int(cp.n_ctx), "Input exceeds context. No truncation is allowed.");
        llama_memory_clear(llama_get_memory(ctx), true);
        int p = 0;
        auto decode = [&](const llama_token * ids, int count) {
            llama_batch_ext_clear(batch);
            for (int j = 0; j < count; ++j) {
                auto i = llama_batch_ext_add_token(batch, 0, ids[j]);
                check(i >= 0, "Batch append failed");
                llama_pos pos = p++;
                check(llama_batch_ext_set_pos(batch, i, &pos), "Position failed");
                check(llama_batch_ext_set_output_logits(batch, i, j == count-1), "Logits flag failed");
            }
            check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "Decode failed");
        };
        while (p < n) decode(tokens.data() + p, std::min(n-p, int(cp.n_batch)));
        std::string bytes;
        int generated = 0;
        bool end = false;
        for (; generated < limit; ++generated) {
            float * logits = llama_get_logits_ith(ctx, -1);
            check(logits, "Missing logits");
            llama_token next = llama_token(std::max_element(logits, logits + vocab_size) - logits);
            check(std::isfinite(logits[next]), "Nonfinite output");
            if (llama_vocab_is_eog(vocab, next)) { end = true; break; }
            char piece[4096];
            int m = llama_token_to_piece(vocab, next, piece, int(sizeof(piece)), 0, true);
            check(m >= 0, "Invalid token");
            bytes.append(piece, m);
            if (generated + 1 < limit) decode(&next, 1);
        }
        std::cout << n << '\t' << generated << '\t' << (end ? "end" : "limit") << '\t';
        constexpr char hex[] = "0123456789abcdef";
        for (unsigned char c : bytes) std::cout << hex[c/16] << hex[c%16];
        std::cout << std::endl;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr << e.what() << std::endl;
    return 2;
}
