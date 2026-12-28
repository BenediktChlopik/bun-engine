// Records which experts the router picks (router trace) with an unpatched llama.cpp: an eval callback reads the tensors "ffn_moe_topk-<layer>".
// Works for every MoE model and on every backend, also on the CPU alone. benchmarks/cache_sim.py reads the result.
//
// build (LC = llama.cpp's folder, built in $LC/build). One command on one line:
//   g++ -std=c++17 -O2 benchmarks/router_trace.cpp -o router_trace -I$LC/include -I$LC/ggml/include -I$LC/common -I$LC/vendor
//       -L$LC/build/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$LC/build/bin
// usage: router_trace OUT.rtr [--weights] LLAMA_OPTIONS     e.g. -m model.gguf -f prompt.txt -n 512 -c 8192 -ngl 99 -cmoe
//   Reads the prompt (at most 32 tokens at a time), then samples -n tokens one by one. The file is replaced.
//
// format, little endian: "RTR1", u32 flags (1 = weights, 2 = synthetic), u32 layers, u32 experts, u32 experts per token; then one row per token and layer:
//   u32 token (its position), u16 layer, u16 tokens in the batch (1 = generated), u16 ids[k] by falling probability, with weights: f32 p[k]
// p is the router's softmax over all experts, before it is normalized over the selected ones. Rows are ordered by batch, layer, token.
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct Layer {
    std::vector<int32_t> ids;  // k per token
    std::vector<float> p;
};

struct Recorder {
    bool weights = false;
    int k = 0;
    std::map<int, Layer> layers;  // of the current batch
};

static int layer_of(const char* name, const char* prefix) {  // -1 if the name is not "<prefix><layer>"
    const size_t n = strlen(prefix);
    char* end = nullptr;
    if (strncmp(name, prefix, n) != 0 || name[n] < '0' || name[n] > '9') return -1;
    const long il = strtol(name + n, &end, 10);
    return *end ? -1 : (int)il;
}

static bool on_eval(ggml_tensor* t, bool ask, void* user) {
    auto& r = *(Recorder*)user;
    const int top = layer_of(t->name, "ffn_moe_topk-");
    const int w = r.weights ? layer_of(t->name, "ffn_moe_weights-") : -1;
    if (ask) return top >= 0 || w >= 0;
    if (top < 0 && w < 0) return true;
    std::vector<char> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    if (top >= 0) {  // [k, tokens], a view into the rows of the argsort
        r.k = (int)t->ne[0];
        for (int64_t i = 0; i < t->ne[1]; i++) {
            const auto* row = (const int32_t*)(buf.data() + i * t->nb[1]);
            r.layers[top].ids.insert(r.layers[top].ids.end(), row, row + r.k);
        }
    } else {  // [1, k, tokens]
        const auto* v = (const float*)buf.data();
        r.layers[w].p.insert(r.layers[w].p.end(), v, v + ggml_nelements(t));
    }
    return true;
}

template <class T>
static void put(FILE* f, T v) {
    fwrite(&v, sizeof(v), 1, f);
}

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc < 3 || argv[1][0] == '-') {
        fprintf(stderr, "usage: %s OUT.rtr [--weights] -m MODEL.gguf -f PROMPT.txt -n 512 [llama.cpp options]\n", argv[0]);
        return 1;
    }
    Recorder rec;
    const std::string out = argv[1];
    std::vector<char*> args = {argv[0]};
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--weights")) rec.weights = true;
        else args.push_back(argv[i]);
    }
    common_params params;
    common_init();
    if (!common_params_parse((int)args.size(), args.data(), params, LLAMA_EXAMPLE_COMPLETION)) return 1;
    params.cb_eval = on_eval;
    params.cb_eval_user_data = &rec;
    params.warmup = false;
    params.n_parallel = 1;
    // every token asks for its output, or the last layer would run for the last token only; small batches keep these outputs small
    params.n_batch = params.n_ubatch = std::min(32, params.n_ubatch);
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model* model = init->model();
    llama_context* ctx = init->context();
    if (!model || !ctx) return 1;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    auto tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (tokens.empty()) {
        fprintf(stderr, "router_trace: empty prompt, give -f or -p\n");
        return 1;
    }
    char meta[32] = "", arch[64] = "";
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    const int n_expert = llama_model_meta_val_str(model, (std::string(arch) + ".expert_count").c_str(), meta, sizeof(meta)) > 0 ? atoi(meta) : 0;
    if (n_expert <= 0 || n_expert > 65535) {
        fprintf(stderr, "router_trace: not a MoE model\n");
        return 1;
    }
    FILE* f = fopen(out.c_str(), "wb");
    if (!f) {
        perror(out.c_str());
        return 1;
    }

    common_sampler_ptr smpl(common_sampler_init(model, params.sampling));
    common_batch batch(ctx);
    const int n_prompt = (int)tokens.size(), n_ctx = (int)llama_n_ctx(ctx);
    int pos = 0, n_gen = 0;
    bool ok = true;
    for (;;) {
        const int n = std::min((int)tokens.size() - pos, pos < n_prompt ? params.n_batch : 1);
        if (n <= 0) break;
        if (pos + n > n_ctx) {
            fprintf(stderr, "router_trace: the context is full (-c), stopped at token %d\n", pos);
            break;
        }
        batch.clear();
        for (int i = 0; i < n; i++) batch.add(tokens[pos + i], pos + i, 0, true);
        rec.layers.clear();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fprintf(stderr, "router_trace: decode failed at token %d\n", pos);
            ok = false;
            break;
        }
        if (pos == 0) {
            fwrite("RTR1", 1, 4, f);
            for (uint32_t v : {(uint32_t)rec.weights, (uint32_t)llama_model_n_layer(model), (uint32_t)n_expert, (uint32_t)rec.k}) put(f, v);
        }
        for (const auto& [il, l] : rec.layers) {
            const size_t want = (size_t)n * rec.k;
            if (l.ids.size() != want || (rec.weights && l.p.size() != want)) {
                fprintf(stderr, "router_trace: layer %d has %zu ids and %zu weights for %d tokens\n", il, l.ids.size(), l.p.size(), n);
                fclose(f);
                return 1;
            }
            for (int i = 0; i < n; i++) {
                put(f, (uint32_t)(pos + i));
                put(f, (uint16_t)il);
                put(f, (uint16_t)n);
                for (int j = 0; j < rec.k; j++) put(f, (uint16_t)l.ids[i * rec.k + j]);
                if (rec.weights) fwrite(&l.p[i * rec.k], sizeof(float), rec.k, f);
            }
        }
        if (rec.layers.empty()) {
            fprintf(stderr, "router_trace: no tensor named ffn_moe_topk-<layer> in the graph\n");
            ok = false;
            break;
        }
        pos += n;
        if (pos == (int)tokens.size() && n_gen < params.n_predict) {
            const llama_token t = common_sampler_sample(smpl.get(), ctx, n - 1);
            common_sampler_accept(smpl.get(), t, true);
            if (llama_vocab_is_eog(vocab, t) && !params.sampling.ignore_eos) break;
            tokens.push_back(t);
            n_gen++;
        }
    }
    ok &= !ferror(f);
    ok &= fclose(f) == 0;
    fprintf(stderr, "router_trace: %d prompt tokens, %d generated, %zu layers per token -> %s\n", std::min(pos, n_prompt), std::max(0, pos - n_prompt), rec.layers.size(), out.c_str());
    smpl.reset();
    batch = common_batch();
    init.reset();  // the engine reports its cache hits here
    common_log_flush(common_log_main());
    llama_backend_free();
    return ok ? 0 : 1;
}
