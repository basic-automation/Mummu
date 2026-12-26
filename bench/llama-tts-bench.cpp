// Kokoro in llama.cpp, measured like `examples/kokoro-bench.rs` measures it in Mummu: one load, a warm-up
// line, then every other line LTB_REPS times, timed from the phoneme ids to the last sample.
// `llama-tts` itself speaks one text per process and prints two decimals, so its numbers are cold and coarse.
// It uses the calls of llama-tts (tools/tts/tts.cpp) and changes nothing in llama.cpp.
//
//   L=<llama.cpp checkout> B=<its build folder, with target llama-tts built>
//   g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -I$L/common -I$L/tools/mtmd -I$L/vendor bench/llama-tts-bench.cpp \
//       -o llama-tts-bench -L$B/bin -lmtmd -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$B/bin
//   LTB_REPS=3 [LTB_PCM_DIR=dir] [LTB_SEED=n] llama-tts-bench -m kokoro.gguf -mm mmproj-kokoro.gguf --tts-voice af_heart -t 8 -f kokoro-ids.txt
//
// The file holds phoneme ids, one sentence a line. They become the vocabulary's own symbols, which the pipeline
// maps back one by one, so both engines get the same ids and no text-to-phoneme step is in the comparison.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

using clk = std::chrono::steady_clock;
static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
static int fail(const char * what) { fprintf(stderr, "llama-tts-bench: %s\n", what); return 1; }

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_TTS, nullptr)) { return 1; }
    common_log_set_verbosity_thold(-1);
    mtmd_helper_log_set(common_log_default_callback, nullptr);
    const char * e = getenv("LTB_REPS");
    const int reps = e ? atoi(e) : 3;
    const char * dir = getenv("LTB_PCM_DIR");
    e = getenv("LTB_SEED");
    const uint32_t seed = e ? (uint32_t) atoi(e) : 0;
    params.embedding = true;

    const auto t0 = clk::now();
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * lctx = init->context();
    if (!model || !lctx) { return fail("cannot load the model"); }
    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu   = params.mmproj_use_gpu;
    mp.device    = params.mmproj_device;
    mp.n_threads = params.cpuparams.n_threads;
    mtmd::context_ptr mctx(mtmd_init_from_file(params.mmproj.path.c_str(), model, mp));
    if (!mctx) { return fail("cannot load the mmproj"); }
    mtmd::bitmap_ptr voice(mtmd_gen_audio_get_voice(mctx.get(), params.tts_voice.c_str()));
    if (!voice) { return fail("no such voice"); }
    mtmd_helper::gen_audio gen;
    gen.init(lctx, mctx.get());
    if (!gen.valid()) { return fail("no audio pipeline"); }
    const double load = since(t0);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<std::string> lines;
    std::vector<int> tokens;
    std::istringstream in(params.prompt);
    for (std::string l; std::getline(in, l);) {
        std::istringstream ids(l);
        std::string text;
        int n = 0;
        for (int id; ids >> id; n++) { text += llama_vocab_get_text(vocab, id); }
        if (n) { lines.push_back(text); tokens.push_back(n); }
    }

    // seconds of one sentence, its backbone's part, and its samples
    std::vector<float> pcm;
    int32_t rate = 0;
    double front = 0.0;
    auto speak = [&](const std::string & text) -> double {
        const auto t = clk::now();
        mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
        inp.prompt = text.c_str(); inp.prompt_len = text.size();
        inp.speaker_ref = voice.get();
        inp.seed = seed;
        inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
        if (gen.set_input(&inp) != 0) { return -1.0; }
        for (int32_t r; (r = gen.step_prompt(llama_n_batch(lctx))) != 0;) { if (r < 0) { return -1.0; } }
        front = since(t);
        const float * h = nullptr; bool stop = false;
        if (gen.step_gen(LLAMA_TOKEN_NULL, nullptr, &h, &stop) != 0) { return -1.0; }
        const char * data = nullptr; size_t len = 0; int64_t n = 0;
        if (gen.get_output(&rate, &data, &len, &n) != 0) { return -1.0; }
        const double s = since(t);
        pcm.assign((const float *) data, (const float *) data + n);
        return s;
    };

    if (lines.size() < 2) { return fail("want a warm-up line and at least one sentence"); }
    const double warm = speak(lines[0]);
    std::vector<std::vector<double>> secs(lines.size()), fronts(lines.size());
    std::vector<double> audio(lines.size());
    for (int r = 0; r < reps; r++) {
        for (size_t i = 1; i < lines.size(); i++) {
            const double s = speak(lines[i]);
            if (s < 0) { return fail("synthesis failed"); }
            secs[i].push_back(s); fronts[i].push_back(front);
            audio[i] = (double) pcm.size() / rate;
            if (dir && r == 0) {
                std::ofstream f(std::string(dir) + "/s" + std::to_string(i - 1) + ".pcm.f32", std::ios::binary);
                f.write((const char *) pcm.data(), pcm.size() * sizeof(float));
            }
        }
    }
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    // what is still held once the last answer is out
    long rest = 0;
    std::ifstream status("/proc/self/status");
    for (std::string l; std::getline(status, l);) { if (l.rfind("VmRSS:", 0) == 0) { rest = std::atol(l.c_str() + 6) / 1024; } }
    auto list = [](const std::vector<double> & v) { std::string s; char b[32]; for (double x : v) { snprintf(b, sizeof b, "%s%.5f", s.empty() ? "" : ",", x); s += b; } return s; };
    printf("TTS_JSON {\"engine\":\"llama.cpp\",\"threads\":%d,\"load_s\":%.3f,\"warm_s\":%.4f,\"peak_rss_mib\":%ld,\"rest_rss_mib\":%ld,\"sentences\":[", params.cpuparams.n_threads, load, warm, ru.ru_maxrss / 1024, rest);
    for (size_t i = 1; i < lines.size(); i++) {
        // it does not stream Kokoro: the first audio is the whole sentence
        printf("%s{\"tokens\":%d,\"audio_s\":%.3f,\"secs\":[%s],\"backbone_s\":[%s]}", i > 1 ? "," : "", tokens[i], audio[i], list(secs[i]).c_str(), list(fronts[i]).c_str());
    }
    printf("]}\n");
    fflush(stdout);
    _Exit(0);
}
