#include "model_runner.h"
#include "rtp_core.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <thread>

using namespace std::chrono;
using rtp::Session;
using IDs = std::vector<llama_token>;

static void append(IDs & to, const IDs & from) {
    to.insert(to.end(), from.begin(), from.end());
}

struct Trial {
    int64_t observed;
    double prefill_ms;
    double restore_ms;
    double total_ms;
    std::string answer;
    bool expected_wait;
    bool correct;
    bool on_time;
    int n_tail;
};

static double ms(steady_clock::duration elapsed) {
    return duration<double, std::milli>(elapsed).count();
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    try {
        constexpr int budget_ms = 700;
        constexpr int threshold_ms = 350;
        rtp::Model model;
        rtp::ModelConfig cfg;
        cfg.path = argv[1];
        cfg.n_ctx = 512;
        std::string error;
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level >= GGML_LOG_LEVEL_ERROR) std::fprintf(stderr, "%s", text);
        }, nullptr);
        llama_backend_init();
        if (!model.load(cfg, error)) throw std::runtime_error(error);
        std::unique_ptr<Session> session;
        if (!model.make_session(cfg.n_ctx, session, error)) throw std::runtime_error(error);
        auto tokenize = [&](const std::string & text) {
            auto ids = rtp::tokenize_text(model.vocab(), text, false, true, error);
            if (ids.empty()) throw std::runtime_error("empty token list: " + error);
            return ids;
        };
        const IDs prefix = tokenize(
            "<|im_start|>user\n"
            "Follow this action rule for a task with a 700 ms budget. "
            "If the remaining time is 350 ms or more, answer WAIT. "
            "If it is less than 350 ms, answer GO. "
            "For example, 500 means WAIT, 200 means GO. "
            "Answer with the single uppercase word only.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\nRemaining time (ms)");
        const IDs trigger = tokenize(":");
        const auto trial = [&](int stall_ms, std::string mode) {
            session->clear_kv(false);
            const auto start = steady_clock::now();
            if (!session->decode(prefix, true, error) || !session->logits_last())
                throw std::runtime_error("prefill: " + error);
            const auto pref_done = steady_clock::now();
            std::this_thread::sleep_for(milliseconds(stall_ms));
            const auto observed_at = steady_clock::now();
            const auto elapsed_ns = duration_cast<nanoseconds>(observed_at - start).count();
            const auto truth = rtp::remaining_ms(budget_ms * 1'000'000LL, elapsed_ns);
            const auto value = mode == "static" ? budget_ms : truth;
            IDs tail(trigger);
            append(tail, tokenize(" " + std::to_string(value) + "\nAnswer:"));
            const auto resume = steady_clock::now();
            if (mode == "replay") {
                session->clear_kv(false);
                IDs full(prefix);
                append(full, tail);
                if (!session->decode(full, true, error))
                    throw std::runtime_error("warm full replay: " + error);
            } else if (!session->decode(tail, true, error)) {
                throw std::runtime_error("native suffix: " + error);
            }
            const auto * scores = session->logits_last();
            if (!scores) throw std::runtime_error("no logits");
            const auto end_forward = steady_clock::now();
            const llama_token best = static_cast<llama_token>(
                std::max_element(scores, scores + model.n_vocab()) - scores);
            auto word = rtp::token_piece(model.vocab(), best, error);
            word.erase(0, word.find_first_not_of(" \r\n\t"));
            const bool expected_wait = truth >= threshold_ms;
            return Trial{truth, ms(pref_done-start), ms(end_forward-resume),
                ms(steady_clock::now()-start), word, expected_wait,
                word == (expected_wait ? "WAIT" : "GO"), false, static_cast<int>(tail.size())};
        };

        // Warm both batch shapes and exclude these runs.
        trial(0, "native");
        trial(0, "replay");
        trial(0, "static");
        const std::array<int, 3> stall_levels = {0, 220, 440};
        std::mt19937 order_rng(41029);
        std::array<int, 30> pair_order{};
        for (int i = 0; i < 30; ++i) pair_order[i] = i;
        std::shuffle(pair_order.begin(), pair_order.end(), order_rng);
        std::printf("pair,order,stall_ms,configuration,clock_ms,prefill_ms,resume_ms,total_ms,"
                    "tail_tokens,answer,expected,correct,on_time\n");
        for (const auto pair_id : pair_order) {
            std::array<const char *, 3> modes = {"native", "static", "replay"};
            std::shuffle(modes.begin(), modes.end(), order_rng);
            const int delay = stall_levels[pair_id % stall_levels.size()];
            for (size_t i = 0; i < modes.size(); ++i) {
                auto result = trial(delay, modes[i]);
                result.on_time = result.total_ms <= budget_ms;
                std::printf("%d,%zu,%d,%s,%lld,%.6f,%.6f,%.6f,%d,%s,%s,%d,%d\n", pair_id, i, delay,
                    modes[i], static_cast<long long>(result.observed), result.prefill_ms,
                    result.restore_ms, result.total_ms, result.n_tail,
                    (result.answer == "GO" || result.answer == "WAIT") ? result.answer.c_str() : "OTHER",
                    result.expected_wait ? "WAIT" : "GO", result.correct, result.on_time);
                std::fflush(stdout);
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

