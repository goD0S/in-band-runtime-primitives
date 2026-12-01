#include "model_runner.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <thread>

using namespace std::chrono;
using IDs = std::vector<llama_token>;
using Time = steady_clock;

static double ms(Time::duration time) {
    return duration<double, std::milli>(time).count();
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 4) return 2;
    try {
        rtp::ModelConfig cfg;
        cfg.path = argv[1];
        cfg.backend_dir = argv[2];
        cfg.n_ctx = 512;
        if (argc == 4) cfg.lora_path = argv[3];
        llama_log_set([](ggml_log_level level, const char * message, void *) {
            if (level >= GGML_LOG_LEVEL_ERROR) std::cerr << message;
        }, nullptr);
        llama_backend_init();
        rtp::Model model;
        std::unique_ptr<rtp::Session> session;
        std::string error;
        if (!model.load(cfg, error) || !model.make_session(cfg.n_ctx, session, error))
            throw std::runtime_error(error);
        const auto tokenize = [&](const std::string & prompt, bool specials = false) {
            auto ids = rtp::tokenize_text(model.vocab(), prompt, specials, specials, error);
            if (ids.empty() || !error.empty()) throw std::runtime_error("tokenize: " + error);
            return ids;
        };
        const auto single = [&](char symbol) {
            const auto ids = tokenize(std::string(1, symbol));
            if (ids.size() != 1) throw std::runtime_error("control must be one token");
            return ids.front();
        };
        const auto q = single('Q'), w = single('W'), v = single('V'), d = single('D');
        const auto best_of = [&](llama_token a, llama_token b) {
            const auto * scores = session->logits_last();
            if (!scores) throw std::runtime_error("missing logits");
            return (scores[a] >= scores[b]) ? a : b;
        };
        const IDs second = tokenize("\nGate 2 (after work). Q reads the clock, W passes.\nChoice:\n");
        const IDs final = tokenize("\nDecision. V uses verification, D delivers the draft.\nChoice:\n");
        const auto decode = [&](const IDs & ids) {
            if (!session->decode(ids, true, error)) throw std::runtime_error("decode: " + error);
        };
        const auto token_array = [](const IDs & ids) {
            std::string out = "[";
            for (auto token : ids) {
                if (out.size() > 1) out += ',';
                out += std::to_string(token);
            }
            return out + ']';
        };
        std::cout << std::setprecision(12) << "{\"ready\":true}" << std::endl;
        std::string mode, path;
        int slot1, slot2, sham1, sham2, unit, oracle_gate, verification_ms;
        while (std::cin >> mode >> slot1 >> slot2 >> sham1 >> sham2 >> unit >> oracle_gate >> verification_ms >> std::ws &&
               std::getline(std::cin, path)) {
            if ((mode != "active" && mode != "none" && mode != "early" && mode != "late" &&
                 mode != "sham" && mode != "oracle") || slot1 <= slot2 || slot1 > 9 ||
                    slot2 < 1 || unit < 40 || unit > 200 || oracle_gate < -1 || oracle_gate > 1 ||
                    verification_ms < 0 || verification_ms > 2'000)
                throw std::runtime_error("invalid schedule parameters");
            std::ifstream input(path, std::ios::binary);
            if (!input) throw std::runtime_error("cannot read prompt");
            const std::string prompt{std::istreambuf_iterator<char>(input), {}};
            const auto prefix = tokenize(prompt, true);
            session->clear_kv(false);
            decode(prefix);
            if (!session->logits_last()) throw std::runtime_error("prefill logits missing");
            // The draft is already resident. The clock starts at the draft handoff.
            const auto start = Time::now();
            const auto deadline = start + milliseconds(10 * unit);
            const std::array<int, 2> plan{slot1, slot2}, substitutes{sham1, sham2};
            int queried = -1, value = -1;
            std::array<int64_t, 2> truth{};
            std::array<double, 2> gate_ms{};
            std::array<char, 2> choice{};
            IDs observation;
            int observation_pos = -1;
            for (int gate = 0; gate < 2; ++gate) {
                std::this_thread::sleep_until(deadline - milliseconds(plan[gate] * unit + unit / 2));
                const auto selected = (mode == "active" || mode == "sham") && queried < 0
                    ? best_of(q, w) : (mode == "early" && gate == 0) || (mode == "late" && gate == 1) ||
                       (mode == "oracle" && oracle_gate == gate) ? q : w;
                const auto now = Time::now();
                gate_ms[gate] = ms(now - start);
                truth[gate] = std::max<int64_t>(0, duration_cast<milliseconds>(deadline - now).count() / unit);
                choice[gate] = selected == q ? 'Q' : 'W';
                IDs next{selected};
                if (selected == q) {
                    queried = gate;
                    value = mode == "sham" ? substitutes[gate] : static_cast<int>(truth[gate]);
                    observation = tokenize("\nClock units: " + std::to_string(value));
                    observation_pos = session->n_pos() + 1;
                    next.insert(next.end(), observation.begin(), observation.end());
                }
                const auto & checkpoint = gate == 0 ? second : final;
                next.insert(next.end(), checkpoint.begin(), checkpoint.end());
                decode(next);
            }
            const auto action = best_of(v, d);
            decode({action});
            if (!session->logits_last() || !session->memory_invariant(error))
                throw std::runtime_error("continuation: " + error);
            const auto action_at = Time::now();
            // Late-gate checks spend their declared cost on the real wall clock. A simulated
            // check stops shortly past the deadline if the model chose work that cannot fit.
            if (action == v) std::this_thread::sleep_until(std::min(action_at + milliseconds(verification_ms),
                                                                  deadline + milliseconds(1)));
            const auto complete_at = Time::now();
            std::cout << "{\"choices\":\"" << choice[0] << choice[1] << "\",\"action\":\""
                      << (action == v ? 'V' : 'D') << "\",\"queried\":" << queried
                      << ",\"shown\":" << value << ",\"actual\":[" << truth[0] << ',' << truth[1]
                      << "],\"gate_ms\":[" << gate_ms[0] << ',' << gate_ms[1]
                      << "],\"decision_ms\":" << ms(action_at - start)
                      << ",\"complete_ms\":" << ms(complete_at - start)
                      << ",\"verification_ms\":" << verification_ms
                      << ",\"on_time\":" << (complete_at <= deadline ? "true" : "false")
                      << ",\"budget_ms\":" << 10 * unit << ",\"input_tokens\":" << prefix.size()
                      << ",\"observation_pos\":" << observation_pos << ",\"observation_ids\":"
                      << token_array(observation) << ",\"committed_tokens\":" << session->n_pos()
                      << ",\"prefix_ids\":" << token_array(prefix) << '}' << std::endl;
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
