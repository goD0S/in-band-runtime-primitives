#include "model_runner.h"
#include "rtp_core.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>

using IDs = std::vector<llama_token>;
using Time = std::chrono::steady_clock;

static void write_ids(const IDs & ids) {
    std::cout << '[';
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) std::cout << ',';
        std::cout << ids[i];
    }
    std::cout << ']';
}

static double elapsed_ms(Time::time_point begin, Time::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    try {
        rtp::ModelConfig cfg;
        cfg.path = argv[1];
        cfg.backend_dir = argv[2];
        cfg.n_ctx = 2048;
        llama_log_set([](ggml_log_level level, const char * message, void *) {
            if (level >= GGML_LOG_LEVEL_ERROR) std::cerr << message;
        }, nullptr);
        llama_backend_init();
        rtp::Model model;
        std::unique_ptr<rtp::Session> session;
        std::string error;
        if (!model.load(cfg, error) || !model.make_session(cfg.n_ctx, session, error))
            throw std::runtime_error(error);
        const auto tokenize = [&](const std::string & text, bool specials = false) {
            auto result = rtp::tokenize_text(model.vocab(), text, false, specials, error);
            if (result.empty() || !error.empty()) throw std::runtime_error("tokenize: " + error);
            return result;
        };
        const auto head = tokenize("<|im_start|>user\nRead the clock and reply with the remaining time.\n", true);
        const auto ending = tokenize("\n<|im_end|>\n<|im_start|>assistant\n<rt-call name=\"clock\"/>", true);
        const auto padding = tokenize(" The local clock measures elapsed monotonic time.");
        std::cout << "{\"ready\":true}" << std::endl;
        std::string mode, shape;
        size_t count;
        while (std::cin >> mode >> count >> shape) {
            if (count < head.size() + ending.size() || count > 1536 ||
                    (shape != "short" && shape != "xml")) throw std::runtime_error("invalid fixture");
            IDs prefix(head);
            for (size_t i = 0; prefix.size() < count - ending.size() + 1; ++i)
                prefix.push_back(padding[i % padding.size()]);
            prefix.insert(prefix.end(), ending.begin(), ending.end() - 1);
            const auto trigger = ending.back();
            const auto resolve = [&] {
                // Fixed virtual instant for a paired transport measurement, through the real clock formatter.
                const auto value = rtp::remaining_ms(5'000'000'000LL, 4'993'000'000LL);
                return shape == "short" ? std::to_string(value) : rtp::format_clock_result(value);
            };
            if (mode == "fixture") {
                std::cout << "{\"prefix\":";
                write_ids(prefix);
                std::cout << ",\"trigger\":" << trigger << ",\"ids\":";
                write_ids(tokenize(resolve()));
                std::cout << ",\"value\":7,\"payload\":\"" << rtp::json_escape(resolve()) << "\"}" << std::endl;
                continue;
            }
            if (mode != "native" && mode != "cached" && mode != "replay")
                throw std::runtime_error("unknown mode");
            session->clear_kv(false);
            const auto start = Time::now();
            if (!session->decode(prefix, true, error) || !session->logits_last())
                throw std::runtime_error("prefill: " + error);
            const auto begin = Time::now();
            std::cout << "{\"trigger\":" << trigger << '}' << std::endl;
            std::string payload;
            if (mode == "cached") {
                if (!std::getline(std::cin >> std::ws, payload))
                    throw std::runtime_error("host disconnected while returning observation");
            } else {
                payload = resolve();
            }
            const auto payload_ids = tokenize(payload);
            IDs tail{trigger};
            tail.insert(tail.end(), payload_ids.begin(), payload_ids.end());
            const auto prepared = Time::now();
            if (mode == "replay") {
                session->clear_kv(false);
                prefix.insert(prefix.end(), tail.begin(), tail.end());
                tail.swap(prefix);
            }
            if (!session->decode(tail, true, error)) throw std::runtime_error("continuation: " + error);
            const auto * logits = session->logits_last();
            if (!logits) throw std::runtime_error("continuation logits missing");
            const auto done = Time::now();
            if (session->n_pos() != static_cast<int>(count + 1 + payload_ids.size()) ||
                    !session->memory_invariant(error)) throw std::runtime_error("cache: " + error);
            const auto next = std::max_element(logits, logits + model.n_vocab()) - logits;
            std::cout << "{\"prefill_ms\":" << elapsed_ms(start, begin)
                      << ",\"restore_ms\":" << elapsed_ms(begin, done)
                      << ",\"prepare_ms\":" << elapsed_ms(begin, prepared)
                      << ",\"forward_ms\":" << elapsed_ms(prepared, done)
                      << ",\"decoded\":" << tail.size() << ",\"next\":" << next
                      << ",\"payload_ids\":";
            write_ids(payload_ids);
            std::cout << '}' << std::endl;
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
