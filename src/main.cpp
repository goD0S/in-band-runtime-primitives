// rtp_cli - single-context decode-time runtime primitive PoC.
//
// Scenarios:
//   selftest   deterministic core tests (no model)
//   rng-hist   independent RNG histogram (no model)
//   run        one native/control intervention run with a JSONL trace
//   modeltest  logits equivalence + capacity + control checks on a small model
//   behavior   same committed prefix, different injected values, model output
//   optional   free-model trigger trials (not graded for answer quality)

#include "model_runner.h"
#include "rtp_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace rtp;

namespace {

// ---------------------------------------------------------------------------
// misc helpers
// ---------------------------------------------------------------------------
int64_t steady_ns_now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

double ms_between(int64_t a, int64_t b) { return (double) (b - a) / 1e6; }

std::string jstr(const std::string & s) { return "\"" + json_escape(s) + "\""; }

std::string jids(const std::vector<llama_token> & ids) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) os << ",";
        os << ids[i];
    }
    os << "]";
    return os.str();
}

std::string jints(const std::vector<int64_t> & v) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        os << v[i];
    }
    os << "]";
    return os.str();
}

std::string jdoubles(const std::vector<double> & v) {
    std::ostringstream os;
    os << "[" << std::setprecision(12);
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        os << v[i];
    }
    os << "]";
    return os.str();
}

std::string jdraws(const std::vector<RngDraw> & draws) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < draws.size(); ++i) {
        if (i) os << ",";
        os << "{\"attempt\":" << draws[i].draw_index
           << ",\"raw\":" << draws[i].raw
           << ",\"threshold\":" << draws[i].threshold
           << ",\"accepted\":" << (draws[i].accepted ? "true" : "false")
           << ",\"value\":" << (draws[i].accepted ? std::to_string(draws[i].value) : "null")
           << "}";
    }
    os << "]";
    return os.str();
}

bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool write_file(const std::string & path, const std::string & text) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << text;
    return (bool) f;
}

uint64_t fnv1a(const std::vector<llama_token> & ids) {
    uint64_t h = 1469598103934665603ULL;
    for (auto id : ids) {
        uint64_t v = (uint64_t) (uint32_t) id;
        for (int b = 0; b < 4; ++b) {
            h ^= (v >> (8 * b)) & 0xff;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

std::string hex64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) v);
    return buf;
}

struct ClockStamp {
    int64_t t_ns = 0;
    int64_t t_steady_ns = 0;
};

ClockStamp stamp_now(const ClockSource & c) {
    ClockStamp s;
    s.t_ns = c.now_ns();
    s.t_steady_ns = steady_ns_now();
    return s;
}

// ---------------------------------------------------------------------------
// Event trace (JSONL)
// ---------------------------------------------------------------------------
class Trace {
public:
    explicit Trace(const std::string & path) {
        if (!path.empty()) {
            f_.open(path, std::ios::binary);
            open_ = (bool) f_;
        }
    }
    bool open() const { return open_; }
    void emit(const std::string & kind, const ClockStamp & s, const std::string & fields = "") {
        if (!open_) return;
        f_ << "{\"seq\":" << seq_++
           << ",\"kind\":" << jstr(kind)
           << ",\"t_ns\":" << s.t_ns
           << ",\"t_steady_ns\":" << s.t_steady_ns;
        if (!fields.empty()) f_ << "," << fields;
        f_ << "}\n";
    }
private:
    std::ofstream f_;
    bool open_ = false;
    int64_t seq_ = 0;
};

// ---------------------------------------------------------------------------
// config
// ---------------------------------------------------------------------------
struct RunConfig {
    ModelConfig model;
    std::string system;
    std::string user;
    std::string raw_prompt;
    std::string prompt_file;
    std::string trigger = "fixed";     // fixed | clock | model | atomic | none
    std::string primitive = "rand";    // clock | rand (forced)
    int at_step = 0;
    int64_t deadline_ms = 500;
    bool bind_clock_deadline = false;
    AtomicTable atomic;
    bool compact_result = false;
    int max_calls = 1;
    uint32_t width = 4;
    uint64_t seed = 1;
    int max_steps = 32;
    int post_steps = 8;
    int capture_at_sampled = -1;       // >=0: capture logits and stop after N sampled commits
    bool display_only = false;
    bool reference = false;
    bool dump_ids = false;
    std::string dump_ids_path;
    std::string trace_path;
    std::string out_path;
    int stall_ms = 0;
    int64_t episode_elapsed_ms = 0;
    int64_t received_steady_ns = 0;
    bool inject_override = false;
    int64_t inject_value = 0;
    float temperature = 0.0f;
    float top_p = 0.95f;
    uint32_t sampler_seed = LLAMA_DEFAULT_SEED;
    bool include_logits_top = true;
};

struct CallRecord {
    int index = 0;
    std::string primitive;
    std::string call_text;
    int64_t value = 0;
    int64_t deadline_ms = 0;
    int64_t model_deadline_ms = -1;
    bool bound_clock_deadline = false;
    uint32_t width = 0;
    std::string payload;
    std::vector<llama_token> payload_ids;
    bool forced = false;
    bool injected = false;
    bool capacity_rejected = false;
    bool display_only = false;
    bool scanned_observation = false;
    int trigger_step = -1;
    int trigger_token_id = -1;
    int trigger_pos = -1;
    ClockStamp observed, dispatched, stall_end, primitive_done, injection_start, injection_end;
    double detect_ms = 0;
    double dispatch_ms = 0;
    double stall_ms = 0;
    double primitive_ms = 0;
    double injection_ms = 0;
    double end_to_end_ms = 0;
    uint64_t rng_seed = 0;
    uint64_t rng_attempts = 0;
    uint64_t rng_rejects = 0;
    std::vector<RngDraw> draws;
    std::string error;
};

struct RunResult {
    std::string scenario;
    std::string model_path;
    std::string clock_kind;
    int64_t clock_origin_ns = 0;
    int64_t request_start_ns = 0;
    std::string prompt_text;
    std::vector<llama_token> prompt_ids;
    std::vector<TokenRec> committed;
    std::vector<llama_token> canonical_ids;
    std::vector<CallRecord> calls;
    int sampled = 0;
    int injected = 0;
    int capacity_rejections = 0;
    int malformed_calls = 0;
    int steps = 0;
    bool fired = false;
    bool eog = false;
    bool no_call = false;
    bool invariants_ok = true;
    std::string invariant_error;
    double prefill_ms = 0;
    double generate_ms = 0;
    double total_ms = 0;
    int logits_position_count = 0;
    bool have_native_logits = false;
    std::vector<float> native_logits;
    bool have_comparison = false;
    // comparison
    double full_max_abs = 0, full_mean_abs = 0, full_cosine = 1.0;
    double sep_max_abs = 0, sep_mean_abs = 0, sep_cosine = 1.0;
    int native_argmax = -1, full_argmax = -1, sep_argmax = -1;
    bool full_argmax_match = false, sep_argmax_match = false;
    double full_top1_delta = 0, sep_top1_delta = 0;
    double ref_full_ms = 0, ref_sep_ms = 0;
    std::string generated_text;
    std::vector<llama_token> post_ids;
    std::vector<llama_token> injection_ids;
    size_t injection_gen_count = 0;
    std::string post_text;
    bool dump_ids_written = false;
};

// ---------------------------------------------------------------------------
// prompt building
// ---------------------------------------------------------------------------
bool build_prompt(Model & model, const RunConfig & cfg, std::string & text, std::string & err) {
    if (!cfg.prompt_file.empty()) {
        if (!read_file(cfg.prompt_file, text)) {
            err = "cannot read prompt file: " + cfg.prompt_file;
            return false;
        }
        return true;
    }
    if (!cfg.raw_prompt.empty()) {
        text = cfg.raw_prompt;
        return true;
    }
    if (cfg.user.empty()) {
        err = "no prompt: pass --prompt, --prompt-file, or --user";
        return false;
    }
    text = apply_chat_template(model, cfg.system, cfg.user, true, err);
    return err.empty();
}

// ---------------------------------------------------------------------------
// logits comparison
// ---------------------------------------------------------------------------
struct LogitsCmp {
    double max_abs = 0;
    double mean_abs = 0;
    double cosine = 1.0;
    int argmax_a = -1;
    int argmax_b = -1;
    bool argmax_match = false;
    double top1_delta = 0;
    int top8_overlap = 0;
};

std::vector<int> topk_ids(const std::vector<float> & v, int k) {
    std::vector<int> ids(v.size());
    for (size_t i = 0; i < v.size(); ++i) ids[i] = (int) i;
    const int kk = std::min<int>(k, (int) v.size());
    std::partial_sort(ids.begin(), ids.begin() + kk, ids.end(),
                      [&](int a, int b) { return v[a] > v[b]; });
    ids.resize(kk);
    return ids;
}

LogitsCmp compare_logits(const std::vector<float> & a, const std::vector<float> & b) {
    LogitsCmp c;
    if (a.size() != b.size() || a.empty()) return c;
    double sum_abs = 0;
    double dot = 0, na = 0, nb = 0;
    int amax = 0, bmax = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        c.max_abs = std::max(c.max_abs, d);
        sum_abs += d;
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
        if (a[i] > a[amax]) amax = (int) i;
        if (b[i] > b[bmax]) bmax = (int) i;
    }
    c.mean_abs = sum_abs / (double) a.size();
    c.cosine = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
    c.argmax_a = amax;
    c.argmax_b = bmax;
    c.argmax_match = (amax == bmax);
    c.top1_delta = (double) a[amax] - (double) b[amax];
    const auto ta = topk_ids(a, 8);
    const auto tb = topk_ids(b, 8);
    for (int x : ta) for (int y : tb) if (x == y) ++c.top8_overlap;
    return c;
}

// ---------------------------------------------------------------------------
// one intervention run
// ---------------------------------------------------------------------------
struct PrimitiveValue {
    bool ok = false;
    int64_t value = 0;
    std::string payload;
    uint64_t rng_seed = 0;
    uint64_t attempts = 0;
    uint64_t rejects = 0;
    std::vector<RngDraw> draws;
    std::string error;
};

PrimitiveValue compute_primitive(const Call & call, int64_t request_start_ns,
                                 int64_t service_ns,
                                 uint64_t request_seed, int call_index,
                                 bool override_value, int64_t override,
                                 bool compact_result, bool atomic) {
    PrimitiveValue p;
    PrimitiveKind kind = call.kind;
    try {
        if (kind == PrimitiveKind::Clock) {
            int64_t dl = 0;
            if (!make_deadline_ms(request_start_ns, call.deadline_ms, dl)) {
                p.error = "invalid deadline";
                return p;
            }
            int64_t v = remaining_ms(dl, service_ns);
            if (override_value) {
                if (override < 0 || override > 3600000) { p.error = "override out of range"; return p; }
                v = override;
            }
            p.value = v;
            p.payload = compact_result ? format_compact_clock_result(v) : format_clock_result(v);
        } else {
            const uint32_t width = call.width;
            auto rng = atomic ? UniformStream::atomic_v1(request_seed, call_index, width)
                              : UniformStream(mix_seed(request_seed, call_index), width);
            uint32_t v = rng.draw();
            if (override_value) {
                if (override < 0 || override >= (int64_t) width) { p.error = "override out of range"; return p; }
                v = (uint32_t) override;
            }
            p.value = v;
            p.payload = compact_result ? format_compact_rand_result(v) : format_rand_result(v);
            p.rng_seed = rng.seed();
            p.attempts = rng.attempts();
            p.rejects = rng.rejects();
            p.draws = rng.log();
        }
        p.ok = true;
    } catch (const std::exception & e) {
        p.error = e.what();
    }
    return p;
}

RunResult run_native(Model & model, const RunConfig & cfg, const std::string & scenario) {
    RunResult r;
    r.scenario = scenario;
    r.model_path = model.path();
    std::string err;

    if (!build_prompt(model, cfg, r.prompt_text, err)) {
        throw std::runtime_error(err);
    }
    r.prompt_ids = tokenize_text(model.vocab(), r.prompt_text, true, true, err);
    if (!err.empty()) throw std::runtime_error(err);
    if (r.prompt_ids.empty()) throw std::runtime_error("prompt tokenized to empty");
    if ((int) r.prompt_ids.size() >= cfg.model.n_ctx) {
        throw std::runtime_error("prompt does not fit in n_ctx");
    }

    std::unique_ptr<Session> sp;
    if (!model.sample_config(cfg.temperature, cfg.top_p, cfg.sampler_seed, sp, err, cfg.model.n_ctx)) {
        throw std::runtime_error(err);
    }
    Session & s = *sp;

    MonoClock clock;
    r.clock_kind = clock.kind();
    r.clock_origin_ns = 0;
    Trace trace(cfg.trace_path);
    if (!cfg.trace_path.empty() && !trace.open()) {
        throw std::runtime_error("cannot open trace file: " + cfg.trace_path);
    }

    const ClockStamp t_run0 = stamp_now(clock);
    trace.emit("run_start", t_run0,
               "\"scenario\":" + jstr(scenario) + ",\"model\":" + jstr(model.path()) +
               ",\"trigger\":" + jstr(cfg.trigger) + ",\"primitive\":" + jstr(cfg.primitive));

    const int64_t elapsed_before_request_ns = cfg.received_steady_ns == 0 ? 0 :
        cfg.episode_elapsed_ms * 1'000'000 + (steady_ns_now() - cfg.received_steady_ns);
    const int64_t request_start_ns = clock.now_ns() - elapsed_before_request_ns;
    r.request_start_ns = request_start_ns;
    int64_t run_deadline_ns = 0;
    bool has_run_deadline = make_deadline_ms(request_start_ns, cfg.deadline_ms, run_deadline_ns);

    const int64_t t_prefill0 = steady_ns_now();
    const ClockStamp pre0 = stamp_now(clock);
    if (!s.decode(r.prompt_ids, true, err)) throw std::runtime_error("prompt decode: " + err);
    const int64_t t_prefill1 = steady_ns_now();
    r.prefill_ms = ms_between(t_prefill0, t_prefill1);
    trace.emit("prompt_prefill", pre0,
               "\"n_tokens\":" + std::to_string(r.prompt_ids.size()) +
               ",\"ids\":" + jids(r.prompt_ids) +
               ",\"duration_ms\":" + std::to_string(r.prefill_ms));

    Detector detector(cfg.bind_clock_deadline);
    int call_index = 0;
    bool fired = false;
    int post_remaining = -1;
    int sampled = 0;
    int max_iter = cfg.max_steps * 4 + 32;
    const int64_t gen0 = steady_ns_now();
    int trigger_token_id = -1;

    if (cfg.capture_at_sampled == 0) {
        r.native_logits = s.copy_logits_last();
        if (r.native_logits.empty()) throw std::runtime_error("prefill logits unavailable");
        r.have_native_logits = true;
        r.logits_position_count = s.n_pos();
    }

    while (cfg.capture_at_sampled != 0 && sampled < cfg.max_steps && max_iter-- > 0) {
        if (s.n_pos() >= cfg.model.n_ctx) {
            r.invariant_error = "context full before sampling";
            r.invariants_ok = false;
            break;
        }
        const ClockStamp t_sample = stamp_now(clock);
        llama_token tok = s.sample(err);
        if (!err.empty()) throw std::runtime_error("sample: " + err);
        std::string piece = token_piece(model.vocab(), tok, err);
        if (!err.empty()) throw std::runtime_error("piece: " + err);

        const bool can_call = call_index < cfg.max_calls;
        Call call;
        const bool atomic_match = can_call && cfg.trigger == "atomic" &&
            match_atomic_token(tok, cfg.atomic, cfg.deadline_ms, cfg.width, call);
        // A configured atomic trigger can also be an end-of-generation token.
        const bool is_eog = !atomic_match && llama_vocab_is_eog(model.vocab(), tok);
        trace.emit("sample", t_sample,
                   "\"id\":" + std::to_string(tok) + ",\"piece\":" + jstr(piece) +
                   ",\"pos\":" + std::to_string(s.n_pos()) +
                   ",\"eog\":" + (is_eog ? "true" : "false"));
        if (is_eog) {
            r.eog = true;
            break;
        }
        if (trigger_token_id < 0 && sampled == cfg.at_step) trigger_token_id = tok;

        bool do_call = atomic_match;
        bool forced = false;
        ScanOutcome outcome;
        if (can_call && !do_call && cfg.trigger == "model") {
            outcome = detector.feed(piece);
            if (outcome.status == ScanStatus::Complete) {
                call = outcome.call;
                do_call = true;
                forced = false;
            } else if (outcome.status == ScanStatus::Malformed) {
                ++r.malformed_calls;
                trace.emit("detect_malformed", stamp_now(clock),
                           "\"error\":" + jstr(outcome.error) +
                           ",\"next_from\":" + std::to_string(outcome.next_from));
            }
        }
        if (can_call && !do_call && cfg.trigger == "fixed" && sampled == cfg.at_step) {
            call.kind = (cfg.primitive == "clock") ? PrimitiveKind::Clock : PrimitiveKind::Rand;
            call.deadline_ms = cfg.deadline_ms;
            call.width = cfg.width;
            call.text = "<forced-fixed>";
            call.begin = -1;
            call.end = -1;
            do_call = true;
            forced = true;
        }
        if (can_call && !do_call && cfg.trigger == "clock" && has_run_deadline) {
            if (remaining_ms(run_deadline_ns, clock.now_ns()) == 0) {
                call.kind = PrimitiveKind::Clock;
                call.deadline_ms = static_cast<int64_t>(cfg.deadline_ms);
                call.width = cfg.width;
                call.text = "<forced-clock>";
                call.begin = -1;
                call.end = -1;
                do_call = true;
                forced = true;
            }
        }

        if (do_call) {
            CallRecord rec;
            rec.index = call_index;
            rec.primitive = (call.kind == PrimitiveKind::Clock) ? "clock" : "rand";
            rec.call_text = call.text;
            rec.forced = forced;
            rec.scanned_observation = !forced && !atomic_match;
            rec.width = call.width;
            if (call.kind == PrimitiveKind::Clock) {
                rec.model_deadline_ms = (forced || atomic_match) ? -1 : call.deadline_ms;
                rec.bound_clock_deadline = cfg.bind_clock_deadline || atomic_match;
                if (rec.bound_clock_deadline) call.deadline_ms = cfg.deadline_ms;
            }
            rec.deadline_ms = call.deadline_ms;
            rec.trigger_step = sampled;
            rec.trigger_token_id = tok;
            rec.trigger_pos = s.n_pos();
            rec.observed = stamp_now(clock);
            rec.detect_ms = ms_between(t_sample.t_steady_ns, rec.observed.t_steady_ns);
            rec.dispatched = rec.observed;
            trace.emit("observation", rec.observed,
                       "\"call_index\":" + std::to_string(call_index) +
                       ",\"call\":" + jstr(call.text) +
                       ",\"forced\":" + (forced ? "true" : "false") +
                       ",\"scanned\":" + (rec.scanned_observation ? "true" : "false") +
                       ",\"detect_ms\":" + std::to_string(rec.detect_ms));

            if (cfg.stall_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(cfg.stall_ms));
            }
            rec.stall_end = stamp_now(clock);
            rec.dispatch_ms = ms_between(rec.observed.t_steady_ns, rec.dispatched.t_steady_ns);
            rec.stall_ms = ms_between(rec.dispatched.t_steady_ns, rec.stall_end.t_steady_ns);

            const int64_t tp0 = steady_ns_now();
            PrimitiveValue pv = compute_primitive(call, request_start_ns,
                                                  rec.stall_end.t_ns, cfg.seed, call_index,
                                                  cfg.inject_override, cfg.inject_value,
                                                  cfg.compact_result, atomic_match);
            const int64_t tp1 = steady_ns_now();
            rec.primitive_ms = ms_between(tp0, tp1);
            rec.primitive_done = stamp_now(clock);
            rec.value = pv.value;
            rec.payload = pv.payload;
            rec.rng_seed = pv.rng_seed;
            rec.rng_attempts = pv.attempts;
            rec.rng_rejects = pv.rejects;
            rec.draws = pv.draws;
            if (!pv.ok) {
                rec.error = pv.error;
                ++call_index;
                r.calls.push_back(rec);
                fired = true;
                // fall through: commit the sampled token alone
            } else {
                std::string terr;
                rec.payload_ids = tokenize_text(model.vocab(), pv.payload, false, false, terr);
                if (!terr.empty() || rec.payload_ids.empty()) {
                    rec.error = terr.empty() ? "payload tokenized empty" : terr;
                    ++call_index;
                    r.calls.push_back(rec);
                    fired = true;
                } else {
                    trace.emit("primitive", rec.primitive_done,
                               "\"call_index\":" + std::to_string(call_index) +
                               ",\"value\":" + std::to_string(pv.value) +
                               ",\"payload\":" + jstr(pv.payload) +
                               ",\"payload_ids\":" + jids(rec.payload_ids) +
                               ",\"rng_seed\":" + std::to_string(pv.rng_seed) +
                               ",\"attempts\":" + std::to_string(pv.attempts) +
                               ",\"rejects\":" + std::to_string(pv.rejects) +
                               ",\"draws\":" + jdraws(pv.draws));

                    if (cfg.display_only) {
                        rec.display_only = true;
                        rec.injected = false;
                        rec.injection_start = rec.injection_end = stamp_now(clock);
                        rec.end_to_end_ms = ms_between(rec.observed.t_steady_ns, rec.injection_end.t_steady_ns);
                        ++call_index;
                        r.calls.push_back(rec);
                        fired = true;
                        // commit sampled token alone
                        if (!s.decode({ tok }, true, err)) throw std::runtime_error("decode token: " + err);
                        TokenRec tr;
                        tr.pos = s.n_pos() - 1;
                        tr.id = tok;
                        tr.piece = piece;
                        tr.source = "sampled";
                        r.committed.push_back(tr);
                        ++sampled;
                        r.generated_text += piece;
                        trace.emit("commit_sampled", stamp_now(clock),
                                   "\"id\":" + std::to_string(tok) + ",\"pos\":" + std::to_string(tr.pos));
                        post_remaining = cfg.post_steps;
                        if (cfg.capture_at_sampled >= 0 && sampled == cfg.capture_at_sampled) {
                            r.have_native_logits = true;
                            r.logits_position_count = s.n_pos();
                            r.native_logits = s.copy_logits_last();
                        }
                    } else if (!capacity_ok(s.n_pos(), 1, (int) rec.payload_ids.size(), cfg.model.n_ctx)) {
                        rec.capacity_rejected = true;
                        rec.injected = false;
                        rec.error = "capacity_reject";
                        rec.injection_start = rec.injection_end = stamp_now(clock);
                        rec.end_to_end_ms = ms_between(rec.observed.t_steady_ns, rec.injection_end.t_steady_ns);
                        ++r.capacity_rejections;
                        ++call_index;
                        r.calls.push_back(rec);
                        fired = true;
                        trace.emit("capacity_reject", rec.observed,
                                   "\"call_index\":" + std::to_string(rec.index) +
                                   ",\"n_pos\":" + std::to_string(s.n_pos()) +
                                   ",\"pending\":1,\"n_injected\":" + std::to_string(rec.payload_ids.size()) +
                                   ",\"n_ctx\":" + std::to_string(cfg.model.n_ctx));
                        if (!s.decode({ tok }, true, err)) throw std::runtime_error("decode token: " + err);
                        TokenRec tr;
                        tr.pos = s.n_pos() - 1;
                        tr.id = tok;
                        tr.piece = piece;
                        tr.source = "sampled";
                        r.committed.push_back(tr);
                        ++sampled;
                        r.generated_text += piece;
                        post_remaining = cfg.post_steps;
                        if (cfg.capture_at_sampled >= 0 && sampled == cfg.capture_at_sampled) {
                            r.have_native_logits = true;
                            r.logits_position_count = s.n_pos();
                            r.native_logits = s.copy_logits_last();
                        }
                    } else {
                        // Co-batch the pending trigger token and the injected
                        // IDs in one decode, requesting logits at the last
                        // injected token only.
                        std::vector<llama_token> batch_ids;
                        batch_ids.reserve(1 + rec.payload_ids.size());
                        batch_ids.push_back(tok);
                        for (auto id : rec.payload_ids) batch_ids.push_back(id);

                        rec.injection_start = stamp_now(clock);
                        const int base = s.n_pos();
                        if (!s.decode(batch_ids, true, err)) throw std::runtime_error("co-batch decode: " + err);
                        rec.injection_end = stamp_now(clock);
                        rec.injection_ms = ms_between(rec.injection_start.t_steady_ns, rec.injection_end.t_steady_ns);
                        rec.end_to_end_ms = ms_between(rec.observed.t_steady_ns, rec.injection_end.t_steady_ns);
                        rec.injected = true;

                        for (size_t i = 0; i < rec.payload_ids.size(); ++i) s.accept(rec.payload_ids[i]);

                        TokenRec trt;
                        trt.pos = base;
                        trt.id = tok;
                        trt.piece = piece;
                        trt.source = "sampled";
                        r.committed.push_back(trt);
                        ++sampled;
                        r.generated_text += piece;

                        TokenRec tri;
                        tri.pos = base + 1;
                        tri.id = rec.payload_ids[0];
                        tri.piece = token_piece(model.vocab(), rec.payload_ids[0], err);
                        tri.source = "injected";
                        // store all payload token records; first piece via helper
                        r.committed.push_back(tri);
                        for (size_t i = 1; i < rec.payload_ids.size(); ++i) {
                            TokenRec x;
                            x.pos = base + 1 + (int) i;
                            x.id = rec.payload_ids[i];
                            x.piece = token_piece(model.vocab(), rec.payload_ids[i], err);
                            x.source = "injected";
                            r.committed.push_back(x);
                        }

                        // observation is registered but never scanned
                        detector.add_observation(pv.payload);
                        for (size_t i = 0; i < rec.payload_ids.size(); ++i) {
                            trace.emit("commit_injected", rec.injection_end,
                                       "\"id\":" + std::to_string(rec.payload_ids[i]) +
                                       ",\"pos\":" + std::to_string(base + 1 + (int) i) +
                                       ",\"payload_index\":" + std::to_string(i));
                        }
                        trace.emit("commit_sampled", rec.injection_end,
                                   "\"id\":" + std::to_string(tok) + ",\"pos\":" + std::to_string(base) +
                                   ",\"co_batched\":true");

                        r.injected += (int) rec.payload_ids.size();
                        ++call_index;
                        r.calls.push_back(rec);
                        fired = true;
                        r.have_native_logits = true;
                        r.logits_position_count = s.n_pos();
                        r.injection_ids = r.prompt_ids;
                        for (const auto & cc : r.committed) r.injection_ids.push_back(cc.id);
                        r.injection_gen_count = r.committed.size();
                        r.native_logits = s.copy_logits_last();
                        trace.emit("injection_done", rec.injection_end,
                                   "\"call_index\":" + std::to_string(rec.index) +
                                   ",\"injected\":" + std::to_string(rec.payload_ids.size()) +
                                   ",\"end_to_end_ms\":" + std::to_string(rec.end_to_end_ms));
                        if (call_index >= cfg.max_calls) {
                            post_remaining = cfg.post_steps;
                        }
                    }
                }
            }

            if (cfg.display_only || rec.capacity_rejected || !rec.injected) {
                // token already committed above where applicable
            }
            // For failed primitive/tokenization paths we still need to commit.
            if (!rec.injected && !rec.display_only && !rec.capacity_rejected && !rec.error.empty()) {
                if (!s.decode({ tok }, true, err)) throw std::runtime_error("decode token: " + err);
                TokenRec tr;
                tr.pos = s.n_pos() - 1;
                tr.id = tok;
                tr.piece = piece;
                tr.source = "sampled";
                r.committed.push_back(tr);
                ++sampled;
                r.generated_text += piece;
                post_remaining = cfg.post_steps;
            }
            // Native and display-only paths return to the loop and sample from
            // the new logits.
            if (cfg.post_steps == 0 && fired) break;
            continue;
        }

        // ordinary sampled token
        if (!s.decode({ tok }, true, err)) throw std::runtime_error("decode token: " + err);
        TokenRec tr;
        tr.pos = s.n_pos() - 1;
        tr.id = tok;
        tr.piece = piece;
        tr.source = "sampled";
        r.committed.push_back(tr);
        ++sampled;
        r.generated_text += piece;
        trace.emit("commit_sampled", stamp_now(clock),
                   "\"id\":" + std::to_string(tok) + ",\"pos\":" + std::to_string(tr.pos));

        if (post_remaining > 0) {
            --post_remaining;
            if (post_remaining == 0) break;
        }
        if (cfg.capture_at_sampled >= 0 && sampled == cfg.capture_at_sampled) {
            r.have_native_logits = true;
            r.logits_position_count = s.n_pos();
            r.native_logits = s.copy_logits_last();
            break;
        }
        if (fired && post_remaining == 0) break;
    }

    const int64_t gen1 = steady_ns_now();
    r.generate_ms = ms_between(gen0, gen1);
    r.steps = sampled;
    r.fired = fired;
    if ((cfg.trigger == "model" || cfg.trigger == "atomic") && !fired) r.no_call = true;

    // provenance / state invariants (before any reference pass clears the KV)
    if (s.n_pos() != (int) (r.prompt_ids.size() + r.committed.size())) {
        r.invariants_ok = false;
        r.invariant_error = "n_pos=" + std::to_string(s.n_pos()) + " committed=" + std::to_string(r.committed.size());
    }
    for (size_t i = 0; i < r.committed.size(); ++i) {
        if (r.committed[i].pos != (int) (r.prompt_ids.size() + i)) {
            r.invariants_ok = false;
            r.invariant_error = "non-contiguous provenance at " + std::to_string(i);
            break;
        }
    }
    int src_sampled = 0, src_injected = 0;
    for (const auto & c : r.committed) {
        if (c.source == "sampled") ++src_sampled;
        else if (c.source == "injected") ++src_injected;
    }
    r.sampled = src_sampled;
    if (src_injected != r.injected) {
        r.invariants_ok = false;
        r.invariant_error = "injected count mismatch";
    }
    if (r.invariants_ok) {
        std::string ierr;
        if (!s.memory_invariant(ierr)) {
            r.invariants_ok = false;
            r.invariant_error = "memory: " + ierr;
        }
    }
    r.canonical_ids = r.prompt_ids;
    for (const auto & c : r.committed) r.canonical_ids.push_back(c.id);
    for (const auto & c : r.committed) {
        if (c.source == "sampled" && fired) {
            // post ids only meaningful after the call; approximate by trailing samples
        }
    }
    if (fired) {
        size_t last_inj = std::string::npos;
        for (size_t i = 0; i < r.committed.size(); ++i) {
            if (r.committed[i].source == "injected") last_inj = i;
        }
        if (last_inj != std::string::npos) {
            for (size_t j = last_inj + 1; j < r.committed.size(); ++j) {
                if (r.committed[j].source == "sampled") {
                    r.post_ids.push_back(r.committed[j].id);
                    r.post_text += r.committed[j].piece;
                }
            }
        }
    }

    if (cfg.dump_ids) {
        std::string path = cfg.dump_ids_path.empty() ? (cfg.out_path + ".ids") : cfg.dump_ids_path;
        std::ostringstream os;
        for (auto id : r.canonical_ids) os << id << "\n";
        r.dump_ids_written = write_file(path, os.str());
    }

    // Reference forward passes on the same context after the native run.
    if (cfg.reference && r.have_native_logits && r.logits_position_count > 0) {
        const auto captured_end = r.canonical_ids.begin() + r.logits_position_count;
        const std::vector<llama_token> reference_ids(r.canonical_ids.begin(), captured_end);
        const std::vector<llama_token> gen_ids(r.canonical_ids.begin() + r.prompt_ids.size(), captured_end);

        s.clear_kv();
        const int64_t rf0 = steady_ns_now();
        if (!s.decode(reference_ids, true, err)) {
            r.invariant_error = "reference full decode: " + err;
            r.invariants_ok = false;
        } else {
            std::vector<float> full = s.copy_logits_last();
            const int64_t rf1 = steady_ns_now();
            r.ref_full_ms = ms_between(rf0, rf1);

            s.clear_kv();
            const int64_t rs0 = steady_ns_now();
            if (!s.decode(r.prompt_ids, true, err)) {
                r.invariant_error = "reference prompt decode: " + err;
                r.invariants_ok = false;
            } else {
                bool ok = true;
                for (auto id : gen_ids) {
                    if (!s.decode({ id }, true, err)) { ok = false; break; }
                }
                if (ok) {
                    std::vector<float> sep = s.copy_logits_last();
                    const int64_t rs1 = steady_ns_now();
                    r.ref_sep_ms = ms_between(rs0, rs1);
                    LogitsCmp cf = compare_logits(r.native_logits, full);
                    LogitsCmp cs = compare_logits(r.native_logits, sep);
                    r.full_max_abs = cf.max_abs;
                    r.full_mean_abs = cf.mean_abs;
                    r.full_cosine = cf.cosine;
                    r.full_argmax = cf.argmax_b;
                    r.native_argmax = cf.argmax_a;
                    r.full_argmax_match = cf.argmax_match;
                    r.full_top1_delta = cf.top1_delta;
                    r.sep_max_abs = cs.max_abs;
                    r.sep_mean_abs = cs.mean_abs;
                    r.sep_cosine = cs.cosine;
                    r.sep_argmax = cs.argmax_b;
                    r.sep_argmax_match = cs.argmax_match;
                    r.sep_top1_delta = cs.top1_delta;
                    r.have_comparison = true;
                } else {
                    r.invariant_error = "reference sequential decode: " + err;
                    r.invariants_ok = false;
                }
            }
        }
    }

    const ClockStamp t_end = stamp_now(clock);
    // Atomic sessions share the request-receipt boundary with scheduled runs.
    const int64_t total_start_ns = cfg.atomic.any() && cfg.received_steady_ns != 0
        ? cfg.received_steady_ns : t_run0.t_steady_ns;
    r.total_ms = ms_between(total_start_ns, t_end.t_steady_ns);
    trace.emit("run_end", t_end,
               "\"fired\":" + std::string(fired ? "true" : "false") +
               ",\"sampled\":" + std::to_string(r.sampled) +
               ",\"injected\":" + std::to_string(r.injected) +
               ",\"total_ms\":" + std::to_string(r.total_ms));
    return r;
}

// ---------------------------------------------------------------------------
// JSON serialization of a run
// ---------------------------------------------------------------------------
std::string call_json(const CallRecord & c) {
    std::ostringstream os;
    os << std::setprecision(12);
    os << "{"
       << "\"index\":" << c.index
       << ",\"primitive\":" << jstr(c.primitive)
       << ",\"call_text\":" << jstr(c.call_text)
       << ",\"value\":" << c.value
       << ",\"deadline_ms\":" << c.deadline_ms
       << ",\"model_deadline_ms\":" << (c.model_deadline_ms < 0 ? "null" : std::to_string(c.model_deadline_ms))
       << ",\"bound_clock_deadline\":" << (c.bound_clock_deadline ? "true" : "false")
       << ",\"width\":" << c.width
       << ",\"payload\":" << jstr(c.payload)
       << ",\"payload_ids\":" << jids(c.payload_ids)
       << ",\"forced\":" << (c.forced ? "true" : "false")
       << ",\"injected\":" << (c.injected ? "true" : "false")
       << ",\"capacity_rejected\":" << (c.capacity_rejected ? "true" : "false")
       << ",\"display_only\":" << (c.display_only ? "true" : "false")
       << ",\"scanned_observation\":" << (c.scanned_observation ? "true" : "false")
       << ",\"trigger_step\":" << c.trigger_step
       << ",\"trigger_token_id\":" << c.trigger_token_id
       << ",\"trigger_pos\":" << c.trigger_pos
       << ",\"detect_ms\":" << c.detect_ms
       << ",\"observed_ns\":" << c.observed.t_ns
       << ",\"dispatched_ns\":" << c.dispatched.t_ns
       << ",\"stall_end_ns\":" << c.stall_end.t_ns
       << ",\"primitive_done_ns\":" << c.primitive_done.t_ns
       << ",\"injection_start_ns\":" << c.injection_start.t_ns
       << ",\"injection_end_ns\":" << c.injection_end.t_ns
       << ",\"dispatch_ms\":" << c.dispatch_ms
       << ",\"stall_ms\":" << c.stall_ms
       << ",\"primitive_ms\":" << c.primitive_ms
       << ",\"injection_ms\":" << c.injection_ms
       << ",\"end_to_end_ms\":" << c.end_to_end_ms
       << ",\"rng_seed\":" << c.rng_seed
       << ",\"rng_attempts\":" << c.rng_attempts
       << ",\"rng_rejects\":" << c.rng_rejects
       << ",\"draws\":" << jdraws(c.draws)
       << ",\"error\":" << jstr(c.error)
       << "}";
    return os.str();
}

std::string run_json(const RunResult & r, const RunConfig & cfg) {
    std::ostringstream os;
    os << std::setprecision(12);
    os << "{\n\"schema\":\"rtp-run-v1\"\n";
    os << ",\"scenario\":" << jstr(r.scenario) << "\n";
    os << ",\"model\":" << jstr(r.model_path) << "\n";
    os << ",\"config\":{"
       << "\"trigger\":" << jstr(cfg.trigger)
       << ",\"primitive\":" << jstr(cfg.primitive)
       << ",\"at_step\":" << cfg.at_step
       << ",\"deadline_ms\":" << cfg.deadline_ms
       << ",\"bind_clock_deadline\":" << (cfg.bind_clock_deadline ? "true" : "false")
       << ",\"width\":" << cfg.width
       << ",\"seed\":" << cfg.seed
       << ",\"max_steps\":" << cfg.max_steps
       << ",\"post_steps\":" << cfg.post_steps
       << ",\"capture_at_sampled\":" << cfg.capture_at_sampled
       << ",\"display_only\":" << (cfg.display_only ? "true" : "false")
       << ",\"reference\":" << (cfg.reference ? "true" : "false")
       << ",\"stall_ms\":" << cfg.stall_ms
       << ",\"temperature\":" << cfg.temperature
       << ",\"n_ctx\":" << cfg.model.n_ctx
       << ",\"n_gpu_layers\":" << cfg.model.n_gpu_layers
       << ",\"lora\":" << jstr(cfg.model.lora_path)
       << "}\n";
    os << ",\"clock\":{\"kind\":" << jstr(r.clock_kind)
       << ",\"origin_ns\":" << r.clock_origin_ns
       << ",\"request_start_ns\":" << r.request_start_ns << "}\n";
    os << ",\"prompt\":{\"text\":" << jstr(r.prompt_text)
       << ",\"n_tokens\":" << r.prompt_ids.size()
       << ",\"ids\":" << jids(r.prompt_ids)
       << ",\"hash\":" << jstr(hex64(fnv1a(r.prompt_ids))) << "}\n";
    os << ",\"counts\":{\"sampled\":" << r.sampled
       << ",\"injected\":" << r.injected
       << ",\"committed\":" << r.committed.size()
       << ",\"calls\":" << r.calls.size()
       << ",\"capacity_rejections\":" << r.capacity_rejections
       << ",\"malformed_calls\":" << r.malformed_calls
       << ",\"steps\":" << r.steps << "}\n";
    os << ",\"flags\":{\"fired\":" << (r.fired ? "true" : "false")
       << ",\"eog\":" << (r.eog ? "true" : "false")
       << ",\"no_call\":" << (r.no_call ? "true" : "false") << "}\n";
    os << ",\"invariants\":{\"ok\":" << (r.invariants_ok ? "true" : "false")
       << ",\"error\":" << jstr(r.invariant_error) << "}\n";
    os << ",\"timings_ms\":{\"prefill\":" << r.prefill_ms
       << ",\"generate\":" << r.generate_ms
       << ",\"total\":" << r.total_ms
       << ",\"reference_full\":" << r.ref_full_ms
       << ",\"reference_sep\":" << r.ref_sep_ms << "}\n";
    os << ",\"committed\":[";
    for (size_t i = 0; i < r.committed.size(); ++i) {
        if (i) os << ",";
        os << "{\"pos\":" << r.committed[i].pos
           << ",\"id\":" << r.committed[i].id
           << ",\"src\":" << jstr(r.committed[i].source)
           << ",\"piece\":" << jstr(r.committed[i].piece) << "}";
    }
    os << "]\n";
    os << ",\"calls\":[";
    for (size_t i = 0; i < r.calls.size(); ++i) {
        if (i) os << ",";
        os << call_json(r.calls[i]);
    }
    os << "]\n";
    os << ",\"canonical_ids\":" << jids(r.canonical_ids) << "\n";
    os << ",\"generated_text\":" << jstr(r.generated_text) << "\n";
    os << ",\"post_text\":" << jstr(r.post_text) << "\n";
    os << ",\"prompt_hash\":" << jstr(hex64(fnv1a(r.prompt_ids))) << "\n";
    os << ",\"logits_comparison\":{"
       << "\"available\":" << (r.have_comparison ? "true" : "false")
       << ",\"native_argmax\":" << r.native_argmax
       << ",\"full_argmax\":" << r.full_argmax
       << ",\"full_argmax_match\":" << (r.full_argmax_match ? "true" : "false")
       << ",\"full_max_abs\":" << r.full_max_abs
       << ",\"full_mean_abs\":" << r.full_mean_abs
       << ",\"full_cosine\":" << r.full_cosine
       << ",\"full_top1_delta\":" << r.full_top1_delta
       << ",\"sep_argmax\":" << r.sep_argmax
       << ",\"sep_argmax_match\":" << (r.sep_argmax_match ? "true" : "false")
       << ",\"sep_max_abs\":" << r.sep_max_abs
       << ",\"sep_mean_abs\":" << r.sep_mean_abs
       << ",\"sep_cosine\":" << r.sep_cosine
       << ",\"sep_top1_delta\":" << r.sep_top1_delta
       << "}\n";
    if (cfg.capture_at_sampled >= 0 && r.have_native_logits) {
        const auto top = topk_ids(r.native_logits, 5);
        os << ",\"captured_logits\":[";
        for (size_t i = 0; i < top.size(); ++i) {
            if (i) os << ",";
            os << "{\"id\":" << top[i] << ",\"logit\":" << r.native_logits[top[i]] << "}";
        }
        os << "]\n";
    }
    os << ",\"dump_ids_written\":" << (r.dump_ids_written ? "true" : "false") << "\n";
    os << "}\n";
    return os.str();
}

// ---------------------------------------------------------------------------
// CLI parsing helpers
// ---------------------------------------------------------------------------
struct Args {
    std::vector<std::string> argv;
    size_t i = 0;
    bool has() const { return i < argv.size(); }
    std::string next() { return argv[i++]; }
};

bool parse_i64(const std::string & s, int64_t & v) {
    char * end = nullptr;
    errno = 0;
    long long x = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    v = x;
    return true;
}
bool parse_u64(const std::string & s, uint64_t & v) {
    char * end = nullptr;
    errno = 0;
    unsigned long long x = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    v = x;
    return true;
}
bool parse_f(const std::string & s, float & v) {
    char * end = nullptr;
    errno = 0;
    float x = std::strtof(s.c_str(), &end);
    if (errno != 0 || end == s.c_str() || *end != '\0' || !std::isfinite(x)) return false;
    v = x;
    return true;
}

bool parse_common(Args & a, RunConfig & c, std::string & err) {
    const std::string k = a.next();
    auto need = [&](std::string & out) {
        if (!a.has()) { err = "missing value for " + k; return false; }
        out = a.next();
        return true;
    };
    if (k == "--model") return need(c.model.path);
    if (k == "--lora") return need(c.model.lora_path);
    if (k == "--bind-clock-deadline") { c.bind_clock_deadline = true; return true; }
    if (k == "--compact-result") { c.compact_result = true; return true; }
    if (k == "--max-calls") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 1 || v > 16) { err = "bad " + k; return false; }
        c.max_calls = (int) v; return true;
    }
    if (k == "--atomic-clock-id") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 0) { err = "bad " + k; return false; }
        c.atomic.clock_id = (int32_t) v; return true;
    }
    if (k == "--atomic-rand-id") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 0) { err = "bad " + k; return false; }
        c.atomic.rand_id = (int32_t) v; return true;
    }
    if (k == "--atomic-rand3-id") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 0) { err = "bad " + k; return false; }
        c.atomic.rand3_id = (int32_t) v; return true;
    }
    if (k == "--atomic-rand4-id") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 0) { err = "bad " + k; return false; }
        c.atomic.rand4_id = (int32_t) v; return true;
    }
    if (k == "--atomic-rand5-id") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 0) { err = "bad " + k; return false; }
        c.atomic.rand5_id = (int32_t) v; return true;
    }
    if (k == "--backend-dir") return need(c.model.backend_dir);
    if (k == "--ngl" || k == "--n-gpu-layers") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v)) { err = "bad " + k; return false; }
        c.model.n_gpu_layers = (int) v; return true;
    }
    if (k == "--ctx" || k == "--n-ctx") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 1) { err = "bad " + k; return false; }
        c.model.n_ctx = (int) v; return true;
    }
    if (k == "--threads") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v)) { err = "bad " + k; return false; }
        c.model.n_threads = (int) v; return true;
    }
    if (k == "--system") return need(c.system);
    if (k == "--user") return need(c.user);
    if (k == "--prompt") return need(c.raw_prompt);
    if (k == "--prompt-file") return need(c.prompt_file);
    if (k == "--trigger") return need(c.trigger);
    if (k == "--primitive") return need(c.primitive);
    if (k == "--at-step") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 0) { err = "bad " + k; return false; }
        c.at_step = (int) v; return true;
    }
    if (k == "--deadline-ms") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 0) { err = "bad " + k; return false; }
        c.deadline_ms = v; return true;
    }
    if (k == "--width") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 3 || v > 5) { err = "bad " + k; return false; }
        c.width = (uint32_t) v; return true;
    }
    if (k == "--seed") {
        uint64_t v; std::string s; if (!need(s) || !parse_u64(s, v)) { err = "bad " + k; return false; }
        c.seed = v; return true;
    }
    if (k == "--max-steps") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 1) { err = "bad " + k; return false; }
        c.max_steps = (int) v; return true;
    }
    if (k == "--post-steps") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 0) { err = "bad " + k; return false; }
        c.post_steps = (int) v; return true;
    }
    if (k == "--capture-at-sampled") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 0) { err = "bad " + k; return false; }
        c.capture_at_sampled = (int) v; return true;
    }
    if (k == "--display-only") { c.display_only = true; return true; }
    if (k == "--reference") { c.reference = true; return true; }
    if (k == "--dump-ids") {
        c.dump_ids = true;
        if (a.has() && a.argv[a.i].rfind("--", 0) != 0) c.dump_ids_path = a.next();
        return true;
    }
    if (k == "--trace") return need(c.trace_path);
    if (k == "--out") return need(c.out_path);
    if (k == "--stall-ms") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v) || v < 0) { err = "bad " + k; return false; }
        c.stall_ms = (int) v; return true;
    }
    if (k == "--inject-value") {
        int64_t v; std::string s; if (!need(s) || !parse_i64(s, v)) { err = "bad " + k; return false; }
        c.inject_override = true; c.inject_value = v; return true;
    }
    if (k == "--temperature") {
        float v; std::string s; if (!need(s) || !parse_f(s, v)) { err = "bad " + k; return false; }
        c.temperature = v; return true;
    }
    if (k == "--top-p") {
        float v; std::string s; if (!need(s) || !parse_f(s, v)) { err = "bad " + k; return false; }
        c.top_p = v; return true;
    }
    if (k == "--sampler-seed") {
        uint64_t v; std::string s; if (!need(s) || !parse_u64(s, v)) { err = "bad " + k; return false; }
        c.sampler_seed = (uint32_t) v; return true;
    }
    err = "unknown option " + k;
    return false;
}

void print_usage() {
    std::printf(
        "rtp_cli <command> [options]\n"
        ""
        "  rng-hist   --width 3|4|5 --draws N [--seed S] [--out FILE]\n"
        "  run        --model M [--lora A] [--bind-clock-deadline] [--trigger fixed|clock|model|none] ...\n"
        "  session    --model M [--n-ctx N] ... (local TSV requests on stdin)\n"
        "  modeltest  --model M [--out FILE]\n"
        "  behavior   --model M [--out FILE]\n"
        "  optional   --model M [--trials N] [--trace-dir DIR] [--out FILE]\n"
        "");
}

// ---------------------------------------------------------------------------
// command: rng-hist
// ---------------------------------------------------------------------------
int cmd_rng_hist(Args & a) {
    uint32_t width = 4;
    int draws = 20000;
    uint64_t seed = 1;
    std::string out;
    while (a.has()) {
        const std::string k = a.next();
        if (k == "--width") { int64_t v; if (!a.has() || !parse_i64(a.next(), v) || v < 2) { std::fprintf(stderr, "bad width\n"); return 2; } width = (uint32_t) v; }
        else if (k == "--draws") { int64_t v; if (!a.has() || !parse_i64(a.next(), v) || v < 1) { std::fprintf(stderr, "bad draws\n"); return 2; } draws = (int) v; }
        else if (k == "--seed") { if (!a.has() || !parse_u64(a.next(), seed)) { std::fprintf(stderr, "bad seed\n"); return 2; } }
        else if (k == "--out") { if (!a.has()) return 2; out = a.next(); }
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    UniformStream rng(seed, width);
    std::vector<uint64_t> counts(width, 0);
    for (int i = 0; i < draws; ++i) ++counts[rng.draw()];
    const double expected = (double) draws / width;
    double x2 = 0;
    for (auto c : counts) { const double d = (double) c - expected; x2 += d * d / expected; }
    // top-level summary to stdout
    std::ostringstream os;
    os << std::setprecision(12);
    os << "{\n\"schema\":\"rtp-rng-hist-v1\"\n"
       << ",\"width\":" << width << "\n"
       << ",\"draws\":" << draws << "\n"
       << ",\"seed\":" << seed << "\n"
       << ",\"attempts\":" << rng.attempts() << "\n"
       << ",\"rejects\":" << rng.rejects() << "\n"
       << ",\"counts\":[";
    for (uint32_t i = 0; i < width; ++i) { if (i) os << ","; os << counts[i]; }
    os << "]\n,\"expected\":" << expected << "\n,\"chi_square\":" << x2 << "\n"
       << ",\"max_abs_deviation\":" << [&]{ double m=0; for(auto c:counts) m=std::max(m,std::fabs((double)c-expected)); return m; }() << "\n"
       << ",\"draw_log\":" << jdraws(rng.log()) << "\n}\n";
    std::printf("%s", os.str().c_str());
    if (!out.empty()) write_file(out, os.str());
    return 0;
}

const char * g_pilot_system =
    "You are a deterministic text generator used for a runtime measurement. "
    "Continue with short, plain English sentences. Do not use lists or markdown.";
const char * g_pilot_user =
    "Write a calm paragraph about measuring time in a small workshop, then stop.";

std::string g_behavior_system =
    "You are testing a runtime primitive. The runtime returns a value inside "
    "<rt-result .../>. Use the returned value in your next sentence.";

std::string behavior_user_text(const std::string & call) {
    return "You asked the runtime for a value by writing exactly:\n" + call +
           "\nThe runtime appended a result. State the returned value in one short sentence.";
}

std::string optional_user_text(const std::string & primitive) {
    if (primitive == "clock") {
        return
            "You can call a runtime clock. To do so, emit exactly this tag and nothing else on that line:\n"
            "<rt-call name=\"clock\" deadline_ms=\"400\"/>\n"
            "The runtime will reply with a line like <rt-result name=\"clock\" value=\"123\"/>. "
            "Then report the remaining milliseconds in one short sentence.\n"
            "Question: ask the runtime for the remaining time, then report the number.";
    }
    return
        "You can call a runtime random source. To do so, emit exactly this tag and nothing else on that line:\n"
        "<rt-call name=\"rand\" width=\"4\"/>\n"
        "The runtime will reply with a line like <rt-result name=\"rand\" value=\"2\"/>. "
        "Then report the random digit in one short sentence.\n"
        "Question: ask the runtime for one random digit, then report it.";
}

// ---------------------------------------------------------------------------
// command: run
// ---------------------------------------------------------------------------
int cmd_run(Args & a) {
    RunConfig c;
    std::string err;
    while (a.has()) {
        if (!parse_common(a, c, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            print_usage();
            return 2;
        }
    }
    if (c.model.path.empty()) { std::fprintf(stderr, "--model required\n"); return 2; }
    if (c.model.n_ctx > 8192) { std::fprintf(stderr, "refusing n_ctx > 8192\n"); return 2; }
    std::string lerr;
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fprintf(stderr, "%s", text);
    }, nullptr);
    llama_backend_init();
    Model model;
    if (!model.load(c.model, lerr)) { std::fprintf(stderr, "%s\n", lerr.c_str()); return 1; }
    if (c.out_path.empty()) c.out_path = "run.json";
    try {
        RunResult r = run_native(model, c, "native");
        const std::string js = run_json(r, c);
        write_file(c.out_path, js);
        std::printf("%s", js.c_str());
        std::fprintf(stderr, "\n[rtp] out=%s fired=%d sampled=%d injected=%d invariants=%s\n",
                     c.out_path.c_str(), (int) r.fired, r.sampled, r.injected,
                     r.invariants_ok ? "ok" : r.invariant_error.c_str());
        return r.invariants_ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

std::string run_session_replay(Model & model, const RunConfig & c, const std::string & observation);
std::string run_session_scheduled(Model & model, const RunConfig & c, const std::string & primitive);

// The local evaluation driver writes one tab-separated request per line.
// Fields are case ID, prompt file, trigger mode, RNG seed, deadline, stall,
// elapsed episode time at submission, and an optional trace path.
// Replay and scheduled requests end with the observation text or primitive descriptor, respectively.
int cmd_session(Args & a) {
    RunConfig base;
    std::string err;
    while (a.has()) {
        if (!parse_common(a, base, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
    }
    if (base.model.path.empty() || base.model.n_ctx <= 0 || base.model.n_ctx > 8192) {
        std::fprintf(stderr, "session requires a model and a context in 1..8192\n");
        return 2;
    }

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fprintf(stderr, "%s", text);
    }, nullptr);
    llama_backend_init();
    Model model;
    if (!model.load(base.model, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::puts("{\"ready\":true}");
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        const int64_t received = steady_ns_now();
        std::vector<std::string> fields;
        std::istringstream input(line);
        for (std::string field; std::getline(input, field, '\t'); ) fields.push_back(field);
        const std::string id = fields.empty() ? "" : fields[0];
        auto emit_error = [&](const std::string & message) {
            std::printf("{\"id\":%s,\"error\":%s}\n", jstr(id).c_str(), jstr(message).c_str());
            std::fflush(stdout);
        };
        RunConfig c = base;
        int64_t stall = 0;
        const bool normal = fields.size() == 8 && (fields[2] == "model" || fields[2] == "atomic" || fields[2] == "none");
        const bool atomic_sham = fields.size() == 9 && fields[2] == "atomic-sham";
        const bool replay = fields.size() == 9 && fields[2] == "replay" &&
                !fields[8].empty() && fields[8].size() <= kMaxCallBytes;
        const bool scheduled = fields.size() == 9 && fields[2] == "scheduled" &&
                (fields[8] == "clock" || fields[8] == "rand:3" || fields[8] == "rand:4" || fields[8] == "rand:5");
        int64_t sham_override = 0;
        if ((!normal && !atomic_sham && !replay && !scheduled) ||
                (atomic_sham && !parse_i64(fields[8], sham_override)) ||
                !parse_u64(fields[3], c.seed) ||
                !parse_i64(fields[4], c.deadline_ms) || c.deadline_ms < 0 || c.deadline_ms > 3'600'000 ||
                !parse_i64(fields[5], stall) || stall < 0 || stall > 60'000 ||
                !parse_i64(fields[6], c.episode_elapsed_ms) ||
                c.episode_elapsed_ms < 0 || c.episode_elapsed_ms > 3'600'000) {
            emit_error("invalid local session request");
            continue;
        }
        c.prompt_file = fields[1];
        c.trigger = atomic_sham ? "atomic" : fields[2];
        if (atomic_sham) {
            c.inject_override = true;
            c.inject_value = sham_override;
        }
        c.stall_ms = static_cast<int>(stall);
        c.received_steady_ns = received;
        c.trace_path = fields[7] == "-" ? "" : fields[7];

        try {
            std::string json;
            if (replay) json = run_session_replay(model, c, fields[8]);
            else if (scheduled) json = run_session_scheduled(model, c, fields[8]);
            else json = run_json(run_native(model, c, "local_evaluation"), c);
            json.erase(std::remove(json.begin(), json.end(), '\n'), json.end());
            std::printf("{\"id\":%s,\"result\":%s}\n", jstr(id).c_str(), json.c_str());
            std::fflush(stdout);
        } catch (const std::exception & e) {
            emit_error(e.what());
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// model-level commands
// ---------------------------------------------------------------------------
struct InjRun {
    std::vector<llama_token> prompt_ids;
    std::vector<llama_token> payload_ids;
    std::vector<llama_token> post_ids;
    std::string post_text;
    std::vector<float> post_logits;
    double prefill_ms = 0;
    double inject_ms = 0;
    double post_ms = 0;
    double total_ms = 0;
    std::string error;
};

InjRun run_prefilled_injection(Model & model, int n_ctx, const std::vector<llama_token> & prompt_ids,
                               const std::string & payload, int post_steps) {
    InjRun out;
    out.prompt_ids = prompt_ids;
    std::string err;
    std::unique_ptr<Session> sp;
    if (!model.make_session(n_ctx, sp, err)) { out.error = err; return out; }
    Session & s = *sp;
    const int64_t t0 = steady_ns_now();
    if (!s.decode(prompt_ids, true, err)) { out.error = "prompt: " + err; return out; }
    const int64_t t1 = steady_ns_now();
    out.prefill_ms = ms_between(t0, t1);
    out.payload_ids = tokenize_text(model.vocab(), payload, false, false, err);
    if (!err.empty() || out.payload_ids.empty()) { out.error = "payload tokenize: " + err; return out; }
    if (prompt_ids.size() + out.payload_ids.size() + static_cast<size_t>(post_steps) > static_cast<size_t>(s.n_ctx())) {
        out.error = "replay exceeds context capacity";
        return out;
    }
    const int64_t t2 = steady_ns_now();
    if (!s.decode(out.payload_ids, true, err)) { out.error = "inject: " + err; return out; }
    const int64_t t3 = steady_ns_now();
    out.inject_ms = ms_between(t2, t3);
    out.post_logits = s.copy_logits_last();
    for (int i = 0; i < post_steps; ++i) {
        llama_token tok = s.sample(err);
        if (!err.empty()) { out.error = "sample: " + err; break; }
        if (llama_vocab_is_eog(model.vocab(), tok)) break;
        std::string piece = token_piece(model.vocab(), tok, err);
        if (!err.empty()) { out.error = "piece: " + err; break; }
        out.post_ids.push_back(tok);
        out.post_text += piece;
        if (!s.decode({ tok }, true, err)) { out.error = "decode post: " + err; break; }
    }
    const int64_t t4 = steady_ns_now();
    out.post_ms = ms_between(t3, t4);
    out.total_ms = ms_between(t0, t4);
    return out;
}

std::string run_session_replay(Model & model, const RunConfig & c, const std::string & observation) {
    std::string prompt, err;
    if (!build_prompt(model, c, prompt, err)) throw std::runtime_error(err);
    const auto ids = tokenize_text(model.vocab(), prompt, true, true, err);
    if (!err.empty() || ids.empty()) throw std::runtime_error("could not tokenize replay prefix: " + err);
    const auto run = run_prefilled_injection(model, c.model.n_ctx, ids, observation, c.post_steps);
    if (!run.error.empty()) throw std::runtime_error(run.error);
    std::ostringstream json;
    json << "{\"invariants\":{\"ok\":true},\"prompt_ids\":" << jids(run.prompt_ids)
         << ",\"payload_ids\":" << jids(run.payload_ids)
         << ",\"post_ids\":" << jids(run.post_ids)
         << ",\"post_text\":" << jstr(run.post_text)
         << ",\"observation\":" << jstr(observation)
         << ",\"model\":" << jstr(c.model.path)
         << ",\"lora\":" << jstr(c.model.lora_path) << "}";
    return json.str();
}

std::string run_session_scheduled(Model & model, const RunConfig & c, const std::string & primitive) {
    std::string prompt, err;
    if (!build_prompt(model, c, prompt, err)) throw std::runtime_error(err);
    const auto prefix = tokenize_text(model.vocab(), prompt, true, true, err);
    if (!err.empty() || prefix.empty()) throw std::runtime_error("could not tokenize scheduled prefix: " + err);
    std::unique_ptr<Session> session;
    if (!model.sample_config(c.temperature, c.top_p, c.sampler_seed, session, err, c.model.n_ctx) ||
            !session->decode(prefix, true, err) || !session->logits_last())
        throw std::runtime_error("scheduled prefill: " + err);
    Call call;
    std::string marker;
    std::vector<llama_token> call_ids;
    bool atomic = false;
    if (primitive == "clock") {
        call.kind = PrimitiveKind::Clock;
        call.deadline_ms = c.deadline_ms;
        if (c.atomic.clock_id >= 0) {
            atomic = true;
            call_ids = { (llama_token) c.atomic.clock_id };
            marker = "<atomic:clock:" + std::to_string(c.atomic.clock_id) + ">";
        } else {
            marker = "<rt-call name=\"clock\" deadline_ms=\"" + std::to_string(c.deadline_ms) + "\"/>";
            call_ids = tokenize_text(model.vocab(), marker, false, false, err);
        }
    } else {
        call.kind = PrimitiveKind::Rand;
        call.width = static_cast<uint32_t>(primitive.back() - '0');
        int32_t aid = -1;
        if (call.width == 3 && c.atomic.rand3_id >= 0) aid = c.atomic.rand3_id;
        else if (call.width == 4 && c.atomic.rand4_id >= 0) aid = c.atomic.rand4_id;
        else if (call.width == 5 && c.atomic.rand5_id >= 0) aid = c.atomic.rand5_id;
        else if (c.atomic.rand_id >= 0) aid = c.atomic.rand_id;
        if (aid >= 0) {
            atomic = true;
            call_ids = { (llama_token) aid };
            marker = "<atomic:rand" + std::to_string(call.width) + ":" + std::to_string(aid) + ">";
        } else {
            marker = "<rt-call name=\"rand\" width=\"" + std::to_string(call.width) + "\"/>";
            call_ids = tokenize_text(model.vocab(), marker, false, false, err);
        }
    }
    if (!err.empty() || call_ids.empty()) throw std::runtime_error("scheduled marker: " + err);
    const auto request_start = c.received_steady_ns - c.episode_elapsed_ms * 1'000'000;
    const auto observed = steady_ns_now();
    const auto value = compute_primitive(call, request_start, observed, c.seed, 0, false, 0,
                                         c.compact_result, atomic);
    if (!value.ok) throw std::runtime_error(value.error);
    const auto observation = tokenize_text(model.vocab(), value.payload, false, false, err);
    if (!err.empty() || observation.empty()) throw std::runtime_error("scheduled observation: " + err);
    if (!capacity_ok(session->n_pos(), static_cast<int>(call_ids.size()),
                     static_cast<int>(observation.size()) + c.post_steps, session->n_ctx()))
        throw std::runtime_error("scheduled injection exceeds context");
    auto batch = call_ids;
    batch.insert(batch.end(), observation.begin(), observation.end());
    if (!session->decode(batch, true, err)) throw std::runtime_error("scheduled injection: " + err);
    for (const auto token : batch) session->accept(token);
    std::string text;
    std::vector<llama_token> post_ids;
    for (int i = 0; i < c.post_steps; ++i) {
        const auto token = session->sample(err);
        if (!err.empty()) throw std::runtime_error(err);
        if (llama_vocab_is_eog(model.vocab(), token)) break;
        text += token_piece(model.vocab(), token, err);
        if (!err.empty() || !session->decode({token}, true, err)) throw std::runtime_error(err);
        post_ids.push_back(token);
    }
    if (!session->logits_last() || !session->memory_invariant(err) ||
            session->n_pos() != static_cast<int>(prefix.size() + batch.size() + post_ids.size()))
        throw std::runtime_error("scheduled cache: " + err);
    std::ostringstream json;
    json << "{\"invariants\":{\"ok\":true},\"prompt_ids\":" << jids(prefix)
         << ",\"call_ids\":" << jids(call_ids) << ",\"payload_ids\":" << jids(observation)
         << ",\"post_ids\":" << jids(post_ids) << ",\"post_text\":" << jstr(text)
         << ",\"primitive\":" << jstr(primitive) << ",\"value\":" << value.value
         << ",\"payload\":" << jstr(value.payload) << ",\"call_text\":" << jstr(marker)
         << ",\"request_start_ns\":" << request_start << ",\"observed_steady_ns\":" << observed
         << ",\"total_ms\":" << ms_between(c.received_steady_ns, steady_ns_now()) << '}';
    return json.str();
}

int cmd_modeltest(Args & a) {
    RunConfig base;
    std::string err;
    while (a.has()) {
        if (!parse_common(a, base, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
    }
    if (base.model.path.empty()) { std::fprintf(stderr, "--model required\n"); return 2; }
    if (base.out_path.empty()) base.out_path = "modeltest.json";
    if (base.model.n_ctx > 2048) base.model.n_ctx = 2048;

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fprintf(stderr, "%s", text);
    }, nullptr);
    llama_backend_init();
    Model model;
    if (!model.load(base.model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }

    const int K = 4;
    const uint32_t width = 4;
    RunConfig c = base;
    c.system = g_pilot_system;
    c.user = g_pilot_user;
    c.max_steps = K + 4;
    c.at_step = K;
    c.primitive = "rand";
    c.width = width;
    c.seed = 777;
    c.post_steps = 0;
    c.reference = false;
    c.stall_ms = 0;
    c.trace_path.clear();

    try {
        RunConfig cb = c;
        cb.trigger = "none";
        cb.capture_at_sampled = K + 1;
        cb.max_steps = K + 2;
        RunResult baseline = run_native(model, cb, "control_baseline");

        RunConfig cd = c;
        cd.trigger = "fixed";
        cd.display_only = true;
        cd.capture_at_sampled = K + 1;
        cd.max_steps = K + 2;
        RunResult display = run_native(model, cd, "control_display_only");

        RunConfig cn = c;
        cn.trigger = "fixed";
        cn.reference = true;
        RunResult native = run_native(model, cn, "native_injection");

        RunConfig cr = c;
        cr.trigger = "fixed";
        RunResult repeat = run_native(model, cr, "native_repeat");

        RunConfig cs = c;
        cs.trigger = "fixed";
        cs.seed = 778;
        RunResult other_seed = run_native(model, cs, "native_other_seed");

        // Capacity failure: context just large enough for prompt+prefix+trigger
        // but not for the injected payload.
        const int prompt_len = (int) native.prompt_ids.size();
        RunConfig cc = c;
        cc.model.n_ctx = prompt_len + K + 2;
        cc.trigger = "fixed";
        cc.max_steps = K + 1;
        RunResult capacity = run_native(model, cc, "capacity_reject");

        LogitsCmp disp_cmp = compare_logits(baseline.native_logits, display.native_logits);
        const bool display_equal = disp_cmp.argmax_match && disp_cmp.max_abs <= 1e-6;
        const bool repeat_equal = repeat.calls.size() == native.calls.size() &&
            !native.calls.empty() && !repeat.calls.empty() &&
            repeat.calls[0].value == native.calls[0].value &&
            repeat.calls[0].draws.size() == native.calls[0].draws.size();
        const bool capacity_ok_test = capacity.capacity_rejections >= 1 && capacity.injected == 0 &&
            capacity.invariants_ok;
        const bool technical_ok = display_equal && native.have_comparison &&
            native.sep_argmax_match && capacity_ok_test && native.invariants_ok &&
            display.invariants_ok && repeat_equal;

        std::ostringstream os;
        os << std::setprecision(12);
        os << "{\n\"schema\":\"rtp-modeltest-v1\"\n";
        os << ",\"model\":" << jstr(base.model.path) << "\n";
        os << ",\"model_n_ctx\":" << base.model.n_ctx << "\n";
        os << ",\"prompt_n_tokens\":" << native.prompt_ids.size() << "\n";
        os << ",\"at_step\":" << K << ",\"width\":" << width << ",\"seed\":" << c.seed << "\n";
        os << ",\"baseline\":{\"sampled\":" << baseline.sampled << ",\"injected\":" << baseline.injected
           << ",\"have_logits\":" << (baseline.have_native_logits ? "true" : "false")
           << ",\"invariants\":" << (baseline.invariants_ok ? "true" : "false") << "}\n";
        os << ",\"display_only\":{\"sampled\":" << display.sampled << ",\"injected\":" << display.injected
           << ",\"max_abs_vs_baseline\":" << disp_cmp.max_abs
           << ",\"mean_abs_vs_baseline\":" << disp_cmp.mean_abs
           << ",\"argmax_baseline\":" << disp_cmp.argmax_a
           << ",\"argmax_display\":" << disp_cmp.argmax_b
           << ",\"argmax_match\":" << (disp_cmp.argmax_match ? "true" : "false")
           << ",\"equal_within_1e-6\":" << (display_equal ? "true" : "false") << "}\n";
        os << ",\"native\":{\"sampled\":" << native.sampled << ",\"injected\":" << native.injected
           << ",\"value\":" << (native.calls.empty() ? -1 : native.calls[0].value)
           << ",\"payload\":" << jstr(native.calls.empty() ? "" : native.calls[0].payload)
           << ",\"payload_tokens\":" << (native.calls.empty() ? 0 : (int) native.calls[0].payload_ids.size())
           << ",\"invariants\":" << (native.invariants_ok ? "true" : "false")
           << ",\"invariant_error\":" << jstr(native.invariant_error) << "}\n";
        os << ",\"logits\":{"
           << "\"full_max_abs\":" << native.full_max_abs
           << ",\"full_mean_abs\":" << native.full_mean_abs
           << ",\"full_cosine\":" << native.full_cosine
           << ",\"native_argmax\":" << native.native_argmax
           << ",\"full_argmax\":" << native.full_argmax
           << ",\"full_argmax_match\":" << (native.full_argmax_match ? "true" : "false")
           << ",\"sep_max_abs\":" << native.sep_max_abs
           << ",\"sep_mean_abs\":" << native.sep_mean_abs
           << ",\"sep_cosine\":" << native.sep_cosine
           << ",\"sep_argmax\":" << native.sep_argmax
           << ",\"sep_argmax_match\":" << (native.sep_argmax_match ? "true" : "false")
           << ",\"ref_full_ms\":" << native.ref_full_ms
           << ",\"ref_sep_ms\":" << native.ref_sep_ms << "}\n";
        os << ",\"repeatability\":{\"same_value\":" << (repeat_equal ? "true" : "false")
           << ",\"native_value\":" << (native.calls.empty() ? -1 : native.calls[0].value)
           << ",\"repeat_value\":" << (repeat.calls.empty() ? -1 : repeat.calls[0].value)
           << ",\"other_seed_value\":" << (other_seed.calls.empty() ? -1 : other_seed.calls[0].value) << "}\n";
        os << ",\"capacity\":{\"n_ctx\":" << cc.model.n_ctx
           << ",\"capacity_rejections\":" << capacity.capacity_rejections
           << ",\"injected\":" << capacity.injected
           << ",\"invariants\":" << (capacity.invariants_ok ? "true" : "false")
           << ",\"error\":" << jstr(capacity.invariant_error) << "}\n";
        os << ",\"technical_pass\":" << (technical_ok ? "true" : "false") << "\n";
        os << ",\"technical_pass_requires\":\"display logits equal baseline (<=1e-6 and argmax), "
              "co-batch vs separate-step argmax match, capacity rejection, provenance/memory invariants, "
              "same RNG seed reproduces the draw\"\n";
        os << "}\n";
        write_file(base.out_path, os.str());
        std::printf("%s", os.str().c_str());
        return technical_ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

int cmd_behavior(Args & a) {
    RunConfig base;
    std::string err;
    while (a.has()) {
        if (!parse_common(a, base, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    }
    if (base.model.path.empty()) { std::fprintf(stderr, "--model required\n"); return 2; }
    if (base.out_path.empty()) base.out_path = "behavior.json";
    if (base.model.n_ctx < 512) base.model.n_ctx = 512;

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fprintf(stderr, "%s", text);
    }, nullptr);
    llama_backend_init();
    Model model;
    if (!model.load(base.model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }

    struct Cond { const char * name; const char * call; std::vector<int64_t> values; };
    std::vector<Cond> conds = {
        { "rand4", "<rt-call name=\"rand\" width=\"4\"/>", { 0, 2 } },
        { "clock", "<rt-call name=\"clock\" deadline_ms=\"400\"/>", { 0, 120000 } },
    };

    std::ostringstream os;
    os << std::setprecision(12);
    os << "{\n\"schema\":\"rtp-behavior-v1\"\n";
    os << ",\"model\":" << jstr(base.model.path) << "\n";
    os << ",\"note\":\"assistant prefix ends with the literal call; only the injected result differs\"\n";
    os << ",\"conditions\":[";
    bool first_c = true;
    int distinct = 0;
    for (const auto & cond : conds) {
        std::string chat = apply_chat_template(model, g_behavior_system,
                                               behavior_user_text(cond.call), true, err);
        if (!err.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::string prompt = chat + cond.call;
        std::vector<llama_token> prompt_ids = tokenize_text(model.vocab(), prompt, true, true, err);
        if (!err.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }

        std::vector<InjRun> runs;
        for (int64_t v : cond.values) {
            std::string payload = (std::string(cond.name) == "clock")
                ? format_clock_result(v) : format_rand_result((uint32_t) v);
            runs.push_back(run_prefilled_injection(model, base.model.n_ctx, prompt_ids, payload, 12));
            if (!runs.back().error.empty()) {
                std::fprintf(stderr, "behavior error: %s\n", runs.back().error.c_str());
                return 1;
            }
        }
        LogitsCmp cmp = compare_logits(runs[0].post_logits, runs[1].post_logits);
        const bool distinct_output = runs[0].post_text != runs[1].post_text;
        if (distinct_output) ++distinct;

        if (!first_c) os << ",";
        first_c = false;
        os << "\n{\"name\":" << jstr(cond.name)
           << ",\"call\":" << jstr(cond.call)
           << ",\"prompt_n_tokens\":" << prompt_ids.size()
           << ",\"runs\":[";
        for (size_t i = 0; i < runs.size(); ++i) {
            if (i) os << ",";
            os << "{\"value\":" << cond.values[i]
               << ",\"payload\":" << jstr((std::string(cond.name) == "clock")
                    ? format_clock_result(cond.values[i]) : format_rand_result((uint32_t) cond.values[i]))
               << ",\"payload_ids\":" << jids(runs[i].payload_ids)
               << ",\"post_ids\":" << jids(runs[i].post_ids)
               << ",\"post_text\":" << jstr(runs[i].post_text)
               << ",\"post_logits_argmax\":" << topk_ids(runs[i].post_logits, 1)[0] << "}";
        }
        os << "],\"post_logits_max_abs\":" << cmp.max_abs
           << ",\"post_logits_mean_abs\":" << cmp.mean_abs
           << ",\"post_logits_cosine\":" << cmp.cosine
           << ",\"argmax_a\":" << cmp.argmax_a
           << ",\"argmax_b\":" << cmp.argmax_b
           << ",\"argmax_match\":" << (cmp.argmax_match ? "true" : "false")
           << ",\"outputs_differ\":" << (distinct_output ? "true" : "false") << "}";
    }
    os << "\n],\"conditions_with_distinct_outputs\":" << distinct << "}\n";
    write_file(base.out_path, os.str());
    std::printf("%s", os.str().c_str());
    return 0;
}

int cmd_optional(Args & a) {
    RunConfig c;
    std::string err;
    int trials = 20;
    std::string primitive = "rand";
    std::filesystem::path trace_dir;
    while (a.has()) {
        if (a.argv[a.i] == "--trials") {
            a.next();
            int64_t v = 0;
            if (!a.has() || !parse_i64(a.next(), v) || v < 1 || v > 10000) {
                std::fprintf(stderr, "bad --trials\n"); return 2;
            }
            trials = (int) v;
            continue;
        }
        if (a.argv[a.i] == "--primitive") {
            a.next();
            if (!a.has()) return 2;
            primitive = a.next();
            continue;
        }
        if (a.argv[a.i] == "--trace-dir") {
            a.next();
            if (!a.has()) return 2;
            trace_dir = a.next();
            continue;
        }
        if (!parse_common(a, c, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    }
    if (c.model.path.empty()) { std::fprintf(stderr, "--model required\n"); return 2; }
    if (c.out_path.empty()) c.out_path = "optional.json";
    if (primitive != "clock" && primitive != "rand") {
        std::fprintf(stderr, "expected --primitive clock or rand\n");
        return 2;
    }
    if (!trace_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(trace_dir, ec);
        if (ec) { std::fprintf(stderr, "cannot create trace directory: %s\n", ec.message().c_str()); return 1; }
    }

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fprintf(stderr, "%s", text);
    }, nullptr);
    llama_backend_init();
    Model model;
    if (!model.load(c.model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }

    RunConfig rcfg = c;
    rcfg.system = std::string("You are a precise assistant. Follow the tool-call syntax exactly.");
    rcfg.user = optional_user_text(primitive);
    rcfg.trigger = "model";
    rcfg.max_steps = 96;
    rcfg.post_steps = 24;
    rcfg.temperature = 0.7f;
    rcfg.top_p = 0.95f;
    rcfg.reference = false;
    rcfg.trace_path.clear();

    std::ostringstream os;
    os << std::setprecision(12);
    os << "{\n\"schema\":\"rtp-optional-v1\"\n";
    os << ",\"model\":" << jstr(c.model.path) << "\n";
    os << ",\"primitive\":" << jstr(primitive) << "\n";
    os << ",\"trials_requested\":" << trials << "\n";
    os << ",\"note\":\"optional/free-model trigger; call rate and use are reported, answer quality is not graded\"\n";
    os << ",\"trials\":[";
    int emitted = 0, injected = 0, value_in_post = 0;
    int finished_trials = 0;
    for (int t = 0; t < trials; ++t) {
        RunConfig tc = rcfg;
        tc.seed = mix_seed(c.seed, (uint64_t) t + 1);
        tc.sampler_seed = (uint32_t) mix_seed(c.seed ^ 0xabcdefULL, (uint64_t) t + 1);
        const auto base_name = trace_dir / (primitive + "-" + std::to_string(t));
        if (!trace_dir.empty()) tc.trace_path = base_name.string() + ".jsonl";
        RunResult r;
        try {
            r = run_native(model, tc, "optional");
        } catch (const std::exception & e) {
            std::fprintf(stderr, "trial %d error: %s\n", t, e.what());
            continue;
        }
        if (!trace_dir.empty() && !write_file(base_name.string() + ".json", run_json(r, tc))) {
            std::fprintf(stderr, "could not write trial JSON\n");
            return 1;
        }
        const bool emitted_call = !r.calls.empty();
        const bool call = emitted_call && r.calls[0].injected;
        if (emitted_call) ++emitted;
        if (call) ++injected;
        std::string value_str;
        if (call) value_str = std::to_string(r.calls[0].value);
        const bool used = call && !value_str.empty() && r.post_text.find(value_str) != std::string::npos;
        if (used) ++value_in_post;
        if (finished_trials++) os << ",";
        os << "\n{\"trial\":" << t
           << ",\"seed\":" << tc.seed
           << ",\"sampler_seed\":" << tc.sampler_seed
           << ",\"call_emitted\":" << (emitted_call ? "true" : "false")
           << ",\"call_text\":" << jstr(r.calls.empty() ? "" : r.calls[0].call_text)
           << ",\"value\":" << (call ? std::to_string(r.calls[0].value) : "null")
           << ",\"payload\":" << jstr(r.calls.empty() ? "" : r.calls[0].payload)
           << ",\"post_text\":" << jstr(r.post_text)
           << ",\"value_in_post\":" << (used ? "true" : "false")
           << ",\"sampled\":" << r.sampled << ",\"injected\":" << r.injected
           << ",\"invariants\":" << (r.invariants_ok ? "true" : "false") << "}";
    }
    os << "\n],\"summary\":{\"call_emitted\":" << emitted
       << ",\"injected\":" << injected
       << ",\"value_in_post\":" << value_in_post
       << ",\"call_rate\":" << (trials > 0 ? (double) emitted / trials : 0.0) << "}}\n";
    write_file(c.out_path, os.str());
    std::printf("%s", os.str().c_str());
    return finished_trials == trials ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) { print_usage(); return 2; }
    const std::string cmd = argv[1];
    Args a;
    for (int i = 2; i < argc; ++i) a.argv.push_back(argv[i]);

    if (cmd == "--help" || cmd == "-h") { print_usage(); return 0; }
    if (cmd == "rng-hist") return cmd_rng_hist(a);
    if (cmd == "run") return cmd_run(a);
    if (cmd == "session") return cmd_session(a);
    if (cmd == "modeltest") return cmd_modeltest(a);
    if (cmd == "behavior") return cmd_behavior(a);
    if (cmd == "optional") return cmd_optional(a);
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    print_usage();
    return 2;
}
