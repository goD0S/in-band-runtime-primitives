// rtp_core.h - deterministic runtime primitives for the decode-time intervention PoC.
//
// Deliberately dependency-free (C++17 stdlib only) so that the deterministic
// layer can be unit-tested without a model.
#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace rtp {

// ---------------------------------------------------------------------------
// JSON helpers (tiny, dependency-free)
// ---------------------------------------------------------------------------
std::string json_escape(const std::string & s);

// ---------------------------------------------------------------------------
// Clock sources
//
// All internal time is int64 nanoseconds.  MonoClock is the only source used
// for "live" measurements; ManualClock/ReplayClock exist so that every
// deadline boundary and replay path is deterministic and testable.
// ---------------------------------------------------------------------------
class ClockSource {
public:
    virtual ~ClockSource() = default;
    virtual int64_t now_ns() const = 0;
    virtual const char * kind() const = 0;
};

class MonoClock final : public ClockSource {
public:
    MonoClock();
    int64_t now_ns() const override;
    const char * kind() const override { return "monotonic_steady"; }
private:
    int64_t origin_ns_;
};

class ManualClock final : public ClockSource {
public:
    explicit ManualClock(int64_t start_ns = 0) : now_(start_ns) {}
    int64_t now_ns() const override { return now_; }
    const char * kind() const override { return "manual_deterministic"; }
    void set(int64_t t) { now_ = t; }
    void advance(int64_t d) { now_ += d; }
private:
    int64_t now_;
};

// Returns scripted samples in order; after the end it either repeats the last
// sample or keeps advancing by `stride_ns` (both reproducible).
class ReplayClock final : public ClockSource {
public:
    ReplayClock(std::vector<int64_t> samples, int64_t stride_ns, bool repeat_last)
        : samples_(std::move(samples)), stride_ns_(stride_ns), repeat_last_(repeat_last) {}
    int64_t now_ns() const override;
    const char * kind() const override { return "replay_deterministic"; }
    size_t index() const { return idx_; }
private:
    std::vector<int64_t> samples_;
    int64_t stride_ns_;
    bool repeat_last_;
    mutable size_t idx_ = 0;
};

// remaining_ms(deadline, now) with ceiling rounding and clamping at 0.
// Contract: result is > 0 for any now < deadline (even 1 ns before), and
// exactly 0 for now >= deadline.  This makes "0" an unambiguous expiry signal.
int64_t remaining_ms(int64_t deadline_ns, int64_t now_ns);

// Deadline helper: deadline = start + duration, overflow checked.
bool make_deadline_ms(int64_t start_ns, int64_t deadline_ms, int64_t & out_ns);

// ---------------------------------------------------------------------------
// RNG: request-local, independent of the token sampler.
// ---------------------------------------------------------------------------
class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) : state_(seed) {}
    uint64_t next();
private:
    uint64_t state_;
};

struct RngDraw {
    uint64_t draw_index = 0;   // 1-based ordinal of *attempts*
    uint32_t raw = 0;          // raw 32-bit word
    uint32_t threshold = 0;    // rejection threshold for the current width
    bool accepted = false;     // whether raw was accepted
    uint32_t value = 0;        // mapped value, valid when accepted
};

// Unbiased [0,width) via rejection sampling on 32-bit words.
// threshold = 2^32 % width; accept raw >= threshold, map raw % width.
// The accepted set has size 2^32 - threshold, which is divisible by width.
class UniformStream {
public:
    UniformStream(uint64_t seed, uint32_t width);
    static UniformStream atomic_v1(uint64_t request_seed, uint64_t call_index, uint32_t width);
    uint32_t draw();                 // performs and logs one accepted draw
    void clear_log() { log_.clear(); }
    const std::vector<RngDraw> & log() const { return log_; }
    uint64_t attempts() const { return attempts_; }
    uint64_t rejects() const { return rejects_; }
    uint32_t width() const { return width_; }
    uint64_t seed() const { return seed_; }
    void reseed(uint64_t seed) { seed_ = seed; rng_ = SplitMix64(seed); attempts_ = 0; rejects_ = 0; log_.clear(); }
private:
    UniformStream(uint64_t seed, uint32_t width, bool high_word);
    uint64_t seed_;
    uint32_t width_;
    bool high_word_;
    SplitMix64 rng_;
    uint64_t attempts_ = 0;
    uint64_t rejects_ = 0;
    std::vector<RngDraw> log_;
};

uint64_t mix_seed(uint64_t base, uint64_t index);

// Pure mapping step used by UniformStream, exposed for deterministic tests of
// the rejection boundary.
uint32_t uniform_threshold(uint32_t width);
bool map_uniform_raw(uint32_t raw, uint32_t width, uint32_t & out);

// ---------------------------------------------------------------------------
// Strict, bounded primitive-call detection.
//
// Accepted grammar (ASCII, case-sensitive, single call, bounded length):
//
//   <rt-call name="clock" deadline_ms="D"/>
//   <rt-call name="clock"/> (only when the request owns its budget)
//   <rt-call name="rand" width="W"/>
//
// Whitespace is allowed around '=' and between attributes.  D is 0..3600000
// with no leading zero (except "0"); W is exactly 3, 4 or 5.  Anything else is
// malformed and must NOT dispatch.  Calls longer than kMaxCallBytes are
// malformed.  Observations (injected result text) are never passed to the
// scanner, so they cannot trigger calls.
// ---------------------------------------------------------------------------
enum class PrimitiveKind { Clock, Rand };

struct Call {
    PrimitiveKind kind = PrimitiveKind::Clock;
    int64_t deadline_ms = 0;   // Clock, -1 when omitted
    uint32_t width = 0;        // Rand
    std::string text;          // exact matched text
    size_t begin = 0;          // byte offset in the scanned sampled-text buffer
    size_t end = 0;            // one past the end
};

enum class ScanStatus { None, Incomplete, Malformed, Complete };

struct ScanOutcome {
    ScanStatus status = ScanStatus::None;
    Call call;
    std::string error;
    size_t next_from = 0;      // scanner resume offset
};

constexpr size_t kMaxCallBytes = 128;

ScanOutcome scan_call(const std::string & text, size_t from, bool allow_implicit_deadline = false);

// Stateful scanner over sampled model text only.
class Detector {
public:
    explicit Detector(bool allow_implicit_deadline = false)
        : allow_implicit_deadline_(allow_implicit_deadline) {}
    ScanOutcome feed(const std::string & piece, bool final = false);
    // Register an injected observation.  It is counted but never scanned.
    void add_observation(const std::string & text);
    const std::string & sampled_text() const { return sampled_; }
    size_t scan_from() const { return scan_from_; }
    size_t observed_bytes() const { return observed_bytes_; }
    size_t observations() const { return observations_; }
    size_t malformed_count() const { return malformed_count_; }
    // Testing hook: force the scanner position (does not inject text).
    void set_scan_from(size_t p) { scan_from_ = p; }
private:
    bool allow_implicit_deadline_;
    std::string sampled_;
    size_t scan_from_ = 0;
    size_t observed_bytes_ = 0;
    size_t observations_ = 0;
    size_t malformed_count_ = 0;
};

// Strict result formatting.  Values are decimal, no sign, no padding.
std::string format_clock_result(int64_t remaining_ms_value);
std::string format_rand_result(uint32_t value);

// Compact single-line result formatting for atomic control-token mode.
// Keeps injection payload minimal (e.g. "=1420\n" or "=2\n").
std::string format_compact_clock_result(int64_t remaining_ms_value);
std::string format_compact_rand_result(uint32_t value);

// O(1) atomic control-token dispatch table (no text/regex scanning).
// Negative IDs mean disabled.
struct AtomicTable {
    int32_t clock_id = -1;
    int32_t rand_id = -1;
    int32_t rand3_id = -1;
    int32_t rand4_id = -1;
    int32_t rand5_id = -1;
    bool any() const {
        return clock_id >= 0 || rand_id >= 0 || rand3_id >= 0 || rand4_id >= 0 || rand5_id >= 0;
    }
};

// Returns true iff token_id matches an enabled atomic control token.
// Clock calls bind caller's deadline_ms; rand calls bind width (3, 4, or 5).
bool match_atomic_token(int32_t token_id, const AtomicTable & tbl,
                        int64_t bound_deadline_ms, uint32_t default_width,
                        Call & out);

// Capacity: pending token(s) at positions [n_pos, n_pos+pending) plus injected
// IDs must fit in [0, n_ctx).
bool capacity_ok(int n_pos, int pending_tokens, int n_injected, int n_ctx);

} // namespace rtp
