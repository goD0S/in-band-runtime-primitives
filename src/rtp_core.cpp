#include "rtp_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace rtp {

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Clocks
// ---------------------------------------------------------------------------
MonoClock::MonoClock() {
    origin_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int64_t MonoClock::now_ns() const {
    const int64_t t = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return t - origin_ns_;
}

int64_t ReplayClock::now_ns() const {
    if (samples_.empty()) {
        return (int64_t) idx_++ * stride_ns_;
    }
    if (idx_ < samples_.size()) {
        return samples_[idx_++];
    }
    if (repeat_last_) {
        ++idx_;
        return samples_.back();
    }
    const int64_t extra = (int64_t) (idx_ + 1 - samples_.size());
    ++idx_;
    return samples_.back() + extra * stride_ns_;
}

int64_t remaining_ms(int64_t deadline_ns, int64_t now_ns) {
    if (now_ns >= deadline_ns) {
        return 0;
    }
    const uint64_t delta = (uint64_t) deadline_ns - (uint64_t) now_ns;
    const uint64_t rem = delta / 1000000ULL + (delta % 1000000ULL != 0);
    if (rem > (uint64_t) std::numeric_limits<int64_t>::max()) {
        return std::numeric_limits<int64_t>::max();
    }
    return (int64_t) rem;
}

bool make_deadline_ms(int64_t start_ns, int64_t deadline_ms, int64_t & out_ns) {
    if (deadline_ms < 0 || deadline_ms > 3600000) {
        return false;
    }
    const int64_t add = deadline_ms * 1000000LL;
    if (start_ns > std::numeric_limits<int64_t>::max() - add) {
        return false;
    }
    out_ns = start_ns + add;
    return true;
}

// ---------------------------------------------------------------------------
// RNG
// ---------------------------------------------------------------------------
uint64_t SplitMix64::next() {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t mix_seed(uint64_t base, uint64_t index) {
    SplitMix64 sm(base ^ (index * 0x9E3779B97F4A7C15ULL));
    return sm.next();
}

uint32_t uniform_threshold(uint32_t width) {
    if (width == 0) {
        return 0;
    }
    return (uint32_t) ((0x100000000ULL) % (uint64_t) width);
}

bool map_uniform_raw(uint32_t raw, uint32_t width, uint32_t & out) {
    if (width == 0) {
        return false;
    }
    const uint32_t threshold = uniform_threshold(width);
    if (raw < threshold) {
        return false;
    }
    out = raw % width;
    return true;
}

UniformStream::UniformStream(uint64_t seed, uint32_t width)
    : UniformStream(seed, width, false) {}

UniformStream UniformStream::atomic_v1(uint64_t request_seed, uint64_t call_index, uint32_t width) {
    // P1's frozen RNG fixtures address calls starting at one and use the upper word.
    return UniformStream(mix_seed(request_seed, call_index + 1), width, true);
}

UniformStream::UniformStream(uint64_t seed, uint32_t width, bool high_word)
    : seed_(seed), width_(width), high_word_(high_word), rng_(seed) {
    if (width == 0) {
        throw std::invalid_argument("UniformStream width must be > 0");
    }
}

uint32_t UniformStream::draw() {
    const uint32_t threshold = uniform_threshold(width_);
    for (;;) {
        const uint64_t word = rng_.next();
        const uint32_t raw = static_cast<uint32_t>(high_word_ ? word >> 32 : word);
        ++attempts_;
        RngDraw rec;
        rec.draw_index = attempts_;
        rec.raw = raw;
        rec.threshold = threshold;
        rec.accepted = raw >= threshold;
        if (rec.accepted) {
            rec.value = raw % width_;
            log_.push_back(rec);
            return rec.value;
        }
        ++rejects_;
        log_.push_back(rec);
    }
}

// ---------------------------------------------------------------------------
// Strict bounded call parser
// ---------------------------------------------------------------------------
namespace {

constexpr const char * kMarker = "<rt-call";

bool is_ws(char c) { return c == ' ' || c == '\t'; }

bool match_literal(const std::string & s, size_t & i, const char * lit) {
    const size_t n = std::char_traits<char>::length(lit);
    if (i + n > s.size() || s.compare(i, n, lit) != 0) {
        return false;
    }
    i += n;
    return true;
}

void skip_ws(const std::string & s, size_t & i) {
    while (i < s.size() && is_ws(s[i])) {
        ++i;
    }
}

bool parse_quoted(const std::string & s, size_t & i, std::string & out) {
    if (i >= s.size() || s[i] != '"') {
        return false;
    }
    ++i;
    const size_t start = i;
    while (i < s.size() && s[i] != '"') {
        const unsigned char c = (unsigned char) s[i];
        if (c < 0x20 || c == '\\') {
            return false;
        }
        ++i;
    }
    if (i >= s.size()) {
        return false;
    }
    out = s.substr(start, i - start);
    ++i;
    return true;
}

bool parse_decimal(const std::string & s, size_t & i, size_t max_digits, int64_t & out) {
    const size_t start = i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        ++i;
    }
    const size_t n = i - start;
    if (n == 0 || n > max_digits) {
        return false;
    }
    if (n > 1 && s[start] == '0') {
        return false; // no leading zeros
    }
    int64_t v = 0;
    for (size_t k = start; k < i; ++k) {
        v = v * 10 + (s[k] - '0');
    }
    out = v;
    return true;
}

ScanOutcome malformed(size_t next_from, const std::string & err) {
    ScanOutcome o;
    o.status = ScanStatus::Malformed;
    o.error = err;
    o.next_from = next_from;
    return o;
}

// Parses exactly `candidate` (already bounded to a single call-shaped span).
bool parse_candidate(const std::string & candidate, Call & out, std::string & err,
                     bool allow_implicit_deadline) {
    size_t i = 0;
    if (!match_literal(candidate, i, "<rt-call")) {
        err = "missing <rt-call";
        return false;
    }
    skip_ws(candidate, i);
    if (!match_literal(candidate, i, "name")) { err = "missing name"; return false; }
    skip_ws(candidate, i);
    if (i >= candidate.size() || candidate[i] != '=') { err = "missing = after name"; return false; }
    ++i;
    skip_ws(candidate, i);

    std::string name;
    if (!parse_quoted(candidate, i, name)) { err = "bad quoted name"; return false; }
    skip_ws(candidate, i);

    Call c;
    if (name == "clock") {
        c.kind = PrimitiveKind::Clock;
        if (allow_implicit_deadline && candidate.compare(i, 2, "/>") == 0) {
            c.deadline_ms = -1;
        } else {
            if (!match_literal(candidate, i, "deadline_ms")) { err = "clock requires deadline_ms"; return false; }
            skip_ws(candidate, i);
            if (i >= candidate.size() || candidate[i] != '=') { err = "missing = after deadline_ms"; return false; }
            ++i;
            skip_ws(candidate, i);
            std::string val;
            if (!parse_quoted(candidate, i, val)) { err = "bad deadline_ms value"; return false; }
            if (val.empty() || val.size() > 7) { err = "deadline_ms digit length"; return false; }
            int64_t v = 0;
            size_t k = 0;
            if (!parse_decimal(val, k, 7, v) || k != val.size()) { err = "deadline_ms must be decimal without leading zeros"; return false; }
            if (v < 0 || v > 3600000) { err = "deadline_ms out of range"; return false; }
            c.deadline_ms = v;
        }
    } else if (name == "rand") {
        if (!match_literal(candidate, i, "width")) { err = "rand requires width"; return false; }
        skip_ws(candidate, i);
        if (i >= candidate.size() || candidate[i] != '=') { err = "missing = after width"; return false; }
        ++i;
        skip_ws(candidate, i);
        std::string val;
        if (!parse_quoted(candidate, i, val)) { err = "bad width value"; return false; }
        if (val.size() != 1) { err = "width must be one digit"; return false; }
        int64_t v = 0;
        size_t k = 0;
        if (!parse_decimal(val, k, 1, v) || k != val.size()) { err = "width must be decimal"; return false; }
        if (v != 3 && v != 4 && v != 5) { err = "width must be 3, 4 or 5"; return false; }
        c.kind = PrimitiveKind::Rand;
        c.width = (uint32_t) v;
    } else {
        err = "unknown primitive name";
        return false;
    }

    skip_ws(candidate, i);
    if (!match_literal(candidate, i, "/>")) {
        err = "call must end with />";
        return false;
    }
    if (i != candidate.size()) {
        err = "trailing bytes after />";
        return false;
    }
    c.text = candidate;
    out = c;
    return true;
}

} // namespace

ScanOutcome scan_call(const std::string & text, size_t from, bool allow_implicit_deadline) {
    ScanOutcome none;
    none.status = ScanStatus::None;
    none.next_from = from;

    if (from > text.size()) {
        from = text.size();
    }

    const size_t start = text.find(kMarker, from);
    if (start == std::string::npos) {
        // An unfinished marker prefix at the end means "wait for more bytes".
        const size_t max_prefix = std::char_traits<char>::length(kMarker) - 1;
        const size_t avail = std::min(max_prefix, text.size());
        for (size_t n = avail; n >= 1; --n) {
            if (text.compare(text.size() - n, n, kMarker, 0, n) == 0) {
                ScanOutcome inc;
                inc.status = ScanStatus::Incomplete;
                inc.next_from = from;
                return inc;
            }
        }
        return none;
    }

    const size_t tag_end = text.find('>', start + std::char_traits<char>::length(kMarker));
    if (tag_end != std::string::npos && text[tag_end - 1] != '/') {
        return malformed(tag_end + 1, "expected />");
    }
    const size_t close = tag_end == std::string::npos ? tag_end : tag_end - 1;
    if (close == std::string::npos) {
        if (text.size() - start > kMaxCallBytes) {
            return malformed(start + kMaxCallBytes, "unterminated call exceeds max bytes");
        }
        ScanOutcome inc;
        inc.status = ScanStatus::Incomplete;
        inc.next_from = from;
        return inc;
    }

    const size_t end = close + 2;
    if (end - start > kMaxCallBytes) {
        return malformed(end, "call exceeds max bytes");
    }

    // A nested marker is never a valid single call.
    if (text.find(kMarker, start + 1) != std::string::npos &&
        text.find(kMarker, start + 1) < end) {
        return malformed(end, "nested <rt-call");
    }

    const std::string candidate = text.substr(start, end - start);
    Call c;
    std::string err;
    if (!parse_candidate(candidate, c, err, allow_implicit_deadline)) {
        return malformed(end, err);
    }
    c.begin = start;
    c.end = end;

    ScanOutcome ok;
    ok.status = ScanStatus::Complete;
    ok.call = c;
    ok.next_from = end;
    return ok;
}

ScanOutcome Detector::feed(const std::string & piece, bool final) {
    sampled_ += piece;
    ScanOutcome out = scan_call(sampled_, scan_from_, allow_implicit_deadline_);
    if (out.status == ScanStatus::Complete) {
        scan_from_ = out.call.end;
    } else if (out.status == ScanStatus::Malformed) {
        scan_from_ = out.next_from;
        ++malformed_count_;
    } else if (out.status == ScanStatus::Incomplete && final) {
        ++malformed_count_;
    }
    return out;
}

void Detector::add_observation(const std::string & text) {
    observed_bytes_ += text.size();
    ++observations_;
}

std::string format_clock_result(int64_t v) {
    if (v < 0 || v > 3600000) {
        throw std::invalid_argument("clock result out of range");
    }
    return "<rt-result name=\"clock\" value=\"" + std::to_string(v) + "\"/>";
}

std::string format_rand_result(uint32_t v) {
    if (v > 4) {
        throw std::invalid_argument("rand result out of range");
    }
    return "<rt-result name=\"rand\" value=\"" + std::to_string(v) + "\"/>";
}

std::string format_compact_clock_result(int64_t v) {
    if (v < 0 || v > 3600000) {
        throw std::invalid_argument("clock result out of range");
    }
    return "=" + std::to_string(v) + "\n";
}

std::string format_compact_rand_result(uint32_t v) {
    if (v > 4) {
        throw std::invalid_argument("rand result out of range");
    }
    return "=" + std::to_string(v) + "\n";
}

bool match_atomic_token(int32_t token_id, const AtomicTable & tbl,
                        int64_t bound_deadline_ms, uint32_t default_width,
                        Call & out) {
    if (token_id < 0) return false;
    if (tbl.clock_id >= 0 && token_id == tbl.clock_id) {
        if (bound_deadline_ms < 0 || bound_deadline_ms > 3600000) return false;
        out = Call{};
        out.kind = PrimitiveKind::Clock;
        out.deadline_ms = bound_deadline_ms;
        out.text = "<atomic:clock:" + std::to_string(token_id) + ">";
        return true;
    }
    uint32_t w = 0;
    if (tbl.rand3_id >= 0 && token_id == tbl.rand3_id) w = 3;
    else if (tbl.rand4_id >= 0 && token_id == tbl.rand4_id) w = 4;
    else if (tbl.rand5_id >= 0 && token_id == tbl.rand5_id) w = 5;
    else if (tbl.rand_id >= 0 && token_id == tbl.rand_id) w = default_width;
    if (w == 3 || w == 4 || w == 5) {
        out = Call{};
        out.kind = PrimitiveKind::Rand;
        out.width = w;
        out.text = "<atomic:rand" + std::to_string(w) + ":" + std::to_string(token_id) + ">";
        return true;
    }
    return false;
}

bool capacity_ok(int n_pos, int pending_tokens, int n_injected, int n_ctx) {
    if (n_pos < 0 || pending_tokens < 0 || n_injected < 0 || n_ctx <= 0) {
        return false;
    }
    const int64_t need = (int64_t) n_pos + pending_tokens + n_injected;
    return need <= (int64_t) n_ctx;
}

} // namespace rtp
