// Deterministic unit tests for the runtime primitives.  No model required.
#include "rtp_core.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace rtp;

namespace {

struct TestRun {
    int passed = 0;
    int failed = 0;
    std::vector<std::string> failures;
    std::vector<std::string> names;

    void check(const std::string & name, bool ok, const std::string & detail = "") {
        names.push_back(name);
        if (ok) {
            ++passed;
        } else {
            ++failed;
            failures.push_back(name + (detail.empty() ? "" : (": " + detail)));
            std::fprintf(stderr, "FAIL %s%s%s\n", name.c_str(), detail.empty() ? "" : " - ", detail.c_str());
        }
    }
};

double chi_square(const std::vector<uint64_t> & counts, double expected) {
    double x2 = 0.0;
    for (uint64_t c : counts) {
        const double d = (double) c - expected;
        x2 += d * d / expected;
    }
    return x2;
}

// Rough upper-tail critical values for alpha=1e-6, computed from the
// Wilson-Hilferty approximation with k-1 degrees of freedom.
double chi2_critical_1e6(int df) {
    const double z = 4.7534;
    const double a = 2.0 / (9.0 * df);
    return df * std::pow(1.0 - a + z * std::sqrt(a), 3.0);
}

void test_remaining_ms_boundaries(TestRun & t) {
    struct Case { int64_t deadline, now, want; const char * name; };
    const Case cases[] = {
        { 1'000'000, 0,           1, "clock: 1ms deadline at t0" },
        { 1'000'000, 1,           1, "clock: ceil at 1ns elapsed" },
        { 1'000'000, 999'999,     1, "clock: 1ns before deadline is 1" },
        { 1'000'000, 1'000'000,   0, "clock: exactly at deadline is 0" },
        { 1'000'000, 1'000'001,   0, "clock: 1ns after deadline is 0" },
        { 1'000'000, 5'000'000,   0, "clock: long past deadline is 0" },
        { 3'600'000'000'000LL, 0, 3'600'000, "clock: max deadline" },
        { 0, 0, 0, "clock: zero deadline at t0 is 0" },
        { -5, 0, 0, "clock: negative deadline clamps to 0" },
    };
    for (const Case & c : cases) {
        const int64_t got = remaining_ms(c.deadline, c.now);
        t.check(c.name, got == c.want,
                "want " + std::to_string(c.want) + " got " + std::to_string(got));
    }

    int64_t d = 0;
    t.check("deadline: zero duration allowed", make_deadline_ms(123, 0, d) && d == 123);
    t.check("deadline: 1ms", make_deadline_ms(123, 1, d) && d == 1'000'123);
    t.check("deadline: negative rejected", !make_deadline_ms(0, -1, d));
    t.check("deadline: >1h rejected", !make_deadline_ms(0, 3'600'001, d));
    t.check("deadline: max accepted", make_deadline_ms(0, 3'600'000, d));
}

void test_clocks(TestRun & t) {
    ManualClock mc(1'000);
    t.check("manual clock start", mc.now_ns() == 1'000);
    mc.advance(500);
    t.check("manual clock advance", mc.now_ns() == 1'500);
    mc.set(42);
    t.check("manual clock set", mc.now_ns() == 42);

    ReplayClock rc({ 100, 200, 300 }, 50, true);
    t.check("replay 0", rc.now_ns() == 100);
    t.check("replay 1", rc.now_ns() == 200);
    t.check("replay 2", rc.now_ns() == 300);
    t.check("replay repeat last", rc.now_ns() == 300 && rc.now_ns() == 300);

    ReplayClock rs({ 100, 200 }, 50, false);
    t.check("replay stride 0", rs.now_ns() == 100);
    t.check("replay stride 1", rs.now_ns() == 200);
    t.check("replay stride 2", rs.now_ns() == 250);
    t.check("replay stride 3", rs.now_ns() == 300);

    // A scripted deadline replay: 1 ms -> 1 ns before deadline -> at deadline.
    const int64_t deadline = 5'000'000;
    ReplayClock boundary({ deadline - 1'000'000, deadline - 1, deadline, deadline + 1 }, 1, true);
    t.check("replay boundary pre", remaining_ms(deadline, boundary.now_ns()) == 1);
    t.check("replay boundary 1ns", remaining_ms(deadline, boundary.now_ns()) == 1);
    t.check("replay boundary exact", remaining_ms(deadline, boundary.now_ns()) == 0);
    t.check("replay boundary after", remaining_ms(deadline, boundary.now_ns()) == 0);

    MonoClock mono;
    const int64_t a = mono.now_ns();
    const int64_t b = mono.now_ns();
    t.check("monotonic nondecreasing", b >= a);
    t.check("monotonic kind", std::strcmp(mono.kind(), "monotonic_steady") == 0);
}

void test_rng(TestRun & t) {
    UniformStream a(12345, 4), b(12345, 4), c(12346, 4);
    std::vector<uint32_t> va, vb, vc;
    for (int i = 0; i < 64; ++i) { va.push_back(a.draw()); vb.push_back(b.draw()); vc.push_back(c.draw()); }
    t.check("rng: same seed same stream", va == vb);
    t.check("rng: different seed differs", va != vc);

    // Drawing must be independent of any other object/state: a fresh stream
    // with the same seed reproduces exactly even after unrelated draws.
    UniformStream unrelated(999, 5);
    for (int i = 0; i < 1000; ++i) (void) unrelated.draw();
    UniformStream a2(12345, 4);
    std::vector<uint32_t> va2;
    for (int i = 0; i < 64; ++i) va2.push_back(a2.draw());
    t.check("rng: stream independent of other RNG state", va == va2);

    t.check("rng: threshold width4 == 0", uniform_threshold(4) == 0);
    t.check("rng: threshold width3 == 1", uniform_threshold(3) == 1);
    t.check("rng: threshold width5 == 1", uniform_threshold(5) == 1);

    uint32_t out = 99;
    t.check("map: width3 rejects raw 0", !map_uniform_raw(0, 3, out));
    t.check("map: width3 raw1->1", map_uniform_raw(1, 3, out) && out == 1);
    t.check("map: width3 raw2->2", map_uniform_raw(2, 3, out) && out == 2);
    t.check("map: width3 raw3->0", map_uniform_raw(3, 3, out) && out == 0);
    t.check("map: width4 accepts raw0", map_uniform_raw(0, 4, out) && out == 0);
    t.check("map: width5 rejects raw0", !map_uniform_raw(0, 5, out));
    t.check("map: width5 raw4->4", map_uniform_raw(4, 5, out) && out == 4);
    t.check("map: width5 raw5->0", map_uniform_raw(5, 5, out) && out == 0);

    // Model-level histogram is separate; this is a pure RNG histogram.
    for (uint32_t width : { 3u, 4u, 5u }) {
        const int draws = 30000;
        UniformStream s(0xC0FFEEULL + width, width);
        std::vector<uint64_t> counts(width, 0);
        bool all_in_range = true;
        for (int i = 0; i < draws; ++i) {
            const uint32_t v = s.draw();
            all_in_range = all_in_range && (v < width);
            ++counts[v];
        }
        t.check("rng: values in range width" + std::to_string(width), all_in_range);
        const double expected = (double) draws / width;
        const double x2 = chi_square(counts, expected);
        const double crit = chi2_critical_1e6((int) width - 1);
        t.check("rng: chi-square width" + std::to_string(width), x2 < crit,
                "x2=" + std::to_string(x2) + " crit=" + std::to_string(crit));
        t.check("rng: attempts width" + std::to_string(width), (int64_t) s.attempts() >= draws);
        std::string hist;
        for (uint32_t k = 0; k < width; ++k) {
            hist += std::to_string(k) + ":" + std::to_string(counts[k]);
            if (k + 1 < width) hist += ",";
        }
        std::printf("hist width=%u seed=%llu draws=%d rejects=%llu x2=%.3f %s\n",
                    width, (unsigned long long) s.seed(), draws,
                    (unsigned long long) s.rejects(), x2, hist.c_str());
    }

    t.check("mix_seed: stable", mix_seed(7, 0) == mix_seed(7, 0));
    t.check("mix_seed: differs by index", mix_seed(7, 0) != mix_seed(7, 1));

    auto atomic = UniformStream::atomic_v1(186299570166411ULL, 0, 3);
    const auto atomic_draw = atomic.draw();
    t.check("rng: atomic v1 matches the frozen width-3 fixture",
            atomic.seed() == 16679006441214159540ULL && atomic_draw == 0 &&
            atomic.log().size() == 1 && atomic.log().front().raw == 3444067203U);
}

void test_detector(TestRun & t) {
    {
        const std::string bare = "<rt-call name=\"clock\"/>";
        t.check("detect: bare clock requires request-owned budget",
                scan_call(bare, 0).status == ScanStatus::Malformed);
        Detector request_clock(true);
        t.check("detect: split bare clock waits for closing tag",
                request_clock.feed("<rt-call name=\"clock\"").status == ScanStatus::Incomplete);
        const auto detected = request_clock.feed("/>");
        t.check("detect: bound bare clock has no model deadline",
                detected.status == ScanStatus::Complete && detected.call.kind == PrimitiveKind::Clock &&
                detected.call.deadline_ms == -1);
        t.check("detect: bound clock still rejects unrelated arguments",
                scan_call("<rt-call name=\"clock\" width=\"3\"/>", 0, true).status == ScanStatus::Malformed);
    }
    {
        ScanOutcome o = scan_call("<rt-call name=\"clock\" deadline_ms=\"250\"/>", 0);
        t.check("detect: clock", o.status == ScanStatus::Complete && o.call.kind == PrimitiveKind::Clock &&
                o.call.deadline_ms == 250 && o.call.end == 41);
    }
    {
        ScanOutcome o = scan_call("<rt-call name=\"rand\" width=\"4\"/>", 0);
        t.check("detect: rand4", o.status == ScanStatus::Complete && o.call.kind == PrimitiveKind::Rand &&
                o.call.width == 4);
    }
    {
        ScanOutcome o = scan_call("prefix <rt-call name = \"rand\"  width = \"5\"  /> suffix", 0);
        t.check("detect: flexible ws", o.status == ScanStatus::Complete && o.call.width == 5);
    }
    {
        ScanOutcome o = scan_call("x<rt-call name=\"clock\" deadline_ms=\"0\"/>y", 0);
        t.check("detect: clock zero", o.status == ScanStatus::Complete && o.call.deadline_ms == 0 &&
                o.call.begin == 1);
    }
    t.check("detect: no call", scan_call("plain text", 0).status == ScanStatus::None);
    t.check("detect: partial marker", scan_call("abc<rt-ca", 0).status == ScanStatus::Incomplete);
    t.check("detect: partial name", scan_call("<rt-call name=\"ra", 0).status == ScanStatus::Incomplete);
    t.check("detect: unterminated short", scan_call("<rt-call name=\"rand\" width=\"4\"", 0).status == ScanStatus::Incomplete);

    const char * bad[] = {
        "<rt-call name=\"rand\" width=\"2\"/>",
        "<rt-call name=\"rand\" width=\"6\"/>",
        "<rt-call name=\"rand\" width=\"04\"/>",
        "<rt-call name=\"rand\" width=4/>",
        "<rt-call name=\"rand\" width=\"4\">",
        "<rt-call name=\"rand\" width=\"4\" extra=\"1\"/>",
        "<rt-call name=\"clock\" deadline_ms=\"-1\"/>",
        "<rt-call name=\"clock\" deadline_ms=\"01\"/>",
        "<rt-call name=\"clock\" deadline_ms=\"3600001\"/>",
        "<rt-call name=\"clock\" deadline_ms=\"99999999\"/>",
        "<rt-call name=\"clock\" width=\"4\"/>",
        "<rt-call name=\"rand\" deadline_ms=\"4\"/>",
        "<rt-call name=\"other\" width=\"4\"/>",
        "<rt-call name=\"rand\" <rt-call name=\"rand\" width=\"4\"/> width=\"4\"/>",
    };
    for (const char * s : bad) {
        ScanOutcome o = scan_call(s, 0);
        t.check(std::string("detect: malformed ") + s, o.status == ScanStatus::Malformed,
                "status=" + std::to_string((int) o.status) + " err=" + o.error);
    }
    {
        ScanOutcome o = scan_call("<rt-call name=\"rand\" width=\"4\"/><rt-call name=\"rand\" width=\"3\"/>" , 0);
        t.check("detect: first of two sequential calls", o.status == ScanStatus::Complete && o.call.width == 4);
    }
    {
        std::string long_call = "<rt-call name=\"rand\" width=\"4\"";
        long_call += std::string(kMaxCallBytes, ' ');
        long_call += "/>";
        ScanOutcome o = scan_call(long_call, 0);
        t.check("detect: over max bytes malformed", o.status == ScanStatus::Malformed);
    }

    // Token-by-token feed, including a split inside the marker.
    {
        Detector d;
        const std::vector<std::string> pieces = { "I will ask. <rt-", "call name=\"rand\" wid", "th=\"4\"/>",
                                                  " value received" };
        int complete = 0;
        for (const auto & p : pieces) {
            ScanOutcome o = d.feed(p);
            if (o.status == ScanStatus::Complete) ++complete;
        }
        t.check("detect: split tokens complete once", complete == 1);
        t.check("detect: scan advances past call", d.scan_from() == d.sampled_text().find("/>") + 2);
        t.check("detect: no incomplete at end", d.malformed_count() == 0);
    }
    {
        // Observations must never be scanned.
        Detector d;
        d.feed("before ");
        const size_t from_before = d.scan_from();
        d.add_observation("<rt-call name=\"rand\" width=\"4\"/>");
        ScanOutcome o = d.feed("after");
        t.check("detect: observation does not trigger", o.status == ScanStatus::None);
        t.check("detect: observation leaves scan pos", d.scan_from() == from_before);
        t.check("detect: observation counted", d.observations() == 1 &&
                d.observed_bytes() == 32);
    }
    {
        // A completed call followed by an observation containing a call must
        // not dispatch again.
        Detector d;
        auto o1 = d.feed("<rt-call name=\"rand\" width=\"4\"/>");
        d.add_observation("<rt-call name=\"rand\" width=\"4\"/>");
        auto o2 = d.feed("done");
        t.check("detect: one dispatch only", o1.status == ScanStatus::Complete &&
                o2.status == ScanStatus::None);
    }

    t.check("format: clock 0", format_clock_result(0) == "<rt-result name=\"clock\" value=\"0\"/>");
    t.check("format: clock 3600000", format_clock_result(3600000) == "<rt-result name=\"clock\" value=\"3600000\"/>");
    t.check("format: rand 4", format_rand_result(4) == "<rt-result name=\"rand\" value=\"4\"/>");
    bool threw = false;
    try { (void) format_clock_result(-1); } catch (...) { threw = true; }
    t.check("format: clock negative throws", threw);
    threw = false;
    try { (void) format_rand_result(5); } catch (...) { threw = true; }
    t.check("format: rand out of range throws", threw);
}

void test_capacity(TestRun & t) {
    t.check("capacity: exact fit", capacity_ok(10, 1, 5, 16));
    t.check("capacity: one over", !capacity_ok(10, 1, 6, 16));
    t.check("capacity: zero pending", capacity_ok(16, 0, 0, 16));
    t.check("capacity: zero ctx", !capacity_ok(0, 0, 0, 0));
    t.check("capacity: negative injected", !capacity_ok(0, 0, -1, 16));
    t.check("capacity: full", !capacity_ok(16, 1, 0, 16));
}

void test_atomic(TestRun & t) {
    AtomicTable empty;
    t.check("atomic: empty table disabled", !empty.any());
    Call c;
    t.check("atomic: empty never matches", !match_atomic_token(248049, empty, 1000, 4, c));

    AtomicTable tbl;
    tbl.clock_id = 248049;
    tbl.rand3_id = 248050;
    tbl.rand4_id = 248051;
    tbl.rand5_id = 248052;
    t.check("atomic: enabled table", tbl.any());
    t.check("atomic: clock match", match_atomic_token(248049, tbl, 1800, 4, c) &&
            c.kind == PrimitiveKind::Clock && c.deadline_ms == 1800);
    t.check("atomic: clock invalid bound rejected", !match_atomic_token(248049, tbl, -1, 4, c));
    t.check("atomic: rand3 match", match_atomic_token(248050, tbl, 1800, 4, c) &&
            c.kind == PrimitiveKind::Rand && c.width == 3);
    t.check("atomic: rand4 match", match_atomic_token(248051, tbl, 1800, 3, c) &&
            c.kind == PrimitiveKind::Rand && c.width == 4);
    t.check("atomic: rand5 match", match_atomic_token(248052, tbl, 1800, 3, c) &&
            c.kind == PrimitiveKind::Rand && c.width == 5);
    t.check("atomic: ordinary token ignored", !match_atomic_token(42, tbl, 1800, 4, c));
    t.check("atomic: negative token ignored", !match_atomic_token(-1, tbl, 1800, 4, c));

    AtomicTable generic;
    generic.rand_id = 248047;
    t.check("atomic: generic rand uses default width", match_atomic_token(248047, generic, 1800, 5, c) &&
            c.kind == PrimitiveKind::Rand && c.width == 5);
    t.check("atomic: generic rand rejects bad width", !match_atomic_token(248047, generic, 1800, 2, c));

    t.check("compact: clock 0", format_compact_clock_result(0) == "=0\n");
    t.check("compact: clock 1420", format_compact_clock_result(1420) == "=1420\n");
    t.check("compact: rand 4", format_compact_rand_result(4) == "=4\n");
    bool threw = false;
    try { (void) format_compact_clock_result(-1); } catch (...) { threw = true; }
    t.check("compact: clock negative throws", threw);
    threw = false;
    try { (void) format_compact_rand_result(5); } catch (...) { threw = true; }
    t.check("compact: rand out of range throws", threw);
}

void dump_json(const TestRun & t, const std::string & path) {
    std::ofstream f(path);
    f << "{\n  \"suite\": \"rtp_core_selftest\",\n";
    f << "  \"passed\": " << t.passed << ",\n";
    f << "  \"failed\": " << t.failed << ",\n";
    f << "  \"total\": " << (t.passed + t.failed) << ",\n";
    f << "  \"failures\": [";
    for (size_t i = 0; i < t.failures.size(); ++i) {
        if (i) f << ", ";
        f << "\"" << json_escape(t.failures[i]) << "\"";
    }
    f << "],\n  \"checks\": [";
    for (size_t i = 0; i < t.names.size(); ++i) {
        if (i) f << ", ";
        f << "\"" << json_escape(t.names[i]) << "\"";
    }
    f << "]\n}\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string out;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out = argv[++i];
    }
    TestRun t;
    test_remaining_ms_boundaries(t);
    test_clocks(t);
    test_rng(t);
    test_detector(t);
    test_capacity(t);
    test_atomic(t);

    std::printf("selftest: %d passed, %d failed\n", t.passed, t.failed);
    if (!out.empty()) dump_json(t, out);
    return t.failed == 0 ? 0 : 1;
}
