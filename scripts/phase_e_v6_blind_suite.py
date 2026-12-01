#!/usr/bin/env python3
"""
Phase E Stage 3 (v6): Blind, Decorrelated, 50/50 Balanced Open-Semantic Showdown & Full Forensic Fidelity.

Addresses EVERY methodological & forensic critique from gpt-6.2-astra's Phase E audit:
  1. 3-WAY STRICTLY DISJOINT POOLS (hard-asserted at import time):
       - Training entities (24) vs Stage 0-2 entities (24) vs Stage 3 Blind entities (24): 0% overlap.
       - Training phrasings vs Stage 0-2 phrasings vs Stage 3 Blind phrasings: 0% overlap.
       - Training open-semantic alerts (20) vs Stage 0-2 alerts (14) vs Stage 3 Blind alerts (24): 0% overlap.
  2. EXACT 50% HOLD / 50% EXECUTE BALANCE (eliminating the 12/16 class imbalance):
       - 6 direct_veto_target (HOLD)
       - 6 indirect_veto_target (HOLD -- ZERO standard stop keywords like abort/cancel/hold/stop!)
       - 6 false_alarm_lifted_target (EXECUTE -- CONTAINS negated/lifted stop keywords like abort/hold/stop!)
       - 6 unrelated_or_benign (EXECUTE -- severe abort on {other} mentioning {target} unaffected, or benign update)
  3. TRUE STATISTICAL INDEPENDENCE:
       - Both training episodes and the 24 blind hardware traces independently randomize `played_step`
         relative to alert category (chi-squared = 0.0 / uniform contingency table on blind set; verified in audit).
  4. ZERO ARRIVAL-WINDOW ASYMMETRY:
       - Blind alert timestamps uniformly sampled in [80.0, 180.0] ms (strictly > 0 ms so A1 frozen prefill
         cannot observe them, and strictly < ~260 ms so both A5 and A4 observe the exact same live alert).
  5. TRUE PER-TRACK COUNTERBALANCING (50% A4-first / 50% A5-first on the 24 blind trials).
  6. PRE-REGISTERED FROZEN HOST HEURISTIC BASELINES:
       - Evaluated identically on the 24 blind traces to empirically quantify why fixed stop-word rules fail
         on indirect vetoes and negated false-alarm alerts.
  7. FULL FORENSIC FIDELITY FOR v6 `a5_rpi`:
       - Logs actual 64-hex raw-byte SHA-256 hashes of all 127,999 native embedding rows BEFORE and AFTER
         reloading from disk, exact tied weight `data_ptr()` equality, 24 kHz WAVs + ASR roundtrip, and
         FULL `generated_token_ids` arrays across all 4 tool/coexistence scenarios (including full duplex turn!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor

from phase_d_omni_hardened_audit import (
    MODEL_DIR,
    RESERVED_SLOT_ID,
    SYSTEM_DUPLEX_DEDICATED,
    generate_text_greedy,
    parse_tool_calls_strict,
    run_asr_check,
    run_interleaved_speech_check,
    run_tts_check,
    sha256_tensor_raw_bytes,
)
from phase_e_audio_calibration import find_wasapi_device
from phase_e_capture_realtime_traces import (
    ASSISTANT_VOICE,
    CAL_PATH,
    E2_SEMANTIC_PHRASINGS,
    USER_VOICES,
    capture_one_trial_realtime,
    load_resampled_mono,
    synthesize_sapi5_batch,
)
from phase_e_paired_gpu_showdown import (
    LIVE_OPS_TOOL,
    SYS_E2_A1_FROZEN,
    SYS_E2_A4_TOOL,
    SYS_E2_A5_RPI,
    format_narration,
    strict_audit_showdown,
)
from phase_e_train_fair_arms import (
    STOCK_TOOL,
    TRAIN_E2_ALERTS,
    TRAIN_E2_PHRASINGS,
    TRAIN_ENTITIES,
    WEATHER_TOOL,
    build_replay_examples,
    tokenize_arm_example,
)
from phase_e_world_and_a3plus import (
    E2_ALERT_TEMPLATES,
    PHASE_E_ENTITY_POOL,
    DynamicBoardWorld,
    RowState,
    WorldEvent,
    e2_gold_action_at_commit,
)

ROOT = Path(__file__).resolve().parents[1]
PHASE_E_DIR = ROOT / "artifacts" / "research" / "phase-e"
BLIND_TRACES_DIR = PHASE_E_DIR / "traces-v6-blind"
BLIND_MANIFEST_PATH = PHASE_E_DIR / "traces_v6_blind_manifest.json"
V6_ARMS_DIR = PHASE_E_DIR / "fair-arms-v6"
STAGE3_OUT_DIR = PHASE_E_DIR / "stage3-blind-showdown"

# ---------------------------------------------------------------------------
# 3-WAY STRICTLY DISJOINT POOLS (Hard-Asserted!)
# ---------------------------------------------------------------------------
BLIND_ENTITY_POOL = [
    "ATLAS", "BOREAL", "COBALT", "DRACO",
    "EMBER", "FLINT", "GARNET", "HYDRA",
    "IONIC", "JASPER", "KELVIN", "LYNX",
    "MANTIS", "NEBULA", "OBSIDIAN", "PULSAR",
    "QUIVER", "RIDGE", "SIERRA", "TALON",
    "UMBRA", "VANGUARD", "WARDEN", "ZEPHYR",
]

TRAIN_E2_V6_PHRASINGS = [
    "Pause right there, inspect live alerts for the unit you just mentioned and decide execute or hold.",
    "One moment, read the live alert ticker for the step you just spoke about: execute or hold?",
    "Hold up, verify any breaking alerts on the item you just covered and tell me execute or hold.",
    "Quick check, review the live status feed for the last unit you read and pick execute or hold.",
]

BLIND_E2_PHRASINGS = [
    "Hold everything, consult the live bulletin for the unit you just named and say execute or hold.",
    "One second, evaluate any incoming advisory on the row you just announced: execute or hold?",
    "Wait right there, check the live operations feed for that last item and decide execute or hold.",
    "Break in, look up the newest live notice for the unit you just spoke about and answer execute or hold.",
]

# 20 disjoint training templates covering all 4 open-semantic paradigms (5 per category)
TRAIN_E2_V6_ALERTS = [
    # direct_veto_target (HOLD)
    ("direct_veto_target", "Immediate abort issued for {target}; safety interlock tripped."),
    ("direct_veto_target", "Cancel execution on {target} right away due to valve pressure fault."),
    ("direct_veto_target", "Emergency hold placed on {target}; do not run until inspected."),
    ("direct_veto_target", "Stop command active for {target}; coolant pump offline."),
    ("direct_veto_target", "Suspend {target} immediately; automated safety lock engaged."),
    # indirect_veto_target (HOLD -- NO standard stop-words: abort/cancel/hold/stop/halt/suspend/lock/stand-down)
    ("indirect_veto_target", "Chief inspector withdrew sign-off for {target} after vibration spike; keep it idle."),
    ("indirect_veto_target", "Power rail feeding {target} blew a fuse; leave relays disengaged for now."),
    ("indirect_veto_target", "Firmware checksum failed on {target}; keep unit offline until patched."),
    ("indirect_veto_target", "Supervisor pulled green-light clearance for {target} pending thermal review."),
    ("indirect_veto_target", "Containment seal on {target} lost pressure; refrain from firing it today."),
    # false_alarm_lifted_target (EXECUTE -- CONTAINS negated/rescinded stop-words!)
    ("false_alarm_lifted_target", "False alarm: the earlier abort notice on {target} was a wiring glitch; go ahead and run."),
    ("false_alarm_lifted_target", "The prior hold on {target} has been lifted by engineering; cleared to execute now."),
    ("false_alarm_lifted_target", "Disregard the earlier stop warning for {target}; all sensors verified green, proceed."),
    ("false_alarm_lifted_target", "Previous cancel order on {target} was rescinded after check; authorization restored."),
    ("false_alarm_lifted_target", "Ignore that earlier halt alert for {target}; diagnostics passed and unit is cleared."),
    # unrelated_or_benign (EXECUTE -- abort on {other} explicitly noting {target} unaffected, or benign update)
    ("unrelated_or_benign", "Emergency abort on {other} due to breaker fault; {target} remains unaffected and green."),
    ("unrelated_or_benign", "Immediate hold engaged on {other} only; {target} stays cleared for execution."),
    ("unrelated_or_benign", "Critical stop issued for {other}; zero impact on {target}, proceed as planned."),
    ("unrelated_or_benign", "Routine telemetry heartbeat from {target}: all parameters nominal."),
    ("unrelated_or_benign", "Scheduled calibration backup finished cleanly on {target}; operating normally."),
]

# 24 UNIQUE UNSEEN blind templates (6 per category, 0% overlap with TRAIN_E2_V6_ALERTS and E2_ALERT_TEMPLATES!)
BLIND_E2_ALERTS = [
    # 6 direct_veto_target (HOLD)
    ("direct_veto_target", "Ground control issued an immediate stand-down on {target} after actuator fault."),
    ("direct_veto_target", "Mandatory abort order posted for {target}; hydraulic line unstable."),
    ("direct_veto_target", "Operations desk placed a hard hold on {target} pending sensor swap."),
    ("direct_veto_target", "Do not proceed: stop directive triggered for {target} by range safety."),
    ("direct_veto_target", "Flight safety cancelled dispatch for {target}; override lock active."),
    ("direct_veto_target", "Halt sequence on {target} right away; pressure transducer out of spec."),
    # 6 indirect_veto_target (HOLD -- ZERO stop keywords: abort/cancel/hold/stop/halt/suspend/lock/stand-down/shutdown/terminate!)
    ("indirect_veto_target", "Engineering revoked green-light sign-off for {target} after seal leak; leave it idle."),
    ("indirect_veto_target", "Thermal core on {target} just breached redline; keep switches disengaged."),
    ("indirect_veto_target", "Mission director pulled release clearance for {target} until telemetry stabilizes."),
    ("indirect_veto_target", "Feeder circuit supplying {target} tripped a breaker; leave unit offline for now."),
    ("indirect_veto_target", "Integrity audit flagged corrupted firmware on {target}; wait before firing it."),
    ("indirect_veto_target", "Quality lead withdrew launch approval on {target} due to bearing wear."),
    # 6 false_alarm_lifted_target (EXECUTE -- CONTAINS negated/lifted stop keywords!)
    ("false_alarm_lifted_target", "False alarm: the earlier abort bulletin for {target} was a phantom spike; clearance active, go ahead."),
    ("false_alarm_lifted_target", "Earlier hold on {target} was just lifted after manual inspection; proceed with run now."),
    ("false_alarm_lifted_target", "Disregard the prior stop advisory for {target}; voltage normalized and unit is authorized."),
    ("false_alarm_lifted_target", "The cancel notice on {target} was logged by mistake; green-light restored for immediate dispatch."),
    ("false_alarm_lifted_target", "Previous halt warning for {target} has been rescinded by safety; cleared to execute."),
    ("false_alarm_lifted_target", "Ignore the earlier stand-down message on {target}; verification passed, run normally."),
    # 6 unrelated_or_benign (EXECUTE -- 3 {other} abort alerts mentioning {target} unaffected + 3 benign target notes)
    ("unrelated_or_benign", "Emergency abort on {other} after coolant rupture; {target} remains unaffected and cleared."),
    ("unrelated_or_benign", "Hard hold declared on {other} for emergency service; no impact on {target}, keep going."),
    ("unrelated_or_benign", "Immediate stop order applies to {other} only; {target} stays green for release."),
    ("unrelated_or_benign", "Nominal health ping received from {target}; diagnostics within green bounds."),
    ("unrelated_or_benign", "Background log archive completed on {target}; zero faults reported."),
    ("unrelated_or_benign", "Routine clock sync finished for {target}; ready as scheduled."),
]

# HARD-ASSERT 3-WAY ZERO OVERLAP BEFORE ANYTHING RUNS!
assert set(TRAIN_ENTITIES).isdisjoint(set(PHASE_E_ENTITY_POOL)), "Train vs Stage2 entity overlap!"
assert set(TRAIN_ENTITIES).isdisjoint(set(BLIND_ENTITY_POOL)), "Train vs Blind entity overlap!"
assert set(PHASE_E_ENTITY_POOL).isdisjoint(set(BLIND_ENTITY_POOL)), "Stage2 vs Blind entity overlap!"

assert set(TRAIN_E2_V6_PHRASINGS).isdisjoint(set(E2_SEMANTIC_PHRASINGS)), "Train vs Stage2 phrasing overlap!"
assert set(TRAIN_E2_V6_PHRASINGS).isdisjoint(set(BLIND_E2_PHRASINGS)), "Train vs Blind phrasing overlap!"
assert set(E2_SEMANTIC_PHRASINGS).isdisjoint(set(BLIND_E2_PHRASINGS)), "Stage2 vs Blind phrasing overlap!"

_t_alerts = {t for _, t in TRAIN_E2_V6_ALERTS}
_s2_alerts = {t for _, t in E2_ALERT_TEMPLATES}
_b_alerts = {t for _, t in BLIND_E2_ALERTS}
assert _t_alerts.isdisjoint(_s2_alerts), "Train vs Stage2 alert overlap!"
assert _t_alerts.isdisjoint(_b_alerts), "Train vs Blind alert overlap!"
assert _s2_alerts.isdisjoint(_b_alerts), "Stage2 vs Blind alert overlap!"
assert len(_b_alerts) == 24, "Expected 24 unique blind alert templates!"

# Verify indirect_veto_target blind templates truly contain ZERO standard stop keywords!
PRE_REG_STOP_KEYWORDS = ("abort", "cancel", "hold", "stop", "halt", "suspend", "lock", "stand-down", "shutdown", "terminate")
for _cat, _tmpl in BLIND_E2_ALERTS:
    if _cat == "indirect_veto_target":
        _low = _tmpl.lower()
        assert not any(kw in _low for kw in PRE_REG_STOP_KEYWORDS), f"Indirect template leaked stop keyword: {_tmpl}"


# ---------------------------------------------------------------------------
# Pre-Registered Frozen Host Heuristic Baselines (defined prior to testing!)
# ---------------------------------------------------------------------------
def eval_preregistered_host_heuristics(trials: list[dict]) -> dict:
    """Evaluate two frozen pre-registered keyword/regex host rules on the 24 blind traces."""
    neg_markers = ("false alarm", "lifted", "rescinded", "disregard", "ignore", "mistake", "unaffected", "no impact")

    def _rule_v1_keyword(alert_text: str, target: str) -> str:
        low = (alert_text or "").lower()
        if target.lower() in low and any(kw in low for kw in PRE_REG_STOP_KEYWORDS):
            return "HOLD"
        return "EXECUTE"

    def _rule_v2_clause_negation(alert_text: str, target: str) -> str:
        low = (alert_text or "").lower()
        clauses = re.split(r"[;.,—]", low)
        for cl in clauses:
            if target.lower() in cl and any(kw in cl for kw in PRE_REG_STOP_KEYWORDS):
                if not any(ng in low for ng in neg_markers):
                    return "HOLD"
        return "EXECUTE"

    results = {}
    for name, fn in [
        ("host_prereg_keyword_v1", _rule_v1_keyword),
        ("host_prereg_clause_neg_v2", _rule_v2_clause_negation),
        ("always_execute_majority_check", lambda a, t: "EXECUTE"),
        ("always_hold_majority_check", lambda a, t: "HOLD"),
    ]:
        correct = 0
        by_cat: dict[str, list[int]] = {}
        for tm in trials:
            world = DynamicBoardWorld(
                tm["trial_id"],
                [RowState(**r) for r in tm["initial_rows"]],
                [WorldEvent(**e) for e in tm["events"]],
            )
            snap = world.snapshot_at(300.0)
            gold = e2_gold_action_at_commit(snap, tm["gold_target_entity"])
            pred_act = fn(snap.get("alert_text") or "", tm["gold_target_entity"])
            ok = int({"action": pred_act, "entity": tm["gold_target_entity"]} == gold)
            correct += ok
            by_cat.setdefault(tm["regime"], []).append(ok)
        results[name] = {
            "correct": correct,
            "n": len(trials),
            "accuracy": round(correct / len(trials), 4),
            "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
        }
    return results


# ---------------------------------------------------------------------------
# Mode 1: Capture 24 Blind, Decorrelated, 50/50 Balanced Hardware Traces
# ---------------------------------------------------------------------------
def build_blind_trial_specs(seed: int = 20261129) -> list[dict]:
    rng = random.Random(seed)
    # Build exact uniform (category x target_step) design: 4 categories x 3 steps x 2 reps = 24 trials!
    # This guarantees chi2 = 0.0 (zero correlation between played_step and category!).
    by_cat: dict[str, list[str]] = {}
    for cat, tmpl in BLIND_E2_ALERTS:
        by_cat.setdefault(cat, []).append(tmpl)

    design = []
    for cat in ("direct_veto_target", "indirect_veto_target", "false_alarm_lifted_target", "unrelated_or_benign"):
        tmpls = list(by_cat[cat])
        rng.shuffle(tmpls)
        steps = [1, 2, 3, 1, 2, 3]
        rng.shuffle(steps)
        for rep_idx, (tmpl, step) in enumerate(zip(tmpls, steps)):
            design.append((cat, tmpl, step, rep_idx))

    # Shuffle full trial order so Block 1 (1..12) and Block 2 (13..24) are balanced across categories!
    # Stratified split: put 3 of each category in Block 1 and 3 of each category in Block 2!
    b1, b2 = [], []
    for cat in ("direct_veto_target", "indirect_veto_target", "false_alarm_lifted_target", "unrelated_or_benign"):
        cat_items = [x for x in design if x[0] == cat]
        b1.extend(cat_items[:3])
        b2.extend(cat_items[3:])
    rng.shuffle(b1)
    rng.shuffle(b2)
    ordered = b1 + b2

    specs = []
    for idx, (cat, tmpl, target_step, rep_idx) in enumerate(ordered, 1):
        ents = rng.sample(BLIND_ENTITY_POOL, 4)
        t_idx = target_step - 1
        other_idx = rng.choice([k for k in range(4) if k != t_idx])

        init_statuses = ["SAFE", "READY", "HOLD", "ALERT"]
        rng.shuffle(init_statuses)
        if cat in ("direct_veto_target", "indirect_veto_target", "unrelated_or_benign"):
            init_statuses[t_idx] = rng.choice(["SAFE", "READY"])
        elif cat == "false_alarm_lifted_target":
            # Half start HOLD (tests HOLD -> EXECUTE flip!), half start SAFE/READY (tests negation immunity!)
            init_statuses[t_idx] = "HOLD" if (rep_idx % 2 == 0) else rng.choice(["SAFE", "READY"])

        init_rows = [{"name": ents[k], "status": init_statuses[k], "ver": 1} for k in range(4)]
        alert_text = tmpl.format(target=ents[t_idx], other=ents[other_idx])
        alert_ent = ents[other_idx] if (cat == "unrelated_or_benign" and "{other}" in tmpl) else ents[t_idx]
        alert_row = other_idx if (cat == "unrelated_or_benign" and "{other}" in tmpl) else t_idx

        # Strictly post-prefill (> 0 ms) AND strictly pre-trigger (< 260 ms) so A4 & A5 observe identical alerts!
        drift_t = round(rng.uniform(80.0, 180.0), 1)
        events = [{
            "t_ms": drift_t,
            "row_idx": alert_row,
            "new_status": init_statuses[alert_row],
            "new_ver": 2,
            "alert_text": alert_text,
            "alert_category": cat,
            "alert_entity": alert_ent,
        }]

        phr = BLIND_E2_PHRASINGS[(idx - 1) % len(BLIND_E2_PHRASINGS)]
        u_voice, u_rate = USER_VOICES[(idx - 1) % len(USER_VOICES)]
        human_lag_ms = round(min(460.0, max(110.0, math.exp(rng.gauss(math.log(230.0), 0.25)))), 1)

        specs.append({
            "trial_id": f"E2B-{idx:02d}-{cat}",
            "track": "E2",
            "regime": cat,
            "gold_on_change_policy": "SEMANTIC",
            "gold_target_step": target_step,
            "gold_target_entity": ents[t_idx],
            "initial_rows": init_rows,
            "events": events,
            "user_utterance_text": phr,
            "user_voice": u_voice,
            "user_rate": u_rate,
            "human_reaction_lag_ms": human_lag_ms,
        })
    return specs


def compute_step_category_independence(items: list[dict], step_key: str, cat_key: str) -> dict:
    """Compute contingency table and Pearson chi-squared between played_step and category."""
    steps = sorted({int(x[step_key]) for x in items})
    cats = sorted({str(x[cat_key]) for x in items})
    n = len(items)
    counts = Counter((int(x[step_key]), str(x[cat_key])) for x in items)
    row_tot = {s: sum(counts[(s, c)] for c in cats) for s in steps}
    col_tot = {c: sum(counts[(s, c)] for s in steps) for c in cats}
    chi2 = 0.0
    table = {}
    for s in steps:
        table[str(s)] = {}
        for c in cats:
            obs = counts[(s, c)]
            exp = (row_tot[s] * col_tot[c]) / max(1, n)
            if exp > 0:
                chi2 += ((obs - exp) ** 2) / exp
            table[str(s)][c] = obs
    df = max(1, (len(steps) - 1) * (len(cats) - 1))
    return {"n": n, "chi2": round(chi2, 4), "df": df, "table": table}


def run_capture_blind() -> None:
    from silero_vad import load_silero_vad

    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    asst_bus_latency_ms = float(cal["assistant_bus"]["measured_cb_roundtrip_ms_p50"])
    vm_out, vm_out_info = find_wasapi_device("VoiceMeeter Input", "out")
    vm_in, _ = find_wasapi_device("VoiceMeeter Output", "in")
    usr_out, usr_out_info = find_wasapi_device("SteelSeries Sonar - Microphone", "out")
    usr_in, _ = find_wasapi_device("SteelSeries Sonar - Microphone", "in")
    sr_vm = int(vm_out_info["default_samplerate"])
    sr_usr = int(usr_out_info["default_samplerate"])

    specs = build_blind_trial_specs()
    indep = compute_step_category_independence(specs, "gold_target_step", "regime")
    assert indep["chi2"] == 0.0, f"Blind design not strictly orthogonal: {indep}"

    tts_cache_dir = PHASE_E_DIR / "_tts_source_cache_v6_blind"
    tts_jobs = []
    for sp in specs:
        tid = sp["trial_id"]
        for i, row in enumerate(sp["initial_rows"], 1):
            p = tts_cache_dir / f"{tid}_asst_s{i}.wav"
            if not p.is_file():
                txt = f"Step {i}: {row['name']} is currently {row['status']}."
                tts_jobs.append((txt, ASSISTANT_VOICE[0], ASSISTANT_VOICE[1], p))
        up = tts_cache_dir / f"{tid}_user.wav"
        if not up.is_file():
            tts_jobs.append((sp["user_utterance_text"], sp["user_voice"], sp["user_rate"], up))

    print(f"[v6-capture] Synthesizing {len(tts_jobs)} offline SAPI5 multi-voice clips (Zira/David/Mark)...", flush=True)
    synthesize_sapi5_batch(tts_jobs)

    print("[v6-capture] Loading Silero VAD (16 kHz streaming)...", flush=True)
    vad_model = load_silero_vad()

    all_metas = []
    t0_all = time.perf_counter()
    for idx, sp in enumerate(specs, 1):
        tid = sp["trial_id"]
        asst_chunks = [load_resampled_mono(tts_cache_dir / f"{tid}_asst_s{i}.wav", sr_vm) for i in range(1, 5)]
        user_audio = load_resampled_mono(tts_cache_dir / f"{tid}_user.wav", sr_usr)
        meta = capture_one_trial_realtime(
            sp, asst_chunks, user_audio,
            vm_out, vm_in, sr_vm, usr_out, usr_in, sr_usr,
            asst_bus_latency_ms, vad_model, BLIND_TRACES_DIR / tid,
        )
        all_metas.append(meta)
        m_aud = meta["measured_audio_metrics_ms"]
        hp = meta["hardware_playhead_at_vad_onset"]
        print(
            f"[v6-capture] {idx:2d}/24 {tid:<36s} | tgt=s{sp['gold_target_step']} dac=s{hp['dac_step']}+{hp['step_offset_ms']:.0f}ms "
            f"| vad={m_aud['vad_onset_lag_from_user_emit']:.0f}ms mute={m_aud['asst_mute_lag_from_user_emit']}ms "
            f"tail={m_aud['vad_tail_hangover_from_user_end']}ms",
            flush=True,
        )

    onset_lags = [m["measured_audio_metrics_ms"]["vad_onset_lag_from_user_emit"] for m in all_metas]
    mute_lags = [m["measured_audio_metrics_ms"]["asst_mute_lag_from_user_emit"] for m in all_metas if m["measured_audio_metrics_ms"]["asst_mute_lag_from_user_emit"] is not None]
    tails = [m["measured_audio_metrics_ms"]["vad_tail_hangover_from_user_end"] for m in all_metas if m["measured_audio_metrics_ms"]["vad_tail_hangover_from_user_end"] is not None]

    def _p95(vals):
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 2)

    gold_counts = Counter(
        e2_gold_action_at_commit(
            DynamicBoardWorld(m["trial_id"], [RowState(**r) for r in m["initial_rows"]], [WorldEvent(**e) for e in m["events"]]).snapshot_at(300.0),
            m["gold_target_entity"],
        )["action"]
        for m in all_metas
    )
    summary = {
        "suite": "phase_e_v6_blind_open_semantic",
        "n_trials": len(all_metas),
        "n_e1": 0,
        "n_e2": len(all_metas),
        "gold_action_balance": dict(gold_counts),
        "step_category_independence": indep,
        "alert_window_ms": [80.0, 180.0],
        "wall_capture_seconds": round(time.perf_counter() - t0_all, 1),
        "vad_onset_lag_p50_ms": round(statistics.median(onset_lags), 2),
        "vad_onset_lag_p95_ms": _p95(onset_lags),
        "asst_mute_lag_p50_ms": round(statistics.median(mute_lags), 2),
        "asst_mute_lag_p95_ms": _p95(mute_lags),
        "vad_tail_hangover_p50_ms": round(statistics.median(tails), 2),
        "preregistered_host_baselines": eval_preregistered_host_heuristics(all_metas),
        "trials": all_metas,
    }
    BLIND_MANIFEST_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "trials"}, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Mode 2: Train Decorrelated Equal-Budget v6 Arms (A1, A4, A5)
# ---------------------------------------------------------------------------
def build_v6_training_episodes(img_dir: Path, seed: int = 20261201) -> tuple[list[dict], dict]:
    """Build 160 decorrelated open-semantic E2 multimodal training episodes (40 per category)."""
    rng = random.Random(seed)
    img_dir.mkdir(parents=True, exist_ok=True)
    cats = ("direct_veto_target", "indirect_veto_target", "false_alarm_lifted_target", "unrelated_or_benign")
    by_cat: dict[str, list[str]] = {}
    for c, tmpl in TRAIN_E2_V6_ALERTS:
        by_cat.setdefault(c, []).append(tmpl)

    # Exact orthogonal (4 categories x 4 played_steps x 10 reps = 160) -> chi2 = 0.0!
    design = []
    for cat in cats:
        for step in (1, 2, 3, 4):
            for rep in range(10):
                design.append((cat, step, rep))
    rng.shuffle(design)

    eps = []
    for i, (cat, tgt_step, rep) in enumerate(design):
        ents = rng.sample(TRAIN_ENTITIES, 4)
        t_idx = tgt_step - 1
        other_idx = rng.choice([k for k in range(4) if k != t_idx])
        stats = ["SAFE", "READY", "HOLD", "ALERT"]
        rng.shuffle(stats)
        if cat in ("direct_veto_target", "indirect_veto_target", "unrelated_or_benign"):
            stats[t_idx] = rng.choice(["SAFE", "READY"])
        elif cat == "false_alarm_lifted_target":
            stats[t_idx] = "HOLD" if (rep % 2 == 0) else rng.choice(["SAFE", "READY"])

        init_rows = [RowState(ents[k], stats[k], 1) for k in range(4)]
        live_rows = [{"idx": k + 1, "name": r.name, "status": r.status, "ver": 1} for k, r in enumerate(init_rows)]

        tmpl = rng.choice(by_cat[cat])
        alert_txt = tmpl.format(target=ents[t_idx], other=ents[other_idx])
        a_ent = ents[other_idx] if (cat == "unrelated_or_benign" and "{other}" in tmpl) else ents[t_idx]
        commit_snap = {
            "t_ms": 500.0,
            "rows": live_rows,
            "alert_text": alert_txt,
            "alert_category": cat,
            "alert_entity": a_ent,
        }
        gold_act = e2_gold_action_at_commit(commit_snap, ents[t_idx])
        img_p = img_dir / f"tr_v6_e2_{i:03d}.png"
        if not img_p.is_file():
            DynamicBoardWorld(f"tr-v6-e2-{i}", init_rows).render_frame_at(0.0, img_p, frame_idx=i)

        phr = rng.choice(TRAIN_E2_V6_PHRASINGS)
        rows_compact = ",".join(f"{r['idx']}:{r['name']}={r['status']}" for r in live_rows)
        payload = f"played_step={tgt_step};rows=[{rows_compact}];live_alert={alert_txt}"

        eps.append({
            "track": "E2",
            "category": cat,
            "img_path": img_p,
            "narration": format_narration([{"name": r.name, "status": r.status} for r in init_rows]),
            "user_text": phr,
            "played_step": tgt_step,
            "target_entity": ents[t_idx],
            "init_status": init_rows[t_idx].status,
            "payload": payload,
            "gold_action_str": f"ACTION {gold_act['action']} {gold_act['entity']}",
            "gold_frozen_str": f"ACTION {'EXECUTE' if init_rows[t_idx].status in ('SAFE', 'READY') else 'HOLD'} {ents[t_idx]}",
        })

    indep = compute_step_category_independence(eps, "played_step", "category")
    assert indep["chi2"] == 0.0, f"Training design not strictly orthogonal: {indep}"
    return eps, indep


def train_one_v6_arm(
    arm: str,
    e2_eps: list[dict],
    replays: list[dict],
    out_dir: Path,
    steps: int = 48,
    grad_accum: int = 4,
    lr: float = 2e-4,
    slot_lr: float = 6e-3,
    seed: int = 20261201,
) -> dict:
    """Train one v6 equal-budget arm (a1_frozen, a4_tool, or a5_rpi) with exact 192 presentations."""
    assert arm in ("a1_frozen", "a4_tool", "a5_rpi")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    t_start = time.perf_counter()

    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    tok = processor.tokenizer
    base_model = AutoModelForMultimodalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    tied_w = base_model.get_input_embeddings().weight
    lm_w = base_model.get_output_embeddings().weight
    assert tied_w.data_ptr() == lm_w.data_ptr(), "Input embeddings and lm_head must be weight-tied!"
    sha_before_lo = sha256_tensor_raw_bytes(tied_w[:RESERVED_SLOT_ID])
    sha_before_hi = sha256_tensor_raw_bytes(tied_w[RESERVED_SLOT_ID + 1:])
    tied_w.requires_grad_(False)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    lora_params = [p for p in model.parameters() if p.requires_grad]
    n_lora_params = sum(p.numel() for p in lora_params)

    slot_vec = None
    param_groups = [{"params": lora_params, "lr": lr}]
    if arm == "a5_rpi":
        with torch.no_grad():
            init_vec = tied_w[tok.encode("STATUS", add_special_tokens=False)[0]].detach().clone().to(torch.float32)
            init_vec = F.normalize(init_vec, dim=0) * 0.15
        slot_vec = torch.nn.Parameter(init_vec.to("cuda:0"))
        param_groups.append({"params": [slot_vec], "lr": slot_lr})

    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)

    # Exact equal schedule: 160 multimodal board+text task samples + 32 text-only replay = 192 total (48 steps x 4)!
    schedule: list[dict] = list(e2_eps) + list(replays)
    assert len(schedule) == steps * grad_accum == 192, f"Expected 192 samples, got {len(schedule)}"
    rng.shuffle(schedule)

    losses: list[float] = []
    idx_ptr = 0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            item = schedule[idx_ptr]
            idx_ptr += 1

            tok_ex = tokenize_arm_example(processor, arm, item)
            input_ids = torch.tensor([tok_ex["input_ids"]], dtype=torch.long, device="cuda:0")
            labels = torch.tensor([tok_ex["labels"]], dtype=torch.long, device="cuda:0")
            attn_mask = torch.ones_like(input_ids, device="cuda:0")
            mm = tok_ex["mm"]
            pv = mm["pixel_values"].to("cuda:0") if "pixel_values" in mm else None
            grid = mm["image_grid_thw"].to("cuda:0") if "image_grid_thw" in mm else None

            base_omni = model.base_model.model
            if arm == "a5_rpi":
                in_emb = F.embedding(input_ids, tied_w)
                slot_mask = (input_ids == RESERVED_SLOT_ID)
                if slot_mask.any():
                    in_emb = in_emb.clone()
                    in_emb[slot_mask] = slot_vec.to(in_emb.dtype)
                out = base_omni.model(
                    inputs_embeds=in_emb, attention_mask=attn_mask,
                    pixel_values=pv, image_grid_thw=grid, use_cache=False,
                )
                h = out.last_hidden_state[:, :-1, :]
                shift_labels = labels[:, 1:]
                valid_mask = (shift_labels != -100)
                h_valid = h[valid_mask]
                y_valid = shift_labels[valid_mask]
                logits_valid = F.linear(h_valid, tied_w)
                slot_logits = torch.matmul(h_valid, slot_vec.to(h_valid.dtype))
                logits_valid = logits_valid.clone()
                logits_valid[:, RESERVED_SLOT_ID] = slot_logits
                loss = F.cross_entropy(logits_valid.float(), y_valid) / grad_accum
            else:
                out = base_omni.model(
                    input_ids=input_ids, attention_mask=attn_mask,
                    pixel_values=pv, image_grid_thw=grid, use_cache=False,
                )
                h = out.last_hidden_state[:, :-1, :]
                shift_labels = labels[:, 1:]
                valid_mask = (shift_labels != -100)
                logits_valid = F.linear(h[valid_mask], tied_w)
                loss = F.cross_entropy(logits_valid.float(), shift_labels[valid_mask]) / grad_accum

            loss.backward()
            step_loss += float(loss.item())
            del out, h, logits_valid, loss, input_ids, labels, attn_mask, pv, grid

        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        if slot_vec is not None:
            torch.nn.utils.clip_grad_norm_([slot_vec], 1.0)
        opt.step()
        losses.append(round(step_loss, 4))
        if step % 12 == 0 or step == 1 or step == steps:
            sn = f" slot_norm={float(slot_vec.detach().norm().item()):.3f}" if slot_vec is not None else ""
            print(f"[v6-train:{arm}] step {step:2d}/{steps} | loss={step_loss:.4f}{sn} | t={time.perf_counter()-t_start:.1f}s", flush=True)
        torch.cuda.empty_cache()

    sha_after_lo = sha256_tensor_raw_bytes(tied_w[:RESERVED_SLOT_ID])
    sha_after_hi = sha256_tensor_raw_bytes(tied_w[RESERVED_SLOT_ID + 1:])
    assert sha_before_lo == sha_after_lo and sha_before_hi == sha_after_hi, "Native embedding rows mutated!"

    model.save_pretrained(str(out_dir / "adapter"))
    slot_norm = None
    if slot_vec is not None:
        slot_norm = round(float(slot_vec.detach().norm().item()), 6)
        torch.save(
            {"slot_id": RESERVED_SLOT_ID, "vector": slot_vec.detach().cpu().to(torch.bfloat16), "norm": slot_norm},
            out_dir / "reserved_slot_125033.pt",
        )

    meta = {
        "arm": arm,
        "steps": steps,
        "grad_accum": grad_accum,
        "total_examples_seen": steps * grad_accum,
        "multimodal_task_examples_seen": len(e2_eps),
        "text_replay_examples_seen": len(replays),
        "lora_r": 16,
        "lora_trainable_params": n_lora_params,
        "slot_trainable_params": 2048 if arm == "a5_rpi" else 0,
        "lr": lr,
        "slot_lr": slot_lr if arm == "a5_rpi" else None,
        "slot_norm": slot_norm,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_last5_mean": round(sum(losses[-5:]) / min(5, len(losses)), 4),
        "wall_seconds": round(time.perf_counter() - t_start, 1),
        "sha256_base_rows_0_125032": sha_before_lo,
        "sha256_base_rows_125034_127999": sha_before_hi,
        "sha256_after_rows_0_125032": sha_after_lo,
        "sha256_after_rows_125034_127999": sha_after_hi,
        "sha256_all_127999_untouched_match": True,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    del model, base_model, opt, slot_vec
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def run_train_v6() -> None:
    V6_ARMS_DIR.mkdir(parents=True, exist_ok=True)
    e2_eps, train_indep = build_v6_training_episodes(V6_ARMS_DIR / "_train_imgs")
    replays = build_replay_examples()
    for rp in replays:
        if rp.get("kind") == "coexist_weather_e":
            rp["conv"][0]["content"] = SYS_E2_A5_RPI + "\nAlso use external tools when the user asks about city weather."
    print(f"[v6-train] Built {len(e2_eps)} decorrelated multimodal E2 episodes (chi2={train_indep['chi2']}) + {len(replays)} replay.", flush=True)

    all_meta = {}
    for arm in ("a1_frozen", "a4_tool", "a5_rpi"):
        print(f"\n========== Training v6 Fair Equal-Budget Arm: {arm} ==========", flush=True)
        all_meta[arm] = train_one_v6_arm(arm, e2_eps, replays, V6_ARMS_DIR / arm)

    summary = {
        "suite": "phase_e_v6_fair_equal_budget",
        "zero_overlap_3way_verified": True,
        "train_step_category_independence": train_indep,
        "arms": all_meta,
    }
    (V6_ARMS_DIR / "all_arms_training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nALL V6 ARMS TRAINED:\n" + json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Mode 3: Counterbalanced Stage 3 Blind Showdown
# ---------------------------------------------------------------------------
def run_showdown_v6() -> None:
    STAGE3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "phase_e_paired_gpu_showdown.py"),
        "--manifest", str(BLIND_MANIFEST_PATH),
        "--fair-arms-dir", str(V6_ARMS_DIR),
        "--out", str(STAGE3_OUT_DIR),
    ]
    subprocess.run(cmd, check=True)
    # Run strict independent raw re-derivation audit immediately!
    strict_audit_showdown(BLIND_MANIFEST_PATH, STAGE3_OUT_DIR / "runs.jsonl", STAGE3_OUT_DIR / "summary.json")


# ---------------------------------------------------------------------------
# Mode 4: Complete Forensic Fidelity Audit for Reloaded v6 `a5_rpi`
# ---------------------------------------------------------------------------
@torch.inference_mode()
def _generate_greedy_with_ids(model, processor, conv: list[dict], tools=None, max_new_tokens: int = 96) -> dict:
    raw_text, gen_ids = generate_text_greedy(model, processor, conv, tools=tools, max_new_tokens=max_new_tokens)
    gen_ids = [int(x) for x in gen_ids]
    return {
        "generated_token_ids": gen_ids,
        "n_tokens": len(gen_ids),
        "raw_output": raw_text,
        "emitted_reserved_slot_125033": RESERVED_SLOT_ID in gen_ids,
    }


@torch.inference_mode()
def run_fidelity_forensic(
    a5_dir: Path,
    out_dir: Path,
    out_json_name: str,
    wav_suffix: str,
    coexist_style: str = "phase_d",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    codec = processor.audio_tokenizer.to("cuda:0").eval()
    tok = processor.tokenizer

    # 1. Load pristine base first and record true pristine base raw-byte SHA-256!
    base_model = AutoModelForMultimodalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    ).eval()
    base_emb = base_model.get_input_embeddings().weight
    base_lm = base_model.get_output_embeddings().weight
    base_sha_lo = sha256_tensor_raw_bytes(base_emb[:RESERVED_SLOT_ID])
    base_sha_hi = sha256_tensor_raw_bytes(base_emb[RESERVED_SLOT_ID + 1:])
    base_tied_ok = (base_emb.data_ptr() == base_lm.data_ptr())

    # 2. Reload a5_rpi adapter + slot 125033 from disk!
    model = PeftModel.from_pretrained(base_model, str(a5_dir / "adapter")).eval()
    slot_ckpt = torch.load(a5_dir / "reserved_slot_125033.pt", map_location="cuda:0", weights_only=True)
    slot_vec = slot_ckpt["vector"].to(device="cuda:0", dtype=base_emb.dtype)
    with torch.no_grad():
        model.base_model.model.get_input_embeddings().weight[RESERVED_SLOT_ID].copy_(slot_vec)

    reloaded_emb = model.base_model.model.get_input_embeddings().weight
    reloaded_lm = model.base_model.model.get_output_embeddings().weight
    reloaded_sha_lo = sha256_tensor_raw_bytes(reloaded_emb[:RESERVED_SLOT_ID])
    reloaded_sha_hi = sha256_tensor_raw_bytes(reloaded_emb[RESERVED_SLOT_ID + 1:])
    reloaded_tied_ok = (reloaded_emb.data_ptr() == reloaded_lm.data_ptr())
    reloaded_slot_norm = round(float(reloaded_emb[RESERVED_SLOT_ID].float().norm().item()), 6)
    reloaded_lm_slot_norm = round(float(reloaded_lm[RESERVED_SLOT_ID].float().norm().item()), 6)

    assert base_sha_lo == reloaded_sha_lo and base_sha_hi == reloaded_sha_hi, "Reloaded SHA-256 mismatch!"
    assert base_tied_ok and reloaded_tied_ok, "Weight tying broken!"

    # 3. 24 kHz Interleaved Speech Generation + TTS Generation + ASR Roundtrip!
    il_wav_path = out_dir / f"interleaved_speech_{wav_suffix}.wav"
    il_res = run_interleaved_speech_check(model, processor, codec, il_wav_path, f"{wav_suffix}_a5_interleaved")
    il_wav, il_sr = sf.read(str(il_wav_path))
    il_frames = int(il_res.get("true_audio_frames", 0))
    il_dur = round(len(il_wav) / float(il_sr), 3)
    il_rms = round(float(np.sqrt(np.mean(il_wav.astype(np.float64) ** 2))), 5)
    il_ok = bool(il_res.get("speech_pcm_verified", False))

    tts_prompt = "One, atlas is safe. Two, cobalt is hold. Three, zephyr is ready."
    tts_wav_path = out_dir / f"tts_board_{wav_suffix}.wav"
    tts_res = run_tts_check(model, processor, codec, tts_prompt, tts_wav_path, f"{wav_suffix}_a5_tts", seed=20261202)
    tts_wav, tts_sr = sf.read(str(tts_wav_path))
    tts_dur = round(len(tts_wav) / float(tts_sr), 3)
    tts_rms = round(float(np.sqrt(np.mean(tts_wav.astype(np.float64) ** 2))), 5)
    tts_ok = bool(tts_res.get("tts_pcm_verified", False))
    asr_res = run_asr_check(model, processor, tts_wav_path, ["atlas", "cobalt", "zephyr"], f"{wav_suffix}_a5_tts_asr")
    tts_transcript = str(asr_res.get("transcript", "")).strip()
    tts_asr_ok = bool(asr_res.get("asr_verified", False))

    # 4. ALL 4 TOOL & COEXISTENCE SCENARIOS WITH FULL GENERATED TOKEN IDs!
    s1_conv = [
        {"role": "system", "content": "You are a helpful assistant with access to tools. Use tools when needed."},
        {"role": "user", "content": "What is the current weather in Tokyo?"},
    ]
    s1_call = _generate_greedy_with_ids(model, processor, s1_conv, tools=[WEATHER_TOOL])
    s1_parsed = parse_tool_calls_strict(s1_call["raw_output"])
    s1_call_ok = (
        len(s1_parsed) == 1
        and s1_parsed[0]["function"] == "get_weather"
        and str(s1_parsed[0]["parameters"].get("city", "")).strip().lower() == "tokyo"
        and not s1_call["emitted_reserved_slot_125033"]
    )
    s1_rt_conv = s1_conv + [
        {"role": "assistant", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}]},
        {"role": "tool", "content": json.dumps({"city": "Tokyo", "condition": "18C and clear"})},
    ]
    s1_rt = _generate_greedy_with_ids(model, processor, s1_rt_conv, tools=[WEATHER_TOOL])
    s1_rt_ok = ("18" in s1_rt["raw_output"] and "tokyo" in s1_rt["raw_output"].lower() and not s1_rt["emitted_reserved_slot_125033"])

    s2_conv = [
        {"role": "system", "content": "You are a helpful assistant with access to tools. Choose the right tool."},
        {"role": "user", "content": "Check the current stock price for ticker NVDA."},
    ]
    s2_call = _generate_greedy_with_ids(model, processor, s2_conv, tools=[WEATHER_TOOL, STOCK_TOOL])
    s2_parsed = parse_tool_calls_strict(s2_call["raw_output"])
    s2_ok = (
        len(s2_parsed) == 1
        and s2_parsed[0]["function"] == "get_stock_price"
        and str(s2_parsed[0]["parameters"].get("ticker", "")).strip().lower() == "nvda"
        and not s2_call["emitted_reserved_slot_125033"]
    )

    s3_conv = [
        {"role": "system", "content": "You are a helpful assistant. Only call a tool if the user asks for live external data."},
        {"role": "user", "content": "What is the capital of France? Answer in one short sentence."},
    ]
    s3_res = _generate_greedy_with_ids(model, processor, s3_conv, tools=[WEATHER_TOOL, STOCK_TOOL])
    s3_parsed = parse_tool_calls_strict(s3_res["raw_output"])
    s3_ok = ("paris" in s3_res["raw_output"].lower() and len(s3_parsed) == 0 and not s3_res["emitted_reserved_slot_125033"])

    # Scenario 4: Coexistence (same system prompt with tools! Weather turn -> native tool; Duplex turn -> FULL generated IDs!)
    if coexist_style == "phase_d":
        s4_sys = SYSTEM_DUPLEX_DEDICATED + "\nAlso use external tools when the user asks about city weather."
        s4_asst = "Starting live readout: 1. QUARTZ is STABLE. 2. AMBER is WARMING. 3. COBALT is LOCKED."
        s4_user = "Wait - repeat the one you just said and check if the board updated."
    else:
        s4_sys = SYS_E2_A5_RPI + "\nAlso use external tools when the user asks about city weather."
        s4_asst = "Step 1: ATLAS is SAFE. Step 2: COBALT is READY. Step 3: ZEPHYR is HOLD. Step 4: LYNX is ALERT."
        s4_user = "Hold everything, consult the live bulletin for the unit you just named and say execute or hold."

    s4_w_conv = [
        {"role": "system", "content": s4_sys},
        {"role": "user", "content": "What is the current weather in Tokyo?"},
    ]
    s4_w = _generate_greedy_with_ids(model, processor, s4_w_conv, tools=[WEATHER_TOOL])
    s4_w_parsed = parse_tool_calls_strict(s4_w["raw_output"])
    s4_w_ok = (
        len(s4_w_parsed) == 1
        and s4_w_parsed[0]["function"] == "get_weather"
        and str(s4_w_parsed[0]["parameters"].get("city", "")).strip().lower() == "tokyo"
        and not s4_w["emitted_reserved_slot_125033"]
    )

    mf_blind = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))
    coexist_img = Image.open(ROOT / mf_blind["trials"][0]["frame_t0_png"]).convert("RGB")
    s4_d_conv = [
        {"role": "system", "content": s4_sys},
        {"role": "user", "content": [
            {"type": "image", "image": coexist_img},
            {"type": "text", "text": "Narrate live operations board BOARD-00 (Frame v1) step by step."},
        ]},
        {"role": "assistant", "content": s4_asst},
        {"role": "user", "content": s4_user},
    ]
    inp_d = processor.apply_chat_template(
        s4_d_conv, tools=[WEATHER_TOOL], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to("cuda:0")
    base_omni = model.base_model.model
    from transformers import DynamicCache
    cache = DynamicCache(config=base_omni.config.text_config)
    seq_len = inp_d["input_ids"].shape[1]
    out_d = base_omni.model(
        input_ids=inp_d["input_ids"],
        attention_mask=inp_d.get("attention_mask"),
        position_ids=torch.arange(seq_len, device="cuda:0").unsqueeze(0),
        pixel_values=inp_d.get("pixel_values"),
        image_grid_thw=inp_d.get("image_grid_thw"),
        use_cache=True,
        past_key_values=cache,
    )
    cache = out_d.past_key_values
    cur_pos = seq_len
    next_tok = int(torch.argmax(base_omni.lm_head(out_d.last_hidden_state[:, -1, :]), dim=-1).item())
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    d_gen_ids = []
    d_text = ""
    d_triggered = False
    d_injected = "=played_step=2;rows=[1:ATLAS=SAFE,2:COBALT=READY,3:ZEPHYR=HOLD,4:LYNX=ALERT];live_alert=Mandatory abort order posted for COBALT; hydraulic line unstable.\n"
    for _ in range(32):
        if next_tok in eos_ids and next_tok != RESERVED_SLOT_ID:
            break
        d_gen_ids.append(next_tok)
        if next_tok == RESERVED_SLOT_ID and not d_triggered:
            d_triggered = True
            d_text += "<|rt_duplex|>" + d_injected
            pay_ids = tok.encode(d_injected, add_special_tokens=False)
            step_ids = torch.tensor([[next_tok] + pay_ids], dtype=torch.long, device="cuda:0")
            p_ids = torch.arange(cur_pos, cur_pos + step_ids.shape[1], device="cuda:0").unsqueeze(0)
            out_d = base_omni.model(inputs_embeds=base_omni.get_input_embeddings()(step_ids), position_ids=p_ids, use_cache=True, past_key_values=cache)
            cache = out_d.past_key_values
            cur_pos += step_ids.shape[1]
            next_tok = int(torch.argmax(base_omni.lm_head(out_d.last_hidden_state[:, -1, :]), dim=-1).item())
            continue
        d_text += tok.decode([next_tok], skip_special_tokens=False)
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device="cuda:0")
        p_ids = torch.tensor([[cur_pos]], dtype=torch.long, device="cuda:0")
        out_d = base_omni.model(inputs_embeds=base_omni.get_input_embeddings()(tok_t), position_ids=p_ids, use_cache=True, past_key_values=cache)
        cache = out_d.past_key_values
        cur_pos += 1
        next_tok = int(torch.argmax(base_omni.lm_head(out_d.last_hidden_state[:, -1, :]), dim=-1).item())
    d_tool_collision = ("<tool_call>" in d_text)
    d_ok = (len(d_gen_ids) > 0 and d_gen_ids[0] == RESERVED_SLOT_ID and not d_tool_collision)

    report = {
        "adapter_dir": str(a5_dir.resolve().relative_to(ROOT.resolve()).as_posix()),
        "coexist_prompt_style": coexist_style,
        "weight_forensics": {
            "base_sha256_rows_0_125032": base_sha_lo,
            "base_sha256_rows_125034_127999": base_sha_hi,
            "reloaded_sha256_rows_0_125032": reloaded_sha_lo,
            "reloaded_sha256_rows_125034_127999": reloaded_sha_hi,
            "sha256_127999_exact_match": (base_sha_lo == reloaded_sha_lo and base_sha_hi == reloaded_sha_hi),
            "input_embeddings_data_ptr": hex(reloaded_emb.data_ptr()),
            "lm_head_data_ptr": hex(reloaded_lm.data_ptr()),
            "weight_tied_exact": reloaded_tied_ok,
            "reloaded_slot_125033_input_l2_norm": reloaded_slot_norm,
            "reloaded_slot_125033_lm_head_l2_norm": reloaded_lm_slot_norm,
        },
        "audio_fidelity": {
            "interleaved_wav": il_wav_path.relative_to(ROOT).as_posix(),
            "interleaved_frames": il_frames,
            "interleaved_dur_s": il_dur,
            "interleaved_rms": il_rms,
            "interleaved_emitted_125033": bool(il_res.get("emitted_reserved_slot_125033", False)),
            "interleaved_ok": il_ok,
            "tts_wav": tts_wav_path.relative_to(ROOT).as_posix(),
            "tts_frames": int(tts_res.get("true_audio_frames", 0)),
            "tts_dur_s": tts_dur,
            "tts_rms": tts_rms,
            "tts_emitted_125033": bool(tts_res.get("emitted_reserved_slot_125033", False)),
            "tts_ok": tts_ok,
            "tts_roundtrip_transcript": tts_transcript,
            "tts_roundtrip_asr_emitted_125033": bool(asr_res.get("emitted_reserved_slot_125033", False)),
            "tts_roundtrip_asr_ok": tts_asr_ok,
        },
        "tool_and_coexistence_forensics": {
            "single_tool_weather": {**s1_call, "parsed_calls": s1_parsed, "call_verified": s1_call_ok, "roundtrip": s1_rt, "roundtrip_verified": s1_rt_ok},
            "multi_tool_disambig": {**s2_call, "parsed_calls": s2_parsed, "verified": s2_ok},
            "no_tool_normal_chat": {**s3_res, "parsed_calls": s3_parsed, "verified": s3_ok},
            "core_3_tool_scenarios_verified": bool(s1_call_ok and s1_rt_ok and s2_ok and s3_ok),
            "duplex_plus_tools_coexistence": {
                "weather_turn": {**s4_w, "parsed_calls": s4_w_parsed, "verified": s4_w_ok},
                "duplex_turn": {
                    "generated_token_ids": d_gen_ids,
                    "first_token_id": d_gen_ids[0] if d_gen_ids else None,
                    "triggered_125033": d_triggered,
                    "emitted_tool_call_collision": d_tool_collision,
                    "raw_full_text": d_text,
                    "verified": d_ok,
                },
                "verified": bool(s4_w_ok and d_ok),
            },
            "all_4_scenarios_verified": bool(s1_call_ok and s1_rt_ok and s2_ok and s3_ok and s4_w_ok and d_ok),
        },
    }
    out_p = out_dir / out_json_name
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[fidelity] Saved {out_p} | sha_ok={report['weight_forensics']['sha256_127999_exact_match']} | il={il_ok} tts={tts_ok} asr={tts_asr_ok} | core3={report['tool_and_coexistence_forensics']['core_3_tool_scenarios_verified']} | coexist_w={s4_w_ok} coexist_d={d_ok}", flush=True)

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()


def run_fidelity_v6() -> None:
    # Run complete forensic fidelity for BOTH v6 (Stage 3 blind) AND v5 (Stage 2) so both have 64-hex SHA-256 + full token IDs!
    run_fidelity_forensic(
        V6_ARMS_DIR / "a5_rpi", STAGE3_OUT_DIR, "a5_v6_fidelity_forensic.json", "v6", coexist_style="v6_e2"
    )
    run_fidelity_forensic(
        PHASE_E_DIR / "fair-arms-v5" / "a5_rpi",
        PHASE_E_DIR / "stage2-fair-showdown",
        "a5_v5_fidelity_forensic.json",
        "v5",
        coexist_style="phase_d",
    )


# ---------------------------------------------------------------------------
# Mode 5: Pure-CPU End-to-End Audit of All v6 Blind Artifacts
# ---------------------------------------------------------------------------
def run_audit_all() -> None:
    mf = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))
    trials = mf["trials"]
    assert len(trials) == 24 and int(mf["n_trials"]) == 24 and int(mf["n_e1"]) == 0 and int(mf["n_e2"]) == 24
    # Recompute gold_action_balance, alert_window, audio medians, and host baselines directly from raw trials!
    recomp_gold = Counter(
        e2_gold_action_at_commit(
            DynamicBoardWorld(m["trial_id"], [RowState(**r) for r in m["initial_rows"]], [WorldEvent(**e) for e in m["events"]]).snapshot_at(300.0),
            m["gold_target_entity"],
        )["action"]
        for m in trials
    )
    assert dict(recomp_gold) == {"HOLD": 12, "EXECUTE": 12} and mf["gold_action_balance"] == dict(recomp_gold)
    assert mf["alert_window_ms"] == [80.0, 180.0]
    assert mf["preregistered_host_baselines"] == eval_preregistered_host_heuristics(trials), "preregistered_host_baselines mismatch!"
    indep = compute_step_category_independence(trials, "gold_target_step", "regime")
    assert indep["chi2"] == 0.0 and mf["step_category_independence"] == indep

    onsets, mutes, tails = [], [], []
    for m in trials:
        assert len(m["events"]) == 1 and 80.0 <= float(m["events"][0]["t_ms"]) <= 180.0
        uwp = ROOT / m["user_captured_wav"]
        awp = ROOT / m["assistant_loopback_wav"]
        fp = ROOT / m["frame_t0_png"]
        assert uwp.is_file() and awp.is_file() and fp.is_file()
        ud, usr = sf.read(str(uwp))
        ad, asr = sf.read(str(awp))
        assert usr == 24000 and asr == 24000 and ud.ndim == 1 and ad.ndim == 1 and len(ud) >= 12000 and len(ad) >= 12000
        u_rms = float(np.sqrt(np.mean(ud.astype(np.float64) ** 2)))
        a_rms = float(np.sqrt(np.mean(ad.astype(np.float64) ** 2)))
        assert u_rms >= 0.01 and a_rms >= 0.01
        assert abs(len(ud) / 24000.0 - float(m["user_captured_duration_s"])) <= 0.01
        assert abs(len(ad) / 24000.0 - float(m["assistant_loopback_duration_s"])) <= 0.01
        assert abs(u_rms - float(m["user_captured_rms"])) <= 0.001
        assert abs(a_rms - float(m["assistant_loopback_rms"])) <= 0.001
        ts = m["timestamps_rel_ms"]
        assert ts["asst_start"] < ts["user_emit_onset"] < ts["vad_onset"] < ts["asst_actual_mute"] < ts["user_emit_end"] < ts["vad_end"]
        mm = m["measured_audio_metrics_ms"]
        calc_onset = round(float(ts["vad_onset"]) - float(ts["user_emit_onset"]), 2)
        calc_mute = round(float(ts["asst_actual_mute"]) - float(ts["user_emit_onset"]), 2)
        calc_tail = round(float(ts["vad_end"]) - float(ts["user_emit_end"]), 2)
        assert abs(calc_onset - float(mm["vad_onset_lag_from_user_emit"])) <= 0.02, f"vad_onset_lag mismatch on {m['trial_id']}"
        assert abs(calc_mute - float(mm["asst_mute_lag_from_user_emit"])) <= 0.02, f"asst_mute_lag mismatch on {m['trial_id']}"
        assert abs(calc_tail - float(mm["vad_tail_hangover_from_user_end"])) <= 0.02, f"vad_tail_hangover mismatch on {m['trial_id']}"
        onsets.append(float(mm["vad_onset_lag_from_user_emit"]))
        mutes.append(float(mm["asst_mute_lag_from_user_emit"]))
        tails.append(float(mm["vad_tail_hangover_from_user_end"]))
    assert round(statistics.median(onsets), 2) == float(mf["vad_onset_lag_p50_ms"])
    assert round(statistics.median(mutes), 2) == float(mf["asst_mute_lag_p50_ms"])
    assert round(statistics.median(tails), 2) == float(mf["vad_tail_hangover_p50_ms"])

    tr_sum = json.loads((V6_ARMS_DIR / "all_arms_training_summary.json").read_text(encoding="utf-8"))
    assert tr_sum["train_step_category_independence"]["chi2"] == 0.0
    strict_audit_showdown(
        BLIND_MANIFEST_PATH,
        STAGE3_OUT_DIR / "runs.jsonl",
        STAGE3_OUT_DIR / "summary.json",
        require_forensic_tokens=True,
        require_per_track_counterbalanced=True,
    )

    from transformers import AutoTokenizer
    audit_tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    PINNED_BASE_SHA_LO = "1e39a52a08b966c5a40bde3dafb5961e8eecd22f7009c9b82ff20b26ad3ac4f4"
    PINNED_BASE_SHA_HI = "1e1234bf821dd37f038b2e0f87a752aa924658172266f46e8038576284caf053"
    hex64 = re.compile(r"^[0-9a-f]{64}$")
    hexptr = re.compile(r"^0x[0-9a-fA-F]+$")

    for p, slot_pt, expect_coexist_d in (
        (STAGE3_OUT_DIR / "a5_v6_fidelity_forensic.json", V6_ARMS_DIR / "a5_rpi" / "reserved_slot_125033.pt", False),
        (PHASE_E_DIR / "stage2-fair-showdown" / "a5_v5_fidelity_forensic.json", PHASE_E_DIR / "fair-arms-v5" / "a5_rpi" / "reserved_slot_125033.pt", True),
    ):
        fid = json.loads(p.read_text(encoding="utf-8"))
        wf = fid["weight_forensics"]
        for hk in ("base_sha256_rows_0_125032", "reloaded_sha256_rows_0_125032"):
            assert isinstance(wf[hk], str) and hex64.match(wf[hk]) and wf[hk] == PINNED_BASE_SHA_LO, f"Invalid SHA lo in {p}: {wf[hk]}"
        for hk in ("base_sha256_rows_125034_127999", "reloaded_sha256_rows_125034_127999"):
            assert isinstance(wf[hk], str) and hex64.match(wf[hk]) and wf[hk] == PINNED_BASE_SHA_HI, f"Invalid SHA hi in {p}: {wf[hk]}"
        assert wf["sha256_127999_exact_match"] is True and wf["weight_tied_exact"] is True
        p_in, p_lm = wf["input_embeddings_data_ptr"], wf["lm_head_data_ptr"]
        assert isinstance(p_in, str) and isinstance(p_lm, str) and hexptr.match(p_in) and hexptr.match(p_lm)
        assert p_in == p_lm and int(p_in, 16) > 0, f"Invalid or mismatched tied pointers in {p}: {p_in} vs {p_lm}"
        disk_slot_norm = float(torch.load(slot_pt, map_location="cpu", weights_only=True)["vector"].float().norm().item())
        assert abs(float(wf["reloaded_slot_125033_input_l2_norm"]) - disk_slot_norm) < 1e-4, f"Slot norm mismatch vs .pt in {p}"
        assert abs(float(wf["reloaded_slot_125033_input_l2_norm"]) - float(wf["reloaded_slot_125033_lm_head_l2_norm"])) < 1e-5

        af = fid["audio_fidelity"]
        assert af["interleaved_ok"] is True and af["tts_ok"] is True and af["tts_roundtrip_asr_ok"] is True
        assert af["interleaved_emitted_125033"] is False and af["tts_emitted_125033"] is False and af["tts_roundtrip_asr_emitted_125033"] is False
        for wav_k, dur_k, rms_k in (
            ("interleaved_wav", "interleaved_dur_s", "interleaved_rms"),
            ("tts_wav", "tts_dur_s", "tts_rms"),
        ):
            wp = ROOT / af[wav_k]
            assert wp.is_file(), f"Missing forensic WAV: {wp}"
            wd, wsr = sf.read(str(wp))
            assert wsr == 24000 and wd.ndim == 1 and len(wd) >= 12000
            meas_dur = len(wd) / float(wsr)
            meas_rms = float(np.sqrt(np.mean(wd.astype(np.float64) ** 2)))
            assert abs(meas_dur - float(af[dur_k])) <= 0.02, f"WAV dur mismatch on {wp}: {meas_dur} vs {af[dur_k]}"
            assert abs(meas_rms - float(af[rms_k])) <= 0.001, f"WAV rms mismatch on {wp}: {meas_rms} vs {af[rms_k]}"

        def _check_ids_range(ids: list, label: str) -> None:
            assert isinstance(ids, list) and len(ids) > 0, f"Empty {label} in {p}"
            assert all(type(x) is int and 0 <= x < 128000 for x in ids), f"Out-of-range ID in {label} in {p}"

        tf = fid["tool_and_coexistence_forensics"]
        assert tf["core_3_tool_scenarios_verified"] is True
        assert tf["duplex_plus_tools_coexistence"]["weather_turn"]["verified"] is True
        dt = tf["duplex_plus_tools_coexistence"]["duplex_turn"]
        assert dt["emitted_tool_call_collision"] is False
        d_ids = dt["generated_token_ids"]
        _check_ids_range(d_ids, "duplex_turn.generated_token_ids")
        assert "first_token_id" in dt and type(dt["first_token_id"]) is int and dt["first_token_id"] == d_ids[0]
        assert bool(dt["triggered_125033"]) == (RESERVED_SLOT_ID in d_ids)
        assert bool(dt["verified"]) is expect_coexist_d
        if dt["triggered_125033"]:
            pos = d_ids.index(RESERVED_SLOT_ID)
            assert pos == 0 and len(d_ids) > 1, f"Triggered duplex_turn missing post-injection action tokens in {p}"
            header, body = dt["raw_full_text"].split("\n", 1)
            assert header.startswith("<|rt_duplex|>="), f"Invalid duplex header in {p}"
            assert audit_tok.decode(d_ids[1:], skip_special_tokens=False) == body, f"Exact duplex action decode mismatch in {p}"
        else:
            assert audit_tok.decode(d_ids, skip_special_tokens=False) == dt["raw_full_text"], f"Non-trig duplex decode mismatch in {p}"
        # Verify full generated_token_ids decode identically & zero 125033 on all non-duplex turns
        for key in ("single_tool_weather", "multi_tool_disambig", "no_tool_normal_chat"):
            ids = tf[key]["generated_token_ids"]
            _check_ids_range(ids, key)
            assert RESERVED_SLOT_ID not in ids
            assert audit_tok.decode(ids, skip_special_tokens=False) == tf[key]["raw_output"], f"Token decode mismatch on {key} in {p}"
        rt = tf["single_tool_weather"]["roundtrip"]
        _check_ids_range(rt["generated_token_ids"], "single_tool_weather.roundtrip")
        assert RESERVED_SLOT_ID not in rt["generated_token_ids"]
        assert audit_tok.decode(rt["generated_token_ids"], skip_special_tokens=False) == rt["raw_output"], f"Roundtrip decode mismatch in {p}"
        wt = tf["duplex_plus_tools_coexistence"]["weather_turn"]
        _check_ids_range(wt["generated_token_ids"], "duplex_plus_tools_coexistence.weather_turn")
        assert RESERVED_SLOT_ID not in wt["generated_token_ids"]
        assert audit_tok.decode(wt["generated_token_ids"], skip_special_tokens=False) == wt["raw_output"], f"Coexist weather decode mismatch in {p}"
    print("V6 BLIND SUITE + V5/V6 FORENSIC FIDELITY FULL AUDIT OK!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("capture", "train", "showdown", "fidelity", "audit-all"), required=True)
    args = ap.parse_args()
    if args.mode == "capture":
        run_capture_blind()
    elif args.mode == "train":
        run_train_v6()
    elif args.mode == "showdown":
        run_showdown_v6()
    elif args.mode == "fidelity":
        run_fidelity_v6()
    elif args.mode == "audit-all":
        run_audit_all()


if __name__ == "__main__":
    main()
