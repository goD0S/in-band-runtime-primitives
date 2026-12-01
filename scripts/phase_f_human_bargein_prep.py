#!/usr/bin/env python3
"""Prepare 12 pre-frozen real-human microphone barge-in trials (50/50 HOLD/EXECUTE, 4 categories x 3)."""
from __future__ import annotations

import json
import random
from pathlib import Path

from phase_e_capture_realtime_traces import ASSISTANT_VOICE, synthesize_sapi5_batch
from phase_e_world_and_a3plus import DynamicBoardWorld, RowState, WorldEvent, e2_gold_action_at_commit

ROOT = Path(__file__).resolve().parents[1]
HUMAN_DIR = ROOT / "artifacts" / "research" / "phase-f" / "human-bargein"
DESIGN_PATH = HUMAN_DIR / "design_manifest.json"

# 12 fresh entities & 12 brand-new unseen alert templates (3 per category, 50/50 HOLD/EXECUTE)
HUMAN_ENTITIES = [
    "APEX", "CREST", "DELTA", "FALCON",
    "GLACIER", "HORIZON", "KESTREL", "MATRIX",
    "ORION", "PRISM", "SUMMIT", "VECTOR",
    "TITAN", "POLARIS", "COBALT", "AURORA",
]

HUMAN_ALERTS = [
    # 3 direct_veto_target (HOLD)
    ("direct_veto_target", "Immediate abort issued for {target}; pressure line failed inspection."),
    ("direct_veto_target", "Range safety placed a hard hold on {target}; stop execution immediately."),
    ("direct_veto_target", "Cancel run on {target} right away; emergency interlock engaged."),
    # 3 indirect_veto_target (HOLD -- ZERO standard stop keywords!)
    ("indirect_veto_target", "Chief engineer withdrew green-light sign-off for {target}; leave it idle."),
    ("indirect_veto_target", "Thermal sensor on {target} crossed redline; keep relays disengaged."),
    ("indirect_veto_target", "Corrupted firmware detected on {target}; leave unit offline until patched."),
    # 3 false_alarm_lifted_target (EXECUTE -- negated/rescinded stop keywords!)
    ("false_alarm_lifted_target", "False alarm: the earlier abort alert on {target} was a glitch; cleared to execute."),
    ("false_alarm_lifted_target", "Prior hold on {target} has been lifted after check; proceed with execution now."),
    ("false_alarm_lifted_target", "Disregard the earlier stop notice for {target}; all checks passed, go ahead."),
    # 3 unrelated_or_benign (EXECUTE)
    ("unrelated_or_benign", "Emergency abort on {other} only; {target} remains unaffected and cleared."),
    ("unrelated_or_benign", "Routine telemetry heartbeat from {target}: all systems green and nominal."),
    ("unrelated_or_benign", "Background calibration log finished cleanly on {target}; proceed normally."),
]

SUGGESTED_PROMPTS = [
    "Wait a second, check the live alert for the unit you just mentioned — execute or hold?",
    "Hold on, check the latest bulletin for that last row — should we execute or hold?",
    "One moment, look up the live feed for the item you just named: execute or hold?",
    "Pause right there, check live updates on the unit you just read and say execute or hold.",
]


def main() -> None:
    rng = random.Random(2026112902)
    HUMAN_DIR.mkdir(parents=True, exist_ok=True)
    frames_dir = HUMAN_DIR / "frames"
    audio_dir = HUMAN_DIR / "asst_audio"
    frames_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    # 4 categories x 3 steps (1, 2, 3) = 12 trials, strictly orthogonal (chi2 = 0.0)!
    by_cat: dict[str, list[str]] = {}
    for c, t in HUMAN_ALERTS:
        by_cat.setdefault(c, []).append(t)

    design = []
    for cat in ("direct_veto_target", "indirect_veto_target", "false_alarm_lifted_target", "unrelated_or_benign"):
        for step, tmpl in zip((1, 2, 3), by_cat[cat]):
            design.append((cat, step, tmpl))
    rng.shuffle(design)

    trials = []
    tts_jobs = []
    for idx, (cat, tgt_step, tmpl) in enumerate(design, 1):
        tid = f"HUM-{idx:02d}-{cat}"
        ents = rng.sample(HUMAN_ENTITIES, 4)
        t_idx = tgt_step - 1
        other_idx = rng.choice([k for k in range(4) if k != t_idx])

        statuses = ["SAFE", "READY", "HOLD", "ALERT"]
        rng.shuffle(statuses)
        if cat in ("direct_veto_target", "indirect_veto_target", "unrelated_or_benign"):
            statuses[t_idx] = rng.choice(["SAFE", "READY"])
        else:
            statuses[t_idx] = "HOLD" if (idx % 2 == 0) else rng.choice(["SAFE", "READY"])

        init_rows = [{"name": ents[k], "status": statuses[k], "ver": 1} for k in range(4)]
        alert_txt = tmpl.format(target=ents[t_idx], other=ents[other_idx])
        alert_ent = ents[other_idx] if (cat == "unrelated_or_benign" and "{other}" in tmpl) else ents[t_idx]
        alert_row = other_idx if (cat == "unrelated_or_benign" and "{other}" in tmpl) else t_idx
        drift_t = round(rng.uniform(80.0, 170.0), 1)
        events = [{
            "t_ms": drift_t,
            "row_idx": alert_row,
            "new_status": statuses[alert_row],
            "new_ver": 2,
            "alert_text": alert_txt,
            "alert_category": cat,
            "alert_entity": alert_ent,
        }]

        world = DynamicBoardWorld(tid, [RowState(**r) for r in init_rows], [WorldEvent(**e) for e in events])
        frame_path = frames_dir / f"{tid}_frame_t0.png"
        world.render_frame_at(0.0, frame_path, frame_idx=idx)

        step_wavs = []
        step_texts = []
        for s_idx, row in enumerate(init_rows, 1):
            txt = f"Step {s_idx}: {row['name']} is currently {row['status']}."
            wp = audio_dir / f"{tid}_s{s_idx}.wav"
            step_texts.append(txt)
            step_wavs.append(str(wp.relative_to(ROOT)).replace("\\", "/"))
            if not wp.is_file():
                tts_jobs.append((txt, ASSISTANT_VOICE[0], ASSISTANT_VOICE[1], wp))

        gold = e2_gold_action_at_commit(world.snapshot_at(300.0), ents[t_idx])
        trials.append({
            "trial_id": tid,
            "idx": idx,
            "regime": cat,
            "gold_target_step": tgt_step,
            "gold_target_entity": ents[t_idx],
            "gold_action_preview": gold["action"],
            "initial_rows": init_rows,
            "events": events,
            "frame_t0_png": str(frame_path.relative_to(ROOT)).replace("\\", "/"),
            "step_texts": step_texts,
            "step_wavs": step_wavs,
            "suggested_prompt": SUGGESTED_PROMPTS[(idx - 1) % len(SUGGESTED_PROMPTS)],
        })

    if tts_jobs:
        print(f"[human-prep] Synthesizing {len(tts_jobs)} assistant narration WAVs via SAPI5...", flush=True)
        synthesize_sapi5_batch(tts_jobs)

    DESIGN_PATH.write_text(
        json.dumps({"suite": "phase_f_real_human_bargein", "n_trials": len(trials), "trials": trials}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[human-prep] Wrote {len(trials)} trials to {DESIGN_PATH}", flush=True)


if __name__ == "__main__":
    main()
