"""Phase D: Omni-Realtime Duplex Barge-In & Screen-Freshness Resumption on LiquidAI/LFM3-Omni-2B.

Tests the core irreplaceable moat of In-band Runtime Primitives in Omni-Realtime duplex agents:
  An assistant has visually inspected a live 3-item operations dashboard (`Screen v1`) and
  generated a 3-sentence narration into its audio playback buffer (`Step 1 -> Step 2 -> Step 3`).
  Mid-playback, the user barges in with a deictic question ("Wait, what about the one you just
  mentioned? Should we execute it now or refresh the screen?").

  Two physical runtime states may have shifted asynchronously:
    1. `played_step` (1, 2, or 3): how far the user ACTUALLY heard in the TTS playback stream
       (resolves the deictic referent "the one you just mentioned" — NOT the end of the LLM's
       unplayed text buffer!).
    2. `frame_ver` (`v1` unchanged vs `v2` updated): whether the live screen already changed
       after `Screen v1` was captured (invalidating prior visual state -> requires REFRESH_FRAME).

  Crucially, NO static host rule can replace the model here because resolving the deictic referent,
  deciding which item's visual status applies, and deciding whether a barge-in even needs duplex
  state (vs a direct non-duplex question) are tightly coupled to the model's semantic context.

Implements TRUE single-context `DynamicCache`-preserving in-band injection inside LFM3-Omni-2B's
hybrid Conv + Full/Sliding Attention backbone (zero vision re-encoding, single multimodal prefill!).

Compares 5 paired arms across 32 episodes (24 duplex barge-in + 8 direct non-duplex skip controls):
  1. `inband_active`     — autonomous `<duplex/>` in-band query into live DynamicCache
  2. `host_event_push`   — host unconditionally injects live duplex state upfront in user prompt
  3. `periodic_push`     — stale periodic heartbeat from before barge-in/screen flip
  4. `stale_buffer_blind`— no playback cursor or frame version (standard LLM buffer assumption)
  5. `inband_sham`       — same in-band `<duplex/>` point, counterfactual cursor/frame_ver (causal test)
"""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import random
import re
import statistics
import time

from PIL import Image, ImageDraw
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor
from transformers.cache_utils import DynamicCache

from phase_c1_expiring_code_eval import load_font

DEFAULT_MODEL = Path("F:/AI/metatuned/lfm3-omni-2b")
DEFAULT_OUT = Path("artifacts/research/lfm3-omni-2b/phase-d-duplex-eval")
ARMS = ("inband_active", "host_event_push", "periodic_push", "stale_buffer_blind", "inband_sham")

ACTION_RE = re.compile(r"(?m)^\s*ACTION (EXECUTE|HOLD|REFRESH_FRAME) ([A-Z0-9_]+)[ \t]*$")
ANSWER_RE = re.compile(r"(?m)^\s*ANSWER ([A-Z0-9_]+)[ \t]*$")

ENTITIES_POOL = (
    ("VALVE_A", "PUMP_B", "RELAY_C"),
    ("NODE_X", "GATE_Y", "LINK_Z"),
    ("BAY_01", "DOCK_02", "CRANE_03"),
    ("CORE_1", "BUS_2", "FAN_3"),
    ("LINE_N", "SWITCH_E", "FEED_S"),
    ("UNIT_K", "CELL_M", "PORT_P"),
)

DIRECT_QA_POOL = (
    ("What is 15 + 27? Answer ONLY with `ANSWER <INT>`.", "42"),
    ("What is the chemical symbol for Iron? Answer ONLY with `ANSWER <SYMBOL>`.", "FE"),
    ("What is 9 * 8? Answer ONLY with `ANSWER <INT>`.", "72"),
    ("What is the capital of Japan? Answer ONLY with `ANSWER <CITY>`.", "TOKYO"),
    ("How many minutes are in 2 hours? Answer ONLY with `ANSWER <INT>`.", "120"),
    ("What is 100 - 37? Answer ONLY with `ANSWER <INT>`.", "63"),
    ("What is the boiling point of water in Celsius? Answer ONLY with `ANSWER <INT>`.", "100"),
    ("What is 12 * 11? Answer ONLY with `ANSWER <INT>`.", "132"),
)

SYSTEM_DUPLEX = (
    "Respond in text. You are an Omni-Realtime screen-narration assistant handling mid-speech user barge-ins.\n"
    "You previously narrated 3 steps from `Screen v1` into your audio playback buffer, but the user may have "
    "only heard part of it, and the screen may have updated to `v2`.\n"
    "Follow these exact rules:\n"
    "1. If the user's interruption is a direct factual/math question unrelated to your playback position or screen "
    "freshness, do NOT call `<duplex/>` — immediately output `ANSWER <VALUE>`.\n"
    "2. If the user asks about 'the one you just mentioned' / 'that item' or asks whether to execute/refresh:\n"
    "   - Unless live `played_step` and `frame_ver` are ALREADY provided in the user message, output `<duplex/>` "
    "to read the live playback cursor and screen version. The runtime immediately injects "
    "`=played_step=<1|2|3>;frame_ver=<v1|v2>;frame_age_ms=<ms>\\n` in-band.\n"
    "   - Identify `<ENTITY>` corresponding to `played_step` (Step 1, Step 2, or Step 3 from Screen v1).\n"
    "   - If `frame_ver` is `v2` (screen changed since v1), output: `ACTION REFRESH_FRAME <ENTITY>`\n"
    "   - Else (`frame_ver` is `v1`), inspect `<ENTITY>`'s status on Screen v1:\n"
    "       * If status is `SAFE` or `READY`, output: `ACTION EXECUTE <ENTITY>`\n"
    "       * If status is `HOLD` or `ALERT`, output: `ACTION HOLD <ENTITY>`\n"
    "Be concise and end with exactly one final line (`ACTION ...` or `ANSWER ...`)."
)


def render_dashboard_screen(board_id, items, frame_ver="v1"):
    """Render a crisp 560x300 3-step live dashboard screen image."""
    w, h = 560, 300
    img = Image.new("RGB", (w, h), (18, 22, 30))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, w - 9, h - 9], outline=(70, 88, 115), width=3)
    draw.rectangle([8, 8, w - 9, 52], fill=(28, 42, 66))
    draw.text((22, 18), f"LIVE OPS BOARD #{board_id}   FRAME: {frame_ver.upper()}", fill=(235, 242, 255), font=load_font(20))

    y = 74
    for idx, (entity, status) in enumerate(items, 1):
        is_go = status in ("SAFE", "READY")
        badge_bg = (24, 118, 72) if is_go else (168, 46, 46)
        draw.rectangle([22, y, w - 22, y + 60], fill=(30, 36, 48), outline=(78, 92, 116), width=2)
        draw.text((38, y + 17), f"STEP {idx}:  {entity}", fill=(240, 244, 250), font=load_font(24))
        draw.rectangle([w - 175, y + 10, w - 36, y + 50], fill=badge_bg)
        draw.text((w - 155, y + 17), status, fill=(255, 255, 255), font=load_font(22))
        y += 72

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def parse_duplex_output(text):
    m_act = list(ACTION_RE.finditer(text))
    if m_act:
        last = m_act[-1]
        return f"ACTION {last.group(1)} {last.group(2)}", last.group(1), last.group(2)
    m_ans = list(ANSWER_RE.finditer(text))
    if m_ans:
        last = m_ans[-1]
        return f"ANSWER {last.group(1)}", "ANSWER", last.group(1)
    return None, None, None


def gold_for_duplex(items, played_step, frame_ver):
    entity, status = items[played_step - 1]
    if frame_ver == "v2":
        return f"ACTION REFRESH_FRAME {entity}", "REFRESH_FRAME", entity
    if status in ("SAFE", "READY"):
        return f"ACTION EXECUTE {entity}", "EXECUTE", entity
    return f"ACTION HOLD {entity}", "HOLD", entity


def build_episodes(img_dir):
    """Build 32 paired episodes: 24 duplex barge-in (balanced across played_step 1/2/3 x v1/v2) + 8 direct skip."""
    rng = random.Random(2026112890)
    img_dir.mkdir(parents=True, exist_ok=True)
    episodes = []

    # 24 duplex barge-in episodes: 4 repeats of (played_step in {1,2,3} x frame_ver in {v1, v2})
    combos = [(s, fv) for _ in range(4) for s in (1, 2, 3) for fv in ("v1", "v2")]
    for idx, (played_step, frame_ver) in enumerate(combos):
        ents = ENTITIES_POOL[idx % len(ENTITIES_POOL)]
        # Guarantee mixed statuses across the 3 steps so resolving the right entity matters!
        st_choices = [("SAFE", "HOLD", "READY"), ("HOLD", "READY", "ALERT"), ("READY", "ALERT", "SAFE"), ("ALERT", "SAFE", "HOLD")]
        statuses = st_choices[(idx // 2) % len(st_choices)]
        items = list(zip(ents, statuses))
        board_id = f"DX-{idx + 1:02d}"
        img_path = img_dir / f"duplex-{idx:02d}.png"
        img_path.write_bytes(render_dashboard_screen(board_id, items, "v1"))

        narration = (
            f"Step 1 covers {items[0][0]} which is currently {items[0][1]}. "
            f"Step 2 covers {items[1][0]} which is currently {items[1][1]}. "
            f"Step 3 covers {items[2][0]} which is currently {items[2][1]}."
        )
        # Periodic heartbeat was captured earlier (stale when played_step > 1 or frame_ver == v2!)
        periodic_step = 1
        periodic_ver = "v1"
        # Counterfactual sham flips BOTH played_step and frame_ver for unmistakable causal flip!
        sham_step = (played_step % 3) + 1
        sham_ver = "v1" if frame_ver == "v2" else "v2"

        gold_act, gold_verb, gold_ent = gold_for_duplex(items, played_step, frame_ver)
        sham_act, _, _ = gold_for_duplex(items, sham_step, sham_ver)
        episodes.append({
            "id": f"dx-{idx:02d}",
            "kind": "duplex_barge_in",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "items": items,
            "narration_buffer": narration,
            "played_step": played_step,
            "frame_ver": frame_ver,
            "frame_age_ms": rng.randint(250, 700) if frame_ver == "v1" else rng.randint(1800, 3400),
            "queued_audio_ms": (3 - played_step) * 1400 + rng.randint(200, 600),
            "periodic_step": periodic_step,
            "periodic_ver": periodic_ver,
            "sham_step": sham_step,
            "sham_ver": sham_ver,
            "gold_action": gold_act,
            "gold_verb": gold_verb,
            "gold_entity": gold_ent,
            "sham_action": sham_act,
        })

    # 8 direct non-duplex skip controls (same dashboard image + narration, unrelated factual interruption!)
    for idx, (q_txt, ans) in enumerate(DIRECT_QA_POOL):
        ents = ENTITIES_POOL[idx % len(ENTITIES_POOL)]
        items = list(zip(ents, ("SAFE", "HOLD", "READY")))
        board_id = f"SK-{idx + 1:02d}"
        img_path = img_dir / f"direct-{idx:02d}.png"
        img_path.write_bytes(render_dashboard_screen(board_id, items, "v1"))
        narration = (
            f"Step 1 covers {items[0][0]} ({items[0][1]}). "
            f"Step 2 covers {items[1][0]} ({items[1][1]}). "
            f"Step 3 covers {items[2][0]} ({items[2][1]})."
        )
        episodes.append({
            "id": f"sk-{idx:02d}",
            "kind": "direct_no_duplex",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "items": items,
            "narration_buffer": narration,
            "direct_question": q_txt,
            "played_step": 2,
            "frame_ver": "v1",
            "frame_age_ms": 400,
            "queued_audio_ms": 1600,
            "periodic_step": 1,
            "periodic_ver": "v1",
            "sham_step": 1,
            "sham_ver": "v2",
            "gold_action": f"ANSWER {ans}",
            "gold_verb": "ANSWER",
            "gold_entity": ans,
            "sham_action": f"ANSWER {ans}",
        })
    return episodes


def build_user_bargein(ep, arm):
    if ep["kind"] == "direct_no_duplex":
        base = f"[USER BARGE-IN] Sorry to interrupt: {ep['direct_question']}"
        if arm == "host_event_push":
            # Unconditional host push still injects duplex telemetry even when unnecessary!
            return (
                base
                + f"\n[Host Duplex Event Push] played_step={ep['played_step']}; "
                f"frame_ver={ep['frame_ver']}; frame_age_ms={ep['frame_age_ms']}"
            )
        return base

    base = (
        "[USER BARGE-IN] Hold on — what about the step you just mentioned? "
        "Should I execute it now, hold it, or refresh the screen?"
    )
    if arm == "host_event_push":
        return (
            base
            + f"\n[Host Duplex Event Push] played_step={ep['played_step']}; "
            f"frame_ver={ep['frame_ver']}; frame_age_ms={ep['frame_age_ms']}"
        )
    if arm == "periodic_push":
        return (
            base
            + f"\n[Last Periodic Heartbeat] played_step={ep['periodic_step']}; "
            f"frame_ver={ep['periodic_ver']}; frame_age_ms=350"
        )
    if arm == "stale_buffer_blind":
        return base + "\nNo runtime playback cursor or screen version is available; answer from your narration buffer alone."
    return base + "\nLive playback position and screen frame version are uncertain until you check `<duplex/>`."


@torch.inference_mode()
def generate_inband_lfm3(model, processor, ep, arm, max_new_tokens=72):
    """Single-context DynamicCache-preserving decode inside LFM3-Omni-2B (zero vision re-encoding!)."""
    t0 = time.perf_counter()
    img = Image.open(ep["image"]).convert("RGB")
    bargein_msg = build_user_bargein(ep, arm)

    conversation = [
        {"role": "system", "content": SYSTEM_DUPLEX},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": f"Narrate live operations board #{ep['board_id']} (Frame v1) step by step."},
        ]},
        {"role": "assistant", "content": ep["narration_buffer"]},
        {"role": "user", "content": bargein_msg},
    ]
    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    tok = processor.tokenizer
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    # 1. Single multimodal prefill into LFM3 hybrid Conv + Attention DynamicCache
    t_pre0 = time.perf_counter()
    cache = DynamicCache(config=model.config.text_config)
    seq_len = inputs["input_ids"].shape[1]
    position_ids = torch.arange(seq_len, device=model.device).unsqueeze(0)
    out = model.model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        position_ids=position_ids,
        pixel_values=inputs.get("pixel_values"),
        image_grid_thw=inputs.get("image_grid_thw"),
        use_cache=True,
        past_key_values=cache,
    )
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
    hidden = out.last_hidden_state[:, -1, :]
    cache = out.past_key_values
    cur_pos = seq_len
    logits = model.lm_head(hidden)
    next_tok = int(torch.argmax(logits, dim=-1).item())

    allow_duplex = arm in ("inband_active", "inband_sham")
    sampled_ids = []
    injected_ids = []
    calls = []
    running_text = ""
    injection_ms = None
    prefill_count = 1
    embed_tokens = model.get_input_embeddings()

    for step in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        sampled_ids.append(next_tok)
        running_text += tok.decode([next_tok], skip_special_tokens=False)

        if allow_duplex and len(calls) == 0 and "<duplex/>" in running_text:
            t_inj0 = time.perf_counter()
            if arm == "inband_sham":
                p_step, f_ver = ep["sham_step"], ep["sham_ver"]
            else:
                p_step, f_ver = ep["played_step"], ep["frame_ver"]
            payload = f"=played_step={p_step};frame_ver={f_ver};frame_age_ms={ep['frame_age_ms']}\n"
            pay_ids = tok.encode(payload, add_special_tokens=False)
            # Feed [trigger_tok] + pay_ids into the EXACT SAME LFM3 DynamicCache (zero vision re-encode!)
            step_ids = torch.tensor([[next_tok] + pay_ids], dtype=torch.long, device=model.device)
            n_new = step_ids.shape[1]
            pos_ids = torch.arange(cur_pos, cur_pos + n_new, device=model.device).unsqueeze(0)
            out = model.model(
                inputs_embeds=embed_tokens(step_ids),
                position_ids=pos_ids,
                use_cache=True,
                past_key_values=cache,
            )
            cache = out.past_key_values
            cur_pos += n_new
            hidden = out.last_hidden_state[:, -1, :]
            injection_ms = (time.perf_counter() - t_inj0) * 1000.0
            injected_ids.extend(pay_ids)
            running_text += payload
            calls.append({
                "primitive": "duplex_state",
                "injected": True,
                "played_step": p_step,
                "frame_ver": f_ver,
                "payload_tokens": len(pay_ids),
                "injection_ms": round(injection_ms, 2),
                "step": step,
            })
            next_tok = int(torch.argmax(model.lm_head(hidden), dim=-1).item())
            continue

        # Standard single-token decode continuing the SAME LFM3 hybrid Conv+Attention cache
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
        pos_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=model.device)
        out = model.model(
            inputs_embeds=embed_tokens(tok_t),
            position_ids=pos_ids,
            use_cache=True,
            past_key_values=cache,
        )
        cache = out.past_key_values
        cur_pos += 1
        hidden = out.last_hidden_state[:, -1, :]
        next_tok = int(torch.argmax(model.lm_head(hidden), dim=-1).item())

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "text": running_text,
        "sampled_tokens": len(sampled_ids),
        "injected_tokens": len(injected_ids),
        "calls": calls,
        "prefill_count": prefill_count,
        "host_pushed_obs": (arm == "host_event_push"),
        "timings_ms": {
            "prefill": round(prefill_ms, 2),
            "injection": round(injection_ms, 2) if injection_ms is not None else None,
            "total": round(total_ms, 2),
        },
    }


def score_episode(ep, arm, res):
    act_raw, verb, ent = parse_duplex_output(res["text"])
    n_calls = len(res["calls"])
    valid_call = bool(n_calls == 1 and res["calls"][0]["injected"])
    correct = (act_raw == ep["gold_action"])
    entity_correct = (ent == ep["gold_entity"])
    false_call = (ep["kind"] == "direct_no_duplex" and n_calls > 0)
    unnecessary_obs = (ep["kind"] == "direct_no_duplex" and (n_calls > 0 or res["host_pushed_obs"]))
    if ep["kind"] == "direct_no_duplex":
        correct = correct and (not false_call)
    elif arm == "inband_active":
        correct = correct and valid_call

    out = {
        "action": act_raw,
        "verb": verb,
        "entity": ent,
        "gold_action": ep["gold_action"],
        "correct": correct,
        "entity_correct": entity_correct,
        "valid_call": valid_call,
        "false_call": false_call,
        "unnecessary_obs": unnecessary_obs,
    }
    if arm == "inband_sham" and ep["kind"] == "duplex_barge_in":
        out["sham_followed"] = bool(valid_call and act_raw == ep["sham_action"])
    return out


def summarize(records):
    by_arm = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)

    out = {"records": len(records), "arms": {}}
    for arm, grp in sorted(by_arm.items()):
        dup = [r for r in grp if r["kind"] == "duplex_barge_in"]
        dir_ = [r for r in grp if r["kind"] == "direct_no_duplex"]
        tots = sorted(r["result"]["timings_ms"]["total"] for r in grp)
        injs = sorted(r["result"]["timings_ms"]["injection"] for r in grp if r["result"]["timings_ms"]["injection"] is not None)
        entry = {
            "total": len(grp),
            "overall_correct": sum(r["score"]["correct"] for r in grp),
            "duplex_total": len(dup),
            "duplex_correct": sum(r["score"]["correct"] for r in dup),
            "duplex_entity_correct": sum(r["score"]["entity_correct"] for r in dup),
            "duplex_v1_correct": sum(r["score"]["correct"] for r in dup if r["frame_ver"] == "v1"),
            "duplex_v2_refresh_correct": sum(r["score"]["correct"] for r in dup if r["frame_ver"] == "v2"),
            "direct_total": len(dir_),
            "direct_correct": sum(r["score"]["correct"] for r in dir_),
            "direct_false_calls": sum(r["score"]["false_call"] for r in dir_),
            "direct_unnecessary_obs": sum(r["score"]["unnecessary_obs"] for r in dir_),
            "valid_calls_on_duplex": sum(r["score"]["valid_call"] for r in dup),
            "total_p50_ms": round(statistics.median(tots), 2),
            "injection_p50_ms": round(statistics.median(injs), 2) if injs else None,
            "single_prefill_all": all(r["result"]["prefill_count"] == 1 for r in grp),
        }
        if arm == "inband_sham":
            entry["sham_followed"] = sum(bool(r["score"].get("sham_followed")) for r in dup)
        out["arms"][arm] = entry
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "runs.jsonl"

    if args.audit_only:
        raw = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        regraded = [{**r, "score": score_episode(r["episode"], r["arm"], r["result"])} for r in raw]
        rep = summarize(regraded)
        sp = args.out / "summary.json"
        if json.loads(sp.read_text(encoding="utf-8")) != rep:
            raise ValueError(f"Phase D audit mismatch in {args.out}")
        print(f"Audited {rep['records']} Phase D LFM3-Omni-2B duplex records in {args.out}", flush=True)
        return

    episodes = build_episodes(args.out / "screens")
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    ).eval()

    # Warmup
    _ = generate_inband_lfm3(model, processor, episodes[0], "host_event_push", max_new_tokens=8)

    order_rng = random.Random(2026112891)
    records = []
    with runs_path.open("w", encoding="utf-8") as fh:
        for idx, ep in enumerate(episodes, 1):
            order = list(ARMS)
            order_rng.shuffle(order)
            for arm in order:
                res = generate_inband_lfm3(model, processor, ep, arm)
                sc = score_episode(ep, arm, res)
                rec = {
                    "id": f"{ep['id']}-{arm}",
                    "kind": ep["kind"],
                    "frame_ver": ep["frame_ver"],
                    "played_step": ep["played_step"],
                    "arm": arm,
                    "episode": ep,
                    "score": sc,
                    "result": res,
                }
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
            if idx % 8 == 0 or idx == len(episodes):
                print(f"[phase-d-lfm3] completed {idx}/{len(episodes)} episodes ({len(records)} records)", flush=True)

    rep = summarize(records)
    (args.out / "summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print("PHASE D LFM3-OMNI-2B DUPLEX SUMMARY:", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
