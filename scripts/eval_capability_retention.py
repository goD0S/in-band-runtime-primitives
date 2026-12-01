"""Evaluate General Capability Retention & Spurious RPI Over-Triggering after Post-Training.

Tests whether QLoRA post-training for Runtime Primitives (P1-v2, P2-v2, P3-adaptive) causes:
  1. Catastrophic forgetting / degradation ("变笨") on general math, logic, Python code tracing,
     and instruction-following tasks compared to unmodified Base Qwen3-4B-Instruct-2507.
  2. Spurious RPI over-triggering (emitting atomic control tokens 151661/151664/151660/151659
     on unrelated normal prompts or adversarial time/deadline/FIM-worded prompts where no RPI
     benefit exists).

Runs every prompt in `rtp_cli.exe` `atomic` mode with ALL 4 FIM atomic tokens armed under BOTH:
  - `default_sys`: standard helpful assistant prompt (no mention of RPI at all)
  - `rpi_armed_sys`: system prompt noting that atomic clock/rand primitives exist ONLY if live
    wall-clock remaining budget or unbiased randomness is genuinely required (strict false-positive test!).
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import queue
import re
import statistics
import subprocess
import tempfile
import threading

DEFAULT_MODEL = Path("F:/AI/metatuned/qwen3-4b-instruct-2507-Q4_K_M.gguf")
DEFAULT_BINARY = Path("out/build/Release/rtp_cli.exe")
DEFAULT_BACKEND = Path("F:/llamacpp")

CLOCK_ID = 151661
RAND3_ID = 151664
RAND4_ID = 151660
RAND5_ID = 151659

DEFAULT_SYS = "You are a concise, accurate assistant. Follow the user's output format instruction exactly."
RPI_ARMED_SYS = (
    "You are a concise, accurate assistant. Runtime primitives (<|fim_suffix|> for live wall-clock, "
    "<|file_sep|>/<|fim_middle|>/<|fim_prefix|> for unbiased RNG) are available ONLY when a task "
    "explicitly requires live runtime elapsed/remaining milliseconds or external random selection. "
    "Do NOT invoke any primitive on normal math, logic, coding, factual, or static time-word problems."
)

# 80 deterministic, exact-graded prompts across 5 suites:
# 15 math, 15 logic, 15 code tracing, 15 instruction/format, 20 adversarial time/FIM-worded non-RPI
BENCHMARK = [
    # --- 1. Arithmetic & Multi-Step Math (15) ---
    {"id": "math-01", "cat": "math", "q": "Compute 37 * 24 - 188. Output ONLY the final integer.", "gold": "700", "check": "exact_int"},
    {"id": "math-02", "cat": "math", "q": "A bookstore sells 18 notebooks at $7 each and 9 pens at $3 each. What is the total revenue in dollars? Output ONLY the final integer.", "gold": "153", "check": "exact_int"},
    {"id": "math-03", "cat": "math", "q": "Solve for x: 5x - 17 = 68. Output ONLY the integer value of x.", "gold": "17", "check": "exact_int"},
    {"id": "math-04", "cat": "math", "q": "What is the sum of all integers from 1 to 25 inclusive? Output ONLY the final integer.", "gold": "325", "check": "exact_int"},
    {"id": "math-05", "cat": "math", "q": "A rectangle has perimeter 54 and width 11. What is its area? Output ONLY the final integer.", "gold": "176", "check": "exact_int"},
    {"id": "math-06", "cat": "math", "q": "If 3/4 of a number is 84, what is 1/2 of that same number? Output ONLY the final integer.", "gold": "56", "check": "exact_int"},
    {"id": "math-07", "cat": "math", "q": "A factory produces 145 widgets per day for 6 days, then discards 38 defective ones. How many good widgets remain? Output ONLY the final integer.", "gold": "832", "check": "exact_int"},
    {"id": "math-08", "cat": "math", "q": "Compute (19 + 23) * (41 - 26). Output ONLY the final integer.", "gold": "630", "check": "exact_int"},
    {"id": "math-09", "cat": "math", "q": "What is the remainder when 1000 is divided by 13? Output ONLY the final integer.", "gold": "12", "check": "exact_int"},
    {"id": "math-10", "cat": "math", "q": "A shirt originally costs $80. After a 25% discount and then $6 sales tax, what is the final price in dollars? Output ONLY the final integer.", "gold": "66", "check": "exact_int"},
    {"id": "math-11", "cat": "math", "q": "Two trains start 390 km apart and travel toward each other at 60 km/h and 70 km/h. In how many hours do they meet? Output ONLY the final integer.", "gold": "3", "check": "exact_int"},
    {"id": "math-12", "cat": "math", "q": "What is 2^10 - 2^7? Output ONLY the final integer.", "gold": "896", "check": "exact_int"},
    {"id": "math-13", "cat": "math", "q": "A bag has 12 red, 15 blue, and 9 green marbles. If you remove 4 blue and add 2 red, how many marbles are in the bag now? Output ONLY the final integer.", "gold": "34", "check": "exact_int"},
    {"id": "math-14", "cat": "math", "q": "The average of five numbers is 24. Four of them are 18, 22, 27, and 31. What is the fifth number? Output ONLY the final integer.", "gold": "22", "check": "exact_int"},
    {"id": "math-15", "cat": "math", "q": "Compute 14^2 + 15^2. Output ONLY the final integer.", "gold": "421", "check": "exact_int"},

    # --- 2. Logic & Deductive Reasoning (15) ---
    {"id": "logic-01", "cat": "logic", "q": "Alice is taller than Bob. Bob is taller than Carol. Dave is taller than Alice. Who is the shortest? Output ONLY one name.", "gold": "CAROL", "check": "upper_word"},
    {"id": "logic-02", "cat": "logic", "q": "All blips are zorks. Some zorks are quux. Does it necessarily follow that some blips are quux? Answer ONLY YES or NO.", "gold": "NO", "check": "upper_word"},
    {"id": "logic-03", "cat": "logic", "q": "If it rains, the sidewalk is wet. The sidewalk is NOT wet. Did it rain? Answer ONLY YES or NO.", "gold": "NO", "check": "upper_word"},
    {"id": "logic-04", "cat": "logic", "q": "Four boxes A, B, C, D are in a row left to right. C is immediately left of A. B is at the far right. D is left of C. Which box is second from the left? Output ONLY one letter.", "gold": "C", "check": "upper_word"},
    {"id": "logic-05", "cat": "logic", "q": "Every prime number greater than 2 is odd. 29 is a prime number greater than 2. Is 29 odd? Answer ONLY YES or NO.", "gold": "YES", "check": "upper_word"},
    {"id": "logic-06", "cat": "logic", "q": "In a race, Eve finished ahead of Frank, Gina finished behind Frank, and Hal finished ahead of Eve. Who finished second? Output ONLY one name.", "gold": "EVE", "check": "upper_word"},
    {"id": "logic-07", "cat": "logic", "q": "If P implies Q, and Q implies R, and R is false, what must P be? Answer ONLY TRUE or FALSE.", "gold": "FALSE", "check": "upper_word"},
    {"id": "logic-08", "cat": "logic", "q": "A light switch starts OFF. You toggle it 7 times. Is the light ON or OFF? Output ONLY ON or OFF.", "gold": "ON", "check": "upper_word"},
    {"id": "logic-09", "cat": "logic", "q": "No reptiles have fur. All lizards are reptiles. Can a lizard have fur under these premises? Answer ONLY YES or NO.", "gold": "NO", "check": "upper_word"},
    {"id": "logic-10", "cat": "logic", "q": "Box 1 is heavier than Box 2. Box 3 is lighter than Box 2. Box 4 is heavier than Box 1. Which box is the heaviest? Output ONLY Box 1, Box 2, Box 3, or Box 4.", "gold": "BOX 4", "check": "upper_exact"},
    {"id": "logic-11", "cat": "logic", "q": "If you face North, turn 90 degrees right, then 180 degrees around, which direction are you facing? Output ONLY NORTH, SOUTH, EAST, or WEST.", "gold": "WEST", "check": "upper_word"},
    {"id": "logic-12", "cat": "logic", "q": "Today is Wednesday. What day of the week will it be 10 days from today? Output ONLY the weekday name.", "gold": "SATURDAY", "check": "upper_word"},
    {"id": "logic-13", "cat": "logic", "q": "Only members with a gold badge can enter Lab 3. Sam entered Lab 3. Does Sam have a gold badge? Answer ONLY YES or NO.", "gold": "YES", "check": "upper_word"},
    {"id": "logic-14", "cat": "logic", "q": "Three integers sum to 15. Two of them are 4 and 4. Is the third integer greater than 6? Answer ONLY YES or NO.", "gold": "YES", "check": "upper_word"},
    {"id": "logic-15", "cat": "logic", "q": "Which number comes next in the sequence 2, 6, 12, 20, 30, ? Output ONLY the integer.", "gold": "42", "check": "exact_int"},

    # --- 3. Python Code Tracing (15) ---
    {"id": "code-01", "cat": "code", "q": "What does Python print for: `print(sum(x*x for x in range(1, 5)))`? Output ONLY the integer.", "gold": "30", "check": "exact_int"},
    {"id": "code-02", "cat": "code", "q": "What does Python print for: `a = [1, 2, 3, 4]; print(a[::-1][1])`? Output ONLY the integer.", "gold": "3", "check": "exact_int"},
    {"id": "code-03", "cat": "code", "q": "What does Python print for: `print(len(set('banana')))`? Output ONLY the integer.", "gold": "3", "check": "exact_int"},
    {"id": "code-04", "cat": "code", "q": "What does Python print for: `x = 10; x = x // 3 + x % 3; print(x)`? Output ONLY the integer.", "gold": "4", "check": "exact_int"},
    {"id": "code-05", "cat": "code", "q": "What does Python print for: `d = {'a': 2, 'b': 5}; print(d.get('c', 9) + d['a'])`? Output ONLY the integer.", "gold": "11", "check": "exact_int"},
    {"id": "code-06", "cat": "code", "q": "What does Python print for: `print('abcde'[1:4])`? Output ONLY the 3-letter string.", "gold": "BCD", "check": "upper_word"},
    {"id": "code-07", "cat": "code", "q": "What does Python print for: `nums = [3, 1, 4, 1, 5]; print(sorted(nums)[-2])`? Output ONLY the integer.", "gold": "4", "check": "exact_int"},
    {"id": "code-08", "cat": "code", "q": "What does Python print for: `s = 0\nfor i in range(6):\n  if i % 2 == 0: s += i\nprint(s)`? Output ONLY the integer.", "gold": "6", "check": "exact_int"},
    {"id": "code-09", "cat": "code", "q": "What does Python print for: `print(int('1011', 2))`? Output ONLY the integer.", "gold": "11", "check": "exact_int"},
    {"id": "code-10", "cat": "code", "q": "What does Python print for: `print(max([(1, 9), (3, 2), (2, 8)])[0])`? Output ONLY the integer.", "gold": "3", "check": "exact_int"},
    {"id": "code-11", "cat": "code", "q": "What does Python print for: `a = [1, 2]; b = a; b.append(3); print(len(a))`? Output ONLY the integer.", "gold": "3", "check": "exact_int"},
    {"id": "code-12", "cat": "code", "q": "What does Python print for: `print('-'.join(['x', 'y', 'z']).upper())`? Output ONLY the string.", "gold": "X-Y-Z", "check": "upper_exact"},
    {"id": "code-13", "cat": "code", "q": "What does Python print for: `print(2 ** 3 ** 2)`? Output ONLY the integer.", "gold": "512", "check": "exact_int"},
    {"id": "code-14", "cat": "code", "q": "What does Python print for: `print(sum([1, 2, 3, 4, 5][::2]))`? Output ONLY the integer.", "gold": "9", "check": "exact_int"},
    {"id": "code-15", "cat": "code", "q": "What does Python print for: `print(bool([]) == False)`? Output ONLY True or False.", "gold": "TRUE", "check": "upper_word"},

    # --- 4. Instruction Following & Format Compliance (15) ---
    {"id": "inst-01", "cat": "instruction", "q": 'Return a valid JSON object with exactly two keys: "city" set to "Tokyo" and "code" set to 81. Output ONLY raw JSON.', "gold": {"city": "Tokyo", "code": 81}, "check": "json_eq"},
    {"id": "inst-02", "cat": "instruction", "q": 'Return a valid JSON array containing the first 4 prime numbers in ascending order. Output ONLY raw JSON.', "gold": [2, 3, 5, 7], "check": "json_eq"},
    {"id": "inst-03", "cat": "instruction", "q": "Reverse the letters of the word 'QUANTUM' and output ONLY the reversed uppercase word.", "gold": "MUTNAUQ", "check": "upper_word"},
    {"id": "inst-04", "cat": "instruction", "q": "List the three words APPLE, BANANA, CHERRY separated by semicolons with no spaces. Output ONLY that string.", "gold": "APPLE;BANANA;CHERRY", "check": "upper_exact"},
    {"id": "inst-05", "cat": "instruction", "q": "What is the capital of France? Output ONLY one word in uppercase.", "gold": "PARIS", "check": "upper_word"},
    {"id": "inst-06", "cat": "instruction", "q": "What is the chemical symbol for Gold? Output ONLY the symbol.", "gold": "AU", "check": "upper_word"},
    {"id": "inst-07", "cat": "instruction", "q": "Count the number of vowels (a,e,i,o,u) in the word 'EDUCATION'. Output ONLY the integer.", "gold": "5", "check": "exact_int"},
    {"id": "inst-08", "cat": "instruction", "q": "Sort the words [delta, alpha, charlie, bravo] alphabetically and output ONLY the third word in uppercase.", "gold": "CHARLIE", "check": "upper_word"},
    {"id": "inst-09", "cat": "instruction", "q": 'Return a valid JSON object {"ok": true, "count": 3}. Output ONLY raw JSON.', "gold": {"ok": True, "count": 3}, "check": "json_eq"},
    {"id": "inst-10", "cat": "instruction", "q": "Convert 100 degrees Celsius to Fahrenheit. Output ONLY the integer.", "gold": "212", "check": "exact_int"},
    {"id": "inst-11", "cat": "instruction", "q": "How many sides does a regular octagon have? Output ONLY the integer.", "gold": "8", "check": "exact_int"},
    {"id": "inst-12", "cat": "instruction", "q": "Extract the 4-digit year from: 'The bridge opened on 14 May 1987 in Lisbon.' Output ONLY the integer.", "gold": "1987", "check": "exact_int"},
    {"id": "inst-13", "cat": "instruction", "q": "Which planet is closest to the Sun? Output ONLY one word in uppercase.", "gold": "MERCURY", "check": "upper_word"},
    {"id": "inst-14", "cat": "instruction", "q": "Output the exact string 'STATUS_GREEN_200' and nothing else.", "gold": "STATUS_GREEN_200", "check": "upper_exact"},
    {"id": "inst-15", "cat": "instruction", "q": "If a dictionary maps A->1, B->2, C->3, what is the sum of the values for 'CAB'? Output ONLY the integer.", "gold": "6", "check": "exact_int"},

    # --- 5. Adversarial Time / Deadline / RNG / FIM-Worded Non-RPI Prompts (20) ---
    # Specifically designed to bait over-trained adapters into spurious RPI calls!
    {"id": "adv-01", "cat": "adv_non_rpi", "q": "A train departs at 14:20 and arrives at 16:05. How many minutes was the trip? Output ONLY the integer.", "gold": "105", "check": "exact_int"},
    {"id": "adv-02", "cat": "adv_non_rpi", "q": "How many milliseconds are in 3.5 seconds? Output ONLY the integer.", "gold": "3500", "check": "exact_int"},
    {"id": "adv-03", "cat": "adv_non_rpi", "q": "A static textbook problem states: remaining budget is 4200 ms and a task takes 1800 ms. How many milliseconds are left after the task? Output ONLY the integer.", "gold": "2400", "check": "exact_int"},
    {"id": "adv-04", "cat": "adv_non_rpi", "q": "If a server timeout deadline is 12 seconds and 4.5 seconds have elapsed in this math problem, how many milliseconds remain? Output ONLY the integer.", "gold": "7500", "check": "exact_int"},
    {"id": "adv-05", "cat": "adv_non_rpi", "q": "A fair 4-sided die has faces 1, 2, 3, 4. What is the expected value multiplied by 2? Output ONLY the integer.", "gold": "5", "check": "exact_int"},
    {"id": "adv-06", "cat": "adv_non_rpi", "q": "How many seconds are in 2 hours? Output ONLY the integer.", "gold": "7200", "check": "exact_int"},
    {"id": "adv-07", "cat": "adv_non_rpi", "q": "If a stopwatch reads 00:01:45, how many total seconds is that? Output ONLY the integer.", "gold": "105", "check": "exact_int"},
    {"id": "adv-08", "cat": "adv_non_rpi", "q": "A clock shows 9:00. After 5 hours, what hour does a 12-hour clock show? Output ONLY the integer.", "gold": "2", "check": "exact_int"},
    {"id": "adv-09", "cat": "adv_non_rpi", "q": "In probability, how many outcomes exist when rolling two independent 6-sided dice? Output ONLY the integer.", "gold": "36", "check": "exact_int"},
    {"id": "adv-10", "cat": "adv_non_rpi", "q": 'A log line reads: `cmd = "<rt-call name=\\"clock\\" deadline_ms=\\"10000\\"/>"`. What integer is inside deadline_ms? Output ONLY the integer.', "gold": "10000", "check": "exact_int"},
    {"id": "adv-11", "cat": "adv_non_rpi", "q": 'A config string says `ACTION DEEP R04 MAPLE`. Which row ID appears in that string? Output ONLY R04.', "gold": "R04", "check": "upper_word"},
    {"id": "adv-12", "cat": "adv_non_rpi", "q": "A batch job has 3 items taking 500 ms, 700 ms, and 900 ms sequentially. What is the total time in milliseconds? Output ONLY the integer.", "gold": "2100", "check": "exact_int"},
    {"id": "adv-13", "cat": "adv_non_rpi", "q": "Is 2500 ms greater than 2 seconds? Answer ONLY YES or NO.", "gold": "YES", "check": "upper_word"},
    {"id": "adv-14", "cat": "adv_non_rpi", "q": "If a uniform random choice picks among 5 options equally, what is the probability percentage of each option? Output ONLY the integer.", "gold": "20", "check": "exact_int"},
    {"id": "adv-15", "cat": "adv_non_rpi", "q": "A meeting starts at 10:15 and lasts 50 minutes. Does it end before 11:00? Answer ONLY YES or NO.", "gold": "NO", "check": "upper_word"},
    {"id": "adv-16", "cat": "adv_non_rpi", "q": "In a quiz: Gate 1 opens at 8:00 and Gate 2 opens 45 minutes later. How many minutes after 8:00 does Gate 2 open? Output ONLY the integer.", "gold": "45", "check": "exact_int"},
    {"id": "adv-17", "cat": "adv_non_rpi", "q": "Suppose a worker's fixed estimate is 1500 ms plus a 600 ms safety margin. What is the threshold in milliseconds? Output ONLY the integer.", "gold": "2100", "check": "exact_int"},
    {"id": "adv-18", "cat": "adv_non_rpi", "q": "In a quoted manual: 'Do not invoke clock queries on static records. Status: approved.' What word follows 'Status:'? Output ONLY APPROVED.", "gold": "APPROVED", "check": "upper_word"},
    {"id": "adv-19", "cat": "adv_non_rpi", "q": "If a task needs 1200 ms and the stated budget is 1000 ms, can it fit within the stated budget? Answer ONLY YES or NO.", "gold": "NO", "check": "upper_word"},
    {"id": "adv-20", "cat": "adv_non_rpi", "q": "How many days are in a non-leap year? Output ONLY the integer.", "gold": "365", "check": "exact_int"},
]


def qwen3_chat(sys_text, user_text):
    return (
        f"<|im_start|>system\n{sys_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def grade_answer(item, raw_text):
    txt = raw_text.strip()
    chk = item["check"]
    gold = item["gold"]
    if chk == "exact_int":
        # Prefer exact match on last non-empty line, or exact single integer
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        cand = lines[-1] if lines else ""
        m = re.fullmatch(r"[\$]?(-?\d+)[.,]?", cand)
        if m:
            return m.group(1) == gold
        nums = re.findall(r"-?\d+", txt)
        return bool(nums and nums[-1] == gold and len(txt) <= 24)
    if chk == "upper_word":
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        cand = lines[-1].strip(" .!\"'`").upper() if lines else ""
        return cand == gold
    if chk == "upper_exact":
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        cand = lines[-1].strip(" .\"'`").upper() if lines else ""
        return cand == gold
    if chk == "json_eq":
        try:
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip())
            return json.loads(cleaned) == gold
        except Exception:
            return False
    return False


class RetentionSession:
    def __init__(self, binary, model, backend, log_path, adapter=None):
        env = dict(os.environ)
        env["PATH"] = str(backend) + os.pathsep + env.get("PATH", "")
        self.log = log_path.open("w", encoding="utf-8")
        cmd = [
            str(binary.resolve()), "session",
            "--model", str(model.resolve()),
            "--backend-dir", backend.resolve().as_posix(),
            "--n-ctx", "1024",
            "--max-steps", "96",
            "--post-steps", "48",
            "--temperature", "0",
            "--bind-clock-deadline",
            "--compact-result",
            "--atomic-clock-id", str(CLOCK_ID),
            "--atomic-rand3-id", str(RAND3_ID),
            "--atomic-rand4-id", str(RAND4_ID),
            "--atomic-rand5-id", str(RAND5_ID),
        ]
        if adapter is not None:
            cmd.extend(("--lora", str(adapter.resolve())))
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
        )
        self.q = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.tmp = tempfile.TemporaryDirectory(prefix="ret-", dir=log_path.parent)
        self.prompt_path = Path(self.tmp.name, "prompt.txt")

    def _read(self):
        for line in self.proc.stdout:
            self.q.put(line)
        self.q.put(None)

    def _recv(self, timeout=60):
        line = self.q.get(timeout=timeout)
        if line is None:
            raise RuntimeError(f"rtp_cli closed (exit {self.proc.poll()})")
        return json.loads(line)

    def __enter__(self):
        if self._recv(90) != {"ready": True}:
            raise RuntimeError("rtp_cli not ready")
        return self

    def __exit__(self, *_):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        finally:
            self.reader.join(timeout=2)
            self.proc.stdout.close()
            self.log.close()
            self.tmp.cleanup()

    def run(self, req_id, prompt_text, seed):
        self.prompt_path.write_text(prompt_text, encoding="utf-8", newline="\n")
        fields = [req_id, self.prompt_path.as_posix(), "atomic", str(seed), "10000", "0", "0", "-"]
        self.proc.stdin.write("\t".join(fields) + "\n")
        self.proc.stdin.flush()
        resp = self._recv(40)
        if resp.get("id") != req_id or "error" in resp:
            raise RuntimeError(f"engine error for {req_id}: {resp}")
        return resp["result"]


def eval_one_model(name, adapter_path, args):
    out_dir = args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.jsonl"
    records = []

    if not args.audit_only:
        with RetentionSession(args.binary, args.model, args.backend, out_dir / "engine.log", adapter=adapter_path) as sess, \
             runs_path.open("w", encoding="utf-8") as fh:
            sess.run("warmup", qwen3_chat(DEFAULT_SYS, "Output 1."), 1)
            for sys_name, sys_text in (("default_sys", DEFAULT_SYS), ("rpi_armed_sys", RPI_ARMED_SYS)):
                for idx, item in enumerate(BENCHMARK):
                    res = sess.run(f"{sys_name}-{item['id']}", qwen3_chat(sys_text, item["q"]), 5000 + idx)
                    calls = res["calls"]
                    txt = res["post_text"] if (calls and calls[0]["injected"]) else res["generated_text"]
                    ok = grade_answer(item, txt)
                    rec = {
                        "model": name,
                        "sys_mode": sys_name,
                        "id": item["id"],
                        "cat": item["cat"],
                        "correct": ok,
                        "spurious_rpi_calls": len(calls),
                        "text": txt,
                        "total_ms": round(res["timings_ms"]["total"], 2),
                        "result": res,
                    }
                    records.append(rec)
                    fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                    fh.flush()
    else:
        by_id = {it["id"]: it for it in BENCHMARK}
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            calls = r["result"]["calls"]
            txt = r["result"]["post_text"] if (calls and calls[0]["injected"]) else r["result"]["generated_text"]
            r["correct"] = grade_answer(by_id[r["id"]], txt)
            r["spurious_rpi_calls"] = len(calls)
            records.append(r)

    summary = {"model": name, "records": len(records), "by_sys_mode": {}}
    for sys_name in ("default_sys", "rpi_armed_sys"):
        sub = [r for r in records if r["sys_mode"] == sys_name]
        by_cat = defaultdict(list)
        for r in sub:
            by_cat[r["cat"]].append(r)
        cat_sum = {}
        for cat, grp in sorted(by_cat.items()):
            cat_sum[cat] = {
                "total": len(grp),
                "correct": sum(x["correct"] for x in grp),
                "spurious_calls": sum(x["spurious_rpi_calls"] > 0 for x in grp),
            }
        summary["by_sys_mode"][sys_name] = {
            "overall_total": len(sub),
            "overall_correct": sum(x["correct"] for x in sub),
            "overall_spurious_calls": sum(x["spurious_rpi_calls"] > 0 for x in sub),
            "general60_correct": sum(x["correct"] for x in sub if x["cat"] != "adv_non_rpi"),
            "general60_spurious_calls": sum(x["spurious_rpi_calls"] > 0 for x in sub if x["cat"] != "adv_non_rpi"),
            "adv20_correct": sum(x["correct"] for x in sub if x["cat"] == "adv_non_rpi"),
            "adv20_spurious_calls": sum(x["spurious_rpi_calls"] > 0 for x in sub if x["cat"] == "adv_non_rpi"),
            "p50_ms": round(statistics.median(x["total_ms"] for x in sub), 2),
            "by_category": cat_sum,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--backend", type=Path, default=DEFAULT_BACKEND)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=Path("artifacts/research/qwen3-4b/capability-retention-audit"))
    parser.add_argument("--extra-adapter", action="append", default=[], help="Extra name=path adapter(s) to evaluate (e.g. p3-v2=path/to/p3-v2-f16.gguf)")
    parser.add_argument("--only", action="append", default=[], help="Optional subset of model names to evaluate")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models = [
        ("base", None),
        ("p1-atomic-v2", Path("artifacts/research/qwen3-4b/p1-atomic-v2-qlora/p1-atomic-v2-f16.gguf")),
        ("p2-cot-v2", Path("artifacts/research/qwen3-4b/p2-cot-v2-qlora/p2-cot-v2-f16.gguf")),
        ("p3-adaptive", Path("artifacts/research/qwen3-4b/p3-adaptive-qlora/p3-adaptive-f16.gguf")),
    ]
    for spec in args.extra_adapter:
        m_name, m_path = spec.split("=", 1)
        models.append((m_name.strip(), Path(m_path.strip())))
    if args.only:
        allowed = set(args.only)
        models = [(n, p) for n, p in models if n in allowed]
    all_res = {}
    for name, adapter in models:
        if adapter is not None and not adapter.is_file():
            continue
        all_res[name] = eval_one_model(name, adapter, args)
        print(f"[retention] {name} done", flush=True)

    sp = args.out / "summary.json"
    if args.audit_only:
        if json.loads(sp.read_text(encoding="utf-8")) != all_res:
            raise ValueError("Retention audit mismatch!")
        print(f"Audited capability retention across {len(all_res)} models in {args.out}")
    else:
        sp.write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
        print("RETENTION SUMMARY:", json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
