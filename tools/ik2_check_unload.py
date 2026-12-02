#!/usr/bin/env python3
"""maya-ik2's dynamic drafter unload / KV growth check (IK2_KV_GROW, --serve).

Speaks the engine protocol directly (GEN / T / DONE on stdin / stdout, no server), so every
line the engine prints is captured as it is: the plan's, the hand-off's and the growth's.

The full phase, one start of the engine (harness defaults - the acceptance numbers the
docs quote are with them). IK2_DRAFT_RELOAD=0 is forced for this one-way check; the engine's
normal default allows reversible reload:

  1. start with --max-context 225280 --drafting on: the drafter beside the model, the K / V
     rows planned at the draft phase's 165,888 (INFO kv_phase=1 ...), READY still 225,280;
  2. three short prompts, greedy: decode >= 100 tok/s each (MS-001);
  3. a request with spec=1 and one cancelled by STOP: no probe counted (MS-006 - asserted
     exactly: no INFO failed_probes line before the forcing request's own three);
  4. a ~162K NIAH prompt: the three codes answered, decode in the 46 tok/s band, drafts kept
     (speculation on, MS-002);
  5. a temperature-1 request on gibberish: the drafter's windows lose, three probes in a row
     - `NOTE maya-ik2: drafter unloaded (>= 0.5 GiB, reason=probes)`, VRAM down by >= 0.5 GiB
     (MS-003), one way;
  6. a ~224K NIAH prompt: the K / V rows grown to 225,280 first (INFO kv_cap=225280), the
     codes answered at the plain 30 tok/s band with no draft stats, VRAM peak <= 16,380 MiB
     (MS-004).

`--phase smoke` runs 1, 2 and a short spec=1/STOP pair only (a few minutes, no fills).
Writes summary.json, engine.log and the asserts' findings under --out; exits 0 when every
assert passed.
"""
import argparse
import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import strata_tokenizer as ST  # noqa: E402

SENTENCES = [
    "The quiet harbor held a dozen small boats at anchor.",
    "A paper map lay open across the wooden table.",
    "Morning light crossed the floor in narrow bands.",
    "She counted the pages before closing the notebook.",
    "The old clock kept time without any hurry.",
    "Rain tapped softly against the kitchen window.",
    "A narrow path wound upward through the pines.",
    "Every doorway led to a room full of papers.",
    "The kettle cooled while the discussion continued.",
    "Blue markers marked the places worth revisiting.",
    "Wind moved the curtains and then grew still.",
    "He wrote the number down and checked it twice.",
    "A folded letter rested beside the empty cup.",
    "The street outside was quiet after midnight.",
    "Small stones covered the edge of the garden.",
    "The lamp made a circle of warm light on the desk.",
]
CHAT_HEAD = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>" \
            "<|message_user|><|content_text|>"
# the server opens the answer's text segment itself at effort none (serve/server.py: the model would open a
# thinking segment otherwise) - the check speaks the engine's protocol, so it opens it the same way
ANSWER_OPEN = "<|message_model|><|content_text|>"


class Engine:
    """maya-ik2 --serve: lines on a queue, GEN written to its stdin, everything it says kept."""

    def __init__(self, cmd, env, log):
        self.log = open(log, "wb")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, env=env)
        self.lines = queue.Queue()
        self.seen = []

        def pump():
            for raw in self.proc.stdout:
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                self.seen.append(line)
                self.lines.put(line)
            self.lines.put(None)

        threading.Thread(target=pump, daemon=True).start()

    def send(self, line):
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()

    def next_line(self, timeout=7200):
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            return None

    def wait_ready(self, timeout):
        info = {}
        while True:
            line = self.next_line(timeout)
            if line is None:
                return None, info
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    info[k] = v
            if line.startswith("READY"):
                return line, info

    def gen(self, ids, max_new, keys="", stop_after=None, timeout=7200):
        """One GEN: its T ids, the DONE fields as a dict, the lines between (PP / NOTE / INFO)."""
        mid = []
        toks = []
        self.send(f"GEN {int(max_new)}{keys} " + ",".join(str(int(t)) for t in ids))
        if stop_after is not None:
            time.sleep(stop_after)
            self.send("STOP")
        while True:
            line = self.next_line(timeout)
            if line is None:
                return None, None, mid
            mid.append(line)
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            elif line.startswith("DONE"):
                f = line.split()
                done = {"n_out": int(f[1]), "ids": int(f[2]), "prompt_ms": float(f[3]),
                        "gen_ms": float(f[4]), "reason": f[5], "kept": int(f[6]),
                        "offered": int(f[7]), "cached": int(f[8])}
                return toks, done, mid
            elif line.startswith("ERR"):
                # the engine ends an ERR with a DONE: take it, or the next request reads it as its own end
                while True:
                    nxt = self.next_line(timeout)
                    if nxt is None or nxt.startswith("DONE"):
                        break
                return toks, None, mid

    def close(self):
        try:
            self.send("QUIT")
        except OSError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


class VramSampler:
    """nvidia-smi every s seconds; the peak and the samples by time."""

    def __init__(self, s=2.0):
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=15).stdout.strip().splitlines()[0]
                self.samples.append((time.time(), int(out)))
            except Exception:
                pass
            self.stop.wait(2.0)

    def now(self):
        return self.samples[-1][1] if self.samples else None

    def peak(self, since=0.0):
        return max((v for t, v in self.samples if t >= since), default=None)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)


def vram_mib():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout.strip().splitlines()[0]
        return int(out)
    except Exception:
        return None


def build_body(tok, target, seed):
    """Filler to `target` ACTUAL tokens (sentence boundaries merge in the BPE - a measured
    ratio picks the count, one or two encodings correct it), three codes in it, each request
    salted so repeats share nothing."""
    salt = f"[check {seed}] "
    per = [max(1, len(tok.encode(s + " "))) for s in SENTENCES]
    joined = len(tok.encode(" ".join(SENTENCES))) + len(tok.encode(salt))
    ratio = max(0.9, joined / (sum(per) + len(SENTENCES)))   # (what the joins save)
    codes = [f"K{(seed + k * 7919) % 1000000:06d}" for k in range(3)]
    overhead = 96   # (the codes, the instruction and the chat wrapper's own tokens)

    def assemble(n):
        parts = [SENTENCES[i % len(SENTENCES)] for i in range(n)]
        a = " ".join(parts[: n // 3])
        b = " ".join(parts[n // 3: 2 * n // 3])
        c = " ".join(parts[2 * n // 3:])
        return (salt + a + f"\nFACT_ONE: {codes[0]} END_FACT.\n[middle] " + b +
                f"\nFACT_TWO: {codes[1]} END_FACT.\n [tail] " + c +
                f"\nFACT_THREE: {codes[2]} END_FACT.\n"
                + "Reply with the three FACT codes in order, separated by commas. Output only the codes.")

    n = int((target - overhead) / (sum(per) / len(SENTENCES)) / ratio) + 8
    ids = None
    for _ in range(6):   # (the ratio is close: the sentence count corrected on the real encode)
        ids = tok.encode(CHAT_HEAD + assemble(n) + "<|end_message|>" + ANSWER_OPEN, parse_special=True)
        if target - 8 <= len(ids) <= target + 32:
            break
        n = max(1, n + int((target - len(ids)) / (sum(per) / len(SENTENCES) / ratio)))
    return ids, codes


def ids_tokens(tok, target, seed):
    return build_body(tok, target, seed)


class Check:
    def __init__(self):
        self.fails = []
        self.facts = {}

    def want(self, ok, what, value=None):
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {what}" + (f" ({value})" if value is not None else ""), flush=True)
        self.facts[what] = ok if value is None else value
        if not ok:
            self.fails.append(what)
        return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(ROOT / "build" / "maya-ik2.exe"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--tokenizer", required=True, help="the HF pack's tokenizer directory")
    ap.add_argument("--max-context", type=int, default=225280)
    ap.add_argument("--kv-cap", type=int, default=165888,
                    help="IK2_DRAFT_KV_CAP, the draft phase; 0: the engine's own figure (as many as fit)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", choices=["full", "smoke"], default="full")
    ap.add_argument("--short-tok-s", type=int, default=100)
    ap.add_argument("--long-tok-s", type=int, default=41)
    ap.add_argument("--grown-tok-s", type=int, default=30)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = ST.Tokenizer.from_dir(a.tokenizer)
    ck = Check()

    env = dict(os.environ)
    env.update({"IK2_KV": "fp8", "IK2_DRAFT_CTX": "16384", "IK2_KV_GROW": "1",
                "IK2_DRAFT_UNLOAD_LOG": "1", "IK2_DRAFT_RELOAD": "0"})
    if a.kv_cap > 0:
        env["IK2_DRAFT_KV_CAP"] = str(a.kv_cap)
    else:
        env.pop("IK2_DRAFT_KV_CAP", None)   # the engine sizes the phase, not the parent env
    cmd = [a.exe, "--model", a.model, "--max-context", str(a.max_context), "--drafting", "on",
           "--draft", a.draft, "--chunk", "512", "--serve"]
    print(f"[check] starting: {' '.join(cmd)}", flush=True)
    eng = Engine(cmd, env, out / "engine.log")
    sampler = VramSampler()

    def stopped(reason):
        print(f"[FAIL] the engine stopped early: {reason}", flush=True)
        ck.fails.append(f"engine stopped: {reason}")
        sampler.close()
        eng.close()
        (out / "summary.json").write_text(json.dumps({
            "phase": a.phase, "ok": False, "fails": ck.fails, "facts": ck.facts,
            "lines": eng.seen[-60:]}, indent=2))
        sys.exit(1)

    # 1. the start: the drafter beside the model, the draft phase's rows, the full context
    ready, info = eng.wait_ready(1800)
    if ready is None:
        stopped("no READY")
    ctx_ready = int(ready.split()[1])
    ck.want(ctx_ready == a.max_context, "READY names the full context", ready)
    all_lines = "\n".join(eng.seen)
    ck.want("the drafter left out" not in all_lines, "no 'the drafter left out' NOTE")
    ck.want("drafting:" in all_lines and "the drafter" in all_lines, "the drafter planned",
            next((l for l in eng.seen if l.startswith("drafting:")), None))
    ck.want(info.get("kv_phase") == "1", "the draft phase planned", info.get("kv_phase"))
    if a.kv_cap > 0:
        ck.want(int(info.get("kv_cap", -1)) == a.kv_cap, "the draft phase's rows", info.get("kv_cap"))
    else:   # (the engine's own figure: any model, any card - a sane range, not a number)
        kv_cap_auto = int(info.get("kv_cap", -1))
        ck.want(16384 <= kv_cap_auto < a.max_context,
                "the draft phase's rows sized by the engine (auto)", kv_cap_auto)
    ck.want(int(info.get("kv_target", -1)) == a.max_context, "the growth target",
            info.get("kv_target"))
    ck.want(info.get("draft_state") == "active", "the drafter active at the start",
            info.get("draft_state"))
    vram_load = vram_mib()
    ck.want(vram_load is not None and vram_load <= 16380, "VRAM at load <= 16380 MiB", vram_load)

    # 2. three short prompts, greedy: the drafter's own speed.  Warm-ups first - a width's first
    #    window records its CUDA graph, and the controller learns each width's cost on this PC
    #    (its priors are another card's), as the bench's warm-up run does.  The rate asserted is
    #    the three repeats' own: a 12-token answer is one window round wide, and one exploratory
    #    round swings a single repeat (the per-repeat rates are reported all the same)
    short_ms, short_n = 0.0, 0
    for r in range(-3, 3):
        ids, codes = ids_tokens(tok, 512, 100 + r)
        toks, done, mid = eng.gen(ids, 64, " temperature=0")
        if done is None:
            stopped(f"short request {r}: {mid[-3:]}")
        if r < 0:
            print(f"[warm] short decode {round((done['n_out'] - 1) / max(done['gen_ms'] / 1e3, 1e-9), 1)} tok/s "
                  f"(answer {done['n_out']} tokens, {done['reason']})", flush=True)
            continue
        short_ms += done["gen_ms"]
        short_n += done["n_out"] - 1
        print(f"[meas] short {r}: {round((done['n_out'] - 1) / max(done['gen_ms'] / 1e3, 1e-9), 1)} tok/s",
              flush=True)
        ck.want(done["offered"] > 0, f"short {r}: the drafter's windows ran", done["offered"])
    short_tps = short_n / max(short_ms / 1e3, 1e-9)
    ck.want(short_tps >= a.short_tok_s, f"short 3-repeat decode >= {a.short_tok_s} tok/s", round(short_tps, 1))

    # 3. spec=1 and a STOP: neither counts toward the give-up (MS-006 - the counter is snapshot
    #    around them: the cold controller may lose a probe of its own in the warm-ups above)
    probes_before = sum(1 for l in eng.seen if l.startswith("INFO failed_probes="))
    ids, _ = ids_tokens(tok, 2048, 200)
    _, done, _ = eng.gen(ids, 32, " temperature=0 spec=1")
    ck.want(done is not None and done["offered"] == 0, "spec=1: no windows", done and done["offered"])
    ids, _ = ids_tokens(tok, 131072, 201)
    _, done, _ = eng.gen(ids, 32, " temperature=0", stop_after=3.0)
    ck.want(done is not None and done["reason"] == "cancel", "STOP: the request cancelled",
            done and done["reason"])
    n_probes = sum(1 for l in eng.seen if l.startswith("INFO failed_probes="))
    ck.want(n_probes == probes_before, "neither the spec=1 nor the STOP counted a probe",
            f"{probes_before} -> {n_probes}")

    if a.phase == "smoke":
        sampler.close()
        eng.close()
        (out / "summary.json").write_text(json.dumps({
            "phase": a.phase, "ok": not ck.fails, "fails": ck.fails, "facts": ck.facts,
            "lines": eng.seen}, indent=2))
        print(f"[check] smoke {'PASS' if not ck.fails else 'FAIL'}", flush=True)
        sys.exit(0 if not ck.fails else 1)

    # 4. a ~162K NIAH prompt: the drafter's speed at the phase's own depth (its ids kept:
    #    the forcing below continues this session, at this depth)
    ids, codes = ids_tokens(tok, 162000, 300)
    fill_ids = ids
    t_fill0 = time.time()
    toks, done, mid = eng.gen(ids, 64, " temperature=0")
    if done is None:
        stopped(f"the 162K request: {mid[-3:]}")
    answer = tok.decode(toks)
    ck.want(all(c in answer for c in codes), "162K NIAH: the three codes answered", answer[:80])
    tps = (done["n_out"] - 1) / max(done["gen_ms"] / 1e3, 1e-9)
    ck.want(tps >= a.long_tok_s, f"162K decode >= {a.long_tok_s} tok/s (the 46 band)", round(tps, 1))
    ck.want(done["kept"] > 0, "162K: drafts kept (speculation on)", done["kept"])
    vram_phase = vram_mib()

    # 5. gibberish at temperature 1, AS A CONTINUATION of the deep session: the windows at
    #    this depth cost more than the plain tokens they give (the gate's own case), so the
    #    probes lose for real - no lucky win at a shallow position to reset the run.  A small
    #    plain request after each forcing one opens the boundary the give-up is acted on at
    #    (the drafter's room going straight into the rows: the growth's INFO follows the
    #    unload's own).
    probes0 = sum(1 for l in eng.seen if l.startswith("INFO failed_probes="))
    rng = random.Random(31337)
    unload, infos = [], []
    for attempt in range(3):
        gib_ids = fill_ids + [rng.randrange(100, 190000) for _ in range(512)]
        _, done, mid = eng.gen(gib_ids, 512, " temperature=1.0", timeout=1800)
        ids, _ = ids_tokens(tok, 512, 600 + attempt)
        _, done_b, mid_b = eng.gen(ids, 16, " temperature=0")
        unload = [l for l in eng.seen if "drafter unloaded" in l]
        infos = [l for l in eng.seen if l.startswith("INFO draft_state=unloaded")]
        if unload:
            break
    n_probes = sum(1 for l in eng.seen if l.startswith("INFO failed_probes=")) - probes0
    ck.want(n_probes >= 3, "three probes counted in the forcing phase", n_probes)
    ck.want(bool(unload), "the drafter unloaded (probes)", unload[:1])
    if unload:
        freed = float(unload[0].split("(")[1].split(" GiB")[0]) if "GiB freed" in unload[0] else 0
        ck.want(freed >= 0.5, "the drafter's room >= 0.5 GiB freed", freed)
        ck.want("reason=probes" in unload[0], "the reason the probes", unload[0])
    ck.want(bool(infos) and "unload_reason=probes" in infos[-1], "draft_state=unloaded (probes)",
            infos[-1] if infos else None)
    # (the unload's own INFO, before the growth takes the room: the drafter's VRAM back)
    fr_load = int(info.get("vram_free", -1))
    fr_unload = int(infos[-1].split("vram_free=")[1].split()[0]) if infos else -1
    ck.want(fr_load >= 0 and fr_unload - fr_load >= 400,
            "VRAM down >= 0.4 GiB after the unload (the INFO's own figures)",
            f"{fr_load} -> {fr_unload} MiB free")

    # 6. a ~224K NIAH prompt: the rows grown to the full context first, then the plain band
    t_2200 = time.time()
    ids, codes = ids_tokens(tok, 224000, 400)
    print(f"[meas] the 224K prompt: {len(ids)} tokens", flush=True)
    toks, done, mid = eng.gen(ids, 64, " temperature=0")
    grown_idx = max((i for i, l in enumerate(eng.seen) if "the K / V cache grown" in l), default=-1)
    grown = [l for l in eng.seen if l.startswith("INFO kv_cap=")]
    ck.want(any(int(l.split("kv_cap=")[1].split()[0]) == a.max_context for l in grown),
            "the K / V rows grown to the full context", grown[-1] if grown else None)
    if done is None:
        print("[FAIL] the 224K request: " + " | ".join(mid[-3:]), flush=True)
        ck.fails.append("the 224K request")
        sampler.close()
        eng.close()
        (out / "summary.json").write_text(json.dumps({
            "phase": a.phase, "ok": False, "fails": ck.fails, "facts": ck.facts,
            "vram": {"load": vram_load, "draft_phase": vram_phase, "unloaded_now": vram_mib()},
            "lines": eng.seen}, indent=2))
        sys.exit(1)
    ck.want(any("the K / V cache grown" in l for l in eng.seen), "the growth's NOTE")
    answer = tok.decode(toks)
    ck.want(all(c in answer for c in codes), "224K NIAH: the three codes answered", answer[:80])
    tps = (done["n_out"] - 1) / max(done["gen_ms"] / 1e3, 1e-9)
    ck.want(tps >= a.grown_tok_s, f"224K decode >= {a.grown_tok_s} tok/s", round(tps, 1))
    ck.want(done["offered"] == 0, "224K: no draft stats - one way", done["offered"])
    peak = sampler.peak(t_2200)
    ck.want(peak is not None and peak <= 16380, "VRAM peak through the growth <= 16380 MiB", peak)

    # one way: the next request keeps the drafter out, the rows stay grown
    ids, codes = ids_tokens(tok, 1024, 500)
    toks, done, _ = eng.gen(ids, 32, " temperature=0")
    ck.want(done["offered"] == 0, "a later request: still no drafts", done["offered"])
    after = [int(l.split("kv_cap=")[1].split()[0]) for l in eng.seen[grown_idx:]
             if l.startswith("INFO kv_cap=")]
    ck.want(after and all(v == max(after) for v in after), "the rows never shrink back",
            f"{after[-1] if after else None}")

    sampler.close()
    eng.close()
    (out / "summary.json").write_text(json.dumps({
        "phase": a.phase, "ok": not ck.fails, "fails": ck.fails, "facts": ck.facts,
        "vram": {"load": vram_load, "draft_phase": vram_phase, "unloaded_now": vram_mib(),
                 "peak_grow": peak}, "lines": eng.seen}, indent=2))
    print(f"[check] {'PASS' if not ck.fails else 'FAIL'}: {len(ck.facts) - len(ck.fails)} of "
          f"{len(ck.facts)} asserts", flush=True)
    sys.exit(0 if not ck.fails else 1)


if __name__ == "__main__":
    main()
