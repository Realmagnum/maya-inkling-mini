import argparse, atexit, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description="Repeated Inkling 2 drafter/KV handoff integration repro")
ap.add_argument("--model", default=os.environ.get("IK2_REPRO_MODEL", str(
    Path(r"D:\AI\models\hf\alesha-pro\Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF") /
    "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")))
ap.add_argument("--tokenizer", default=os.environ.get("IK2_REPRO_TOKENIZER", str(
    Path(r"D:\AI\models\hf\alesha-pro\Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF") / "tokenizer")))
ap.add_argument("--max-context", type=int, default=32768)
ap.add_argument("--kv-cap", type=int, default=16384, help="0 uses the runtime auto planner")
ap.add_argument("--long-target", type=int, default=0, help="long prompt target; 0 derives it from phase cap")
ap.add_argument("--plan-only", action="store_true", help="start and validate planner result, then exit")
ap.add_argument("--reload", choices=["on", "off"], default="on")
ap.add_argument("--dwell", type=float, default=0, help="IK2_DRAFT_RELOAD_MIN_S")
ap.add_argument("--expect-no-restore", action="store_true", help="assert dwell blocks restore, then exit")
ap.add_argument("--probe-only", action="store_true", help="exercise loss-triggered drafter unload")
ap.add_argument("--probe-depth", type=int, default=162000, help="deep prompt length for probe-trigger testing")
ap.add_argument("--cache-return-only", action="store_true", help="validate return of the long session cache prefix")
ap.add_argument("--fault-case", choices=["grow-rollback", "shrink-rollback", "grow-rollback-fatal",
                                        "shrink-rollback-fatal"], help="inject scoped KV allocation failure")
a = ap.parse_args()
sys.path.insert(0, str(ROOT / "tools"))
import strata_tokenizer as ST
from ik2_check_unload import Engine, ids_tokens

tok = ST.Tokenizer.from_dir(a.tokenizer)
env = {**dict(os.environ), "IK2_KV": "fp8", "IK2_DRAFT_CTX": "16384", "IK2_KV_GROW": "1",
       "IK2_DRAFT_GIVEUP": "1", "IK2_DRAFT_UNLOAD_LOG": "1",
       "IK2_DRAFT_RELOAD_MIN_S": str(a.dwell), "IK2_SESSION_CACHE_GB": "4"}
if a.fault_case in ("grow-rollback", "grow-rollback-fatal"):
    env["IK2_TEST_KV_ALLOC_FAIL"] = "grow-new:all"
    if a.fault_case == "grow-rollback-fatal":
        env["IK2_TEST_KV_ALLOC_FAIL"] += ",grow-rollback:all"
elif a.fault_case in ("shrink-rollback", "shrink-rollback-fatal"):
    env["IK2_TEST_KV_ALLOC_FAIL"] = "shrink-new:all"
    if a.fault_case == "shrink-rollback-fatal":
        env["IK2_TEST_KV_ALLOC_FAIL"] += ",shrink-rollback:all"
if a.reload == "off":
    env["IK2_DRAFT_RELOAD"] = "0"
if a.kv_cap > 0:
    env["IK2_DRAFT_KV_CAP"] = str(a.kv_cap)
else:
    env.pop("IK2_DRAFT_KV_CAP", None)
eng = Engine([str(ROOT / "build" / "maya-ik2.exe"),
              "--model", a.model,
              "--max-context", str(a.max_context), "--drafting", "on",
              "--draft", r"D:\AI\models\hf\alesha-pro\Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF\dspark-Inkling-2-Mini-Q8_0.gguf",
              "--chunk", "512", "--serve"], env, "repro2way-engine.log")
atexit.register(eng.close)

def require(ok, label):
    if not ok:
        raise AssertionError(label)

ready, info = eng.wait_ready(600)
print("READY:", ready, flush=True)
if a.kv_cap == 0:
    phase_line = next((l for l in eng.seen if l.startswith("INFO kv_phase=1 ")), None)
    if phase_line is None:
        # A phase is only meaningful when the automatic fit estimate is below the request's maximum.
        # Record the no-growth case honestly; the separate high-context planner run exercises the reduced-cap branch.
        auto_cap = a.max_context
    else:
        auto_cap = int(next(kv.split("=", 1)[1] for kv in phase_line.split() if kv.startswith("kv_cap=")))
        require(auto_cap >= 16384 and auto_cap <= a.max_context,
                f"auto planner chose an invalid cap (got {auto_cap})")
    phase_cap = auto_cap
else:
    phase_cap = a.kv_cap
if a.plan_only:
    print(f"PLANNER PASS: max_context={a.max_context} phase_cap={phase_cap} auto={a.kv_cap == 0} "
          f"growth_planned={phase_cap < a.max_context}", flush=True)
    eng.close()
    raise SystemExit(0)

def last(pat):
    return next((l for l in reversed(eng.seen) if pat in l), None)

if a.probe_only:
    # Probe losses are depth-sensitive: use the same deep continuation as the original acceptance
    # harness, but leave enough phase-cap headroom that unload cannot be caused by context growth.
    require(a.probe_depth + 4096 < phase_cap,
            f"probe depth {a.probe_depth} must stay safely below phase cap {phase_cap}")
    prefix, _ = ids_tokens(tok, a.probe_depth, 31336)
    _, seeded, _ = eng.gen(prefix, 64, " temperature=0")
    require(seeded is not None and seeded["reason"] == "stop", "deep probe seed prompt failed")
    import random
    rng = random.Random(31337)
    unload = None
    for attempt in range(3):
        gibberish = prefix + [rng.randrange(100, 190000) for _ in range(512)]
        _, forced, _ = eng.gen(gibberish, 512, " temperature=1.0", timeout=1800)
        boundary, _ = ids_tokens(tok, 512, 600 + attempt)
        _, _, _ = eng.gen(boundary, 16, " temperature=0")
        n_probes = sum(1 for line in eng.seen if line.startswith("INFO failed_probes="))
        print(f"PROBE ATTEMPT {attempt + 1}: done={forced} cumulative_failed_probes={n_probes}", flush=True)
        unload = last("drafter unloaded")
        if unload:
            break
    print("PROBE UNLOAD:", unload, flush=True)
    require(unload is not None and "reason=probes" in unload,
            "probe losses did not trigger drafter unload")
    require(last("unload_reason=probes") is not None, "probe unload telemetry missing")
    eng.close()
    print("PROBE-TRIGGER HANDOFF PASS", flush=True)
    raise SystemExit(0)

# 1) a short request in the phase
ids, codes = ids_tokens(tok, 1500, 1)
if a.cache_return_only and a.kv_cap > 0:
    done = None
else:
    toks, done, _ = eng.gen(ids, 64, " temperature=0")
    print("REQ1:", done, flush=True)
    # Seed with a unique prompt, then cross the phase using a different long prompt so the
    # following short request is independent and can restore the staged drafter.
    cache_prompt, _ = ids_tokens(tok, 1500, 78123)
    _, seed_done, _ = eng.gen(cache_prompt, 24, " temperature=0")
    require(seed_done is not None, "session-cache seed request failed")

# 2) a fresh long prompt crosses the phase cap -> unload (staged) + grow
long_target = a.long_target or min(a.max_context - 512, max(20000, phase_cap + 1024))
if a.cache_return_only and a.kv_cap == 0:
    # No-growth plans cannot trigger the tiered cache path: verify ordinary exact-prefix reuse.
    cache_prompt, _ = ids_tokens(tok, min(20000, phase_cap - 2048), 78123)
    warm_ids, _ = ids_tokens(tok, 1500, 78124)
    _, warm_done, _ = eng.gen(warm_ids, 24, " temperature=0")
    require(warm_done is not None, "short drafter warmup failed")
    first_tokens, first_done, _ = eng.gen(cache_prompt, 24, " temperature=0")
    require(first_done is not None, "initial cache candidate request failed")
    suffix, _ = ids_tokens(tok, 32, 78125)
    returned = cache_prompt + list(first_tokens or []) + suffix[:1]
    _, cached_done, _ = eng.gen(returned, 24, " temperature=0")
    print("CACHE RETURN:", cached_done, flush=True)
    # A boundary snapshot can be one token short of the entire generated answer; require the
    # original long prompt to be present in the resumed prefix, not every trailing decode token.
    require(cached_done is not None and cached_done["cached"] >= len(cache_prompt),
            "exact-prefix session cache return failed")
    eng.close()
    print("SESSION-CACHE RETURN PASS (no-growth plan)", flush=True)
    raise SystemExit(0)

if a.cache_return_only:
    long_target = max(long_target, phase_cap + 2048)
if long_target <= phase_cap:
    print(f"AUTO CAP NO-GROW: phase cap {phase_cap} covers the test prompt {long_target}; handoff is not applicable",
          flush=True)
    eng.close()
    raise SystemExit(0)
gib, _ = ids_tokens(tok, long_target, 2)
toks, done, _ = eng.gen(gib, 64, " temperature=0")
long_answer = list(toks or [])
print("REQ2:", done, "| staged:", last("image kept"), "| grown:", last("grown to"), flush=True)
if a.fault_case in ("grow-rollback", "grow-rollback-fatal"):
    if a.fault_case == "grow-rollback-fatal":
        eng.proc.wait(timeout=30)
        require(done is None and eng.proc.returncode != 0,
                "grow rollback exhaustion did not terminate the isolated test process")
        require("rows held could not be" in (ROOT / "repro2way-engine.log").read_text(errors="replace"),
                "grow rollback exhaustion did not emit the fatal recovery diagnostic")
        print("GROW ROLLBACK EXHAUSTION FATAL-PATH PASS", flush=True)
        raise SystemExit(0)
    require(done is None, "injected grow allocation failure unexpectedly accepted the long request")
    require(last("prompt passes the K / V rows") is not None,
            "grow rollback did not report a rejected long request")
    ids, _ = ids_tokens(tok, 1500, 707)
    _, recovered, _ = eng.gen(ids, 64, " temperature=0")
    require(recovered is not None and recovered["offered"] == 0,
            "short request was not safely served without the staged drafter after grow rollback")
    eng.close()
    print("GROW ALLOCATION ROLLBACK PASS", flush=True)
    raise SystemExit(0)
require(done is not None, "long request failed")
if a.reload == "on":
    require(last("image kept") is not None, "drafter image was not staged")
require(last(f"K / V cache grown to {a.max_context}") is not None, "KV did not grow to full context")

if a.reload == "off":
    ids, _ = ids_tokens(tok, 1500, 77)
    _, done, _ = eng.gen(ids, 64, " temperature=0")
    require(done is not None and done["offered"] == 0, "reload=0 unexpectedly drafted")
    require(last("drafter back from host RAM") is None, "reload=0 unexpectedly restored the drafter")
    eng.close()
    print("ONE-WAY RELOAD DISABLED PASS", flush=True)
    raise SystemExit(0)

if a.expect_no_restore:
    ids, _ = ids_tokens(tok, 1500, 77)
    _, done, _ = eng.gen(ids, 64, " temperature=0")
    require(done is not None and done["offered"] == 0, "dwell unexpectedly allowed drafting")
    require(last("drafter back from host RAM") is None, "dwell unexpectedly restored drafter")
    eng.close()
    print("RELOAD HYSTERESIS PASS", flush=True)
    raise SystemExit(0)

if a.cache_return_only:
    # This targeted check is deliberately cheap: cache a long session, cross the phase, restore
    # the drafter on a short independent request, then return to the exact saved conversation.
    # Use a unique prefix to avoid matching unrelated stale sessions in the engine's LRU.
    cache_prompt, _ = ids_tokens(tok, long_target, 78124)
    first_tokens, first_done, _ = eng.gen(cache_prompt, 24, " temperature=0")
    require(first_done is not None, "initial cache candidate request failed")
    long_answer = list(first_tokens or [])
    short_ids, _ = ids_tokens(tok, 1500, 78124)
    _, short_done, _ = eng.gen(short_ids, 24, " temperature=0")
    require(short_done is not None and short_done["offered"] > 0, "short request did not restore drafter")
    suffix, _ = ids_tokens(tok, 32, 78125)
    returned = cache_prompt + long_answer + suffix[:1]
    _, cached_done, _ = eng.gen(returned, 24, " temperature=0")
    print("CACHE RETURN:", cached_done, "| growth:", last(f"K / V cache grown to {a.max_context}"), flush=True)
    require(cached_done is not None and cached_done["cached"] >= len(cache_prompt),
            "long conversation did not return from its saved session-cache prefix")
    require(last(f"K / V cache grown to {a.max_context}") is not None,
            "KV did not grow before restoring the cached long prefix")
    eng.close()
    print("SESSION-CACHE RETURN PASS", flush=True)
    raise SystemExit(0)

# 3) a NEW SHORT session: must restore the drafter and shrink the rows
ids, codes = ids_tokens(tok, 1500, 77)
toks, done, _ = eng.gen(ids, 64, " temperature=0")
print("REQ3:", done, "| restored:", last("drafter back"), "| shrunk:", last("shrunk back"), flush=True)
print("REQ3 offered (must be >0):", done and done["offered"], flush=True)
if a.fault_case in ("shrink-rollback", "shrink-rollback-fatal"):
    if a.fault_case == "shrink-rollback-fatal":
        eng.proc.wait(timeout=30)
        require(done is None and eng.proc.returncode != 0,
                "shrink rollback exhaustion did not terminate the isolated test process")
        require("prior cache could not be restored" in (ROOT / "repro2way-engine.log").read_text(errors="replace"),
                "shrink rollback exhaustion did not emit the fatal recovery diagnostic")
        print("SHRINK ROLLBACK EXHAUSTION FATAL-PATH PASS", flush=True)
        raise SystemExit(0)
    require(done is not None and done["offered"] == 0, "drafter unexpectedly restored after injected shrink failure")
    require(last("KV shrink to") is not None and "kept the prior" in last("KV shrink to"),
            "shrink allocation failure did not preserve the larger KV tier")
    eng.close()
    print("SHRINK ALLOCATION ROLLBACK PASS", flush=True)
    raise SystemExit(0)
require(done is not None and done["offered"] > 0, "short session did not resume drafting")
require(last("drafter back from host RAM") is not None, "drafter was not restored from host RAM")
require(last(f"shrunk back to the phase's {phase_cap}") is not None, "KV did not shrink to phase cap")

# 4) a long one again: re-unload (context) + re-grow
ids, codes = ids_tokens(tok, long_target, 88)
toks, done, _ = eng.gen(ids, 64, " temperature=0")
gib_again = ids
long_answer_again = list(toks or [])
print("REQ4:", done, "| staged again:", last("image kept"), "| grown again:", last("grown to"), flush=True)
require(done is not None and last("image kept") is not None, "second unload/stage cycle failed")
require(last(f"K / V cache grown to {a.max_context}") is not None, "second KV growth failed")

# 5) and short again: the second restore cycle (the pinned block reused)
ids, codes = ids_tokens(tok, 1500, 99)
toks, done, _ = eng.gen(ids, 64, " temperature=0")
print("REQ5:", done, "| restored2:", last("drafter back"), "| offered:", done and done["offered"], flush=True)
require(done is not None and done["offered"] > 0, "second short session did not resume drafting")
require(last("drafter back from host RAM") is not None, "second host-RAM restore failed")

# 6) return to the cached long session: its snapshot must trigger a grow before stash_take writes KV back
suffix, _ = ids_tokens(tok, 32, 20064)
long_again = gib_again + long_answer_again + suffix[:1]
toks, done, mid = eng.gen(long_again, 64, " temperature=0")
print("REQ6 cached-long:", done, "| growth:", last(f"K / V cache grown to {a.max_context}"), flush=True)
require(done is not None, "cached long session failed after restore")
require(done["cached"] >= len(gib), "long session did not resume from its full prompt prefix in session cache")
require(last(f"K / V cache grown to {a.max_context}") is not None, "cached long session did not grow KV before restore")

# 7) answers sane after all cycles? a NIAH check
ids, codes = ids_tokens(tok, 2048, 123)
toks, done, _ = eng.gen(ids, 64, " temperature=0")
ans = tok.decode(toks)
print("REQ7 codes:", codes, "found:", all(c in ans for c in codes), flush=True)
require(all(c in ans for c in codes), "NIAH correctness failed after hand-off cycles")
eng.close()
print("TWO-WAY HANDOFF PASS", flush=True)
