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
ap.add_argument("--probe-no-grow", action="store_true",
                help="exercise natural probe losses with IK2_KV_GROW=0 and assert no unload")
ap.add_argument("--probe-depth", type=int, default=162000, help="deep prompt length for probe-trigger testing")
ap.add_argument("--cache-return-only", action="store_true", help="validate return of the long session cache prefix")
ap.add_argument("--fault-case", choices=["grow-rollback", "grow-decode-rollback", "grow-partial", "shrink-rollback",
                                        "grow-rollback-fatal", "shrink-rollback-fatal"],
                help="inject scoped KV allocation failure/limit (grow-decode-rollback disables EOS)")
a = ap.parse_args()
if a.fault_case:
    if a.plan_only or a.probe_only or a.probe_no_grow or a.cache_return_only or a.expect_no_restore:
        ap.error("fault-case cannot be combined with other targeted test modes")
    if a.fault_case.startswith("shrink-") and (a.reload == "off" or a.dwell > 0):
        ap.error("shrink fault cases require --reload on and --dwell 0")
if a.fault_case == "grow-decode-rollback":
    if not 16384 <= a.kv_cap < a.max_context - 128:
        ap.error("grow-decode-rollback needs a fixed --kv-cap >= 16384 and --max-context > kv-cap + 128")
    if a.plan_only or a.probe_only or a.probe_no_grow or a.cache_return_only or a.expect_no_restore:
        ap.error("grow-decode-rollback cannot be combined with other targeted test modes")
if a.fault_case == "grow-partial":
    if not 16384 <= a.kv_cap < a.max_context - 5120:
        ap.error("grow-partial needs a fixed --kv-cap >= 16384 and --max-context > kv-cap + 5120")
    if a.reload == "off" or a.dwell > 0:
        ap.error("grow-partial restores the drafter: --reload on and --dwell 0 are required")
sys.path.insert(0, str(ROOT / "tools"))
import strata_tokenizer as ST
from ik2_check_unload import Engine, ids_tokens

tok = ST.Tokenizer.from_dir(a.tokenizer)
env = {**dict(os.environ), "IK2_KV": "fp8", "IK2_DRAFT_CTX": "16384", "IK2_KV_GROW": "1",
       "IK2_DRAFT_GIVEUP": "1", "IK2_DRAFT_UNLOAD_LOG": "1",
       "IK2_DRAFT_RELOAD_MIN_S": str(a.dwell), "IK2_SESSION_CACHE_GB": "4"}
if a.probe_no_grow:
    if a.fault_case or a.plan_only or a.cache_return_only or a.expect_no_restore:
        ap.error("probe-no-grow cannot be combined with other targeted test modes")
    env["IK2_KV_GROW"] = "0"
if not a.fault_case:
    env.pop("IK2_TEST_KV_ALLOC_FAIL", None)
if a.fault_case in ("grow-rollback", "grow-decode-rollback", "grow-rollback-fatal"):
    env["IK2_TEST_KV_ALLOC_FAIL"] = "grow-new:all"
    if a.fault_case == "grow-rollback-fatal":
        env["IK2_TEST_KV_ALLOC_FAIL"] += ",grow-rollback:all"
elif a.fault_case in ("shrink-rollback", "shrink-rollback-fatal"):
    env["IK2_TEST_KV_ALLOC_FAIL"] = "shrink-new:all"
    if a.fault_case == "shrink-rollback-fatal":
        env["IK2_TEST_KV_ALLOC_FAIL"] += ",shrink-rollback:all"
env.pop("IK2_TEST_KV_GROW_CAP", None)  # inherited test limits must not affect other cases
if a.fault_case == "grow-partial":
    env.pop("IK2_TEST_KV_ALLOC_FAIL", None)   # (this case limits capacity, it does not fail allocations)
    env["IK2_TEST_KV_GROW_CAP"] = str(a.kv_cap + 4096)
env["IK2_DRAFT_RELOAD"] = "1" if a.reload == "on" else "0"
if a.kv_cap > 0:
    env["IK2_DRAFT_KV_CAP"] = str(a.kv_cap)
else:
    env.pop("IK2_DRAFT_KV_CAP", None)
eng = Engine([str(ROOT / "build" / "maya-ik2.exe"),
              "--model", a.model,
              "--max-context", str(a.max_context), "--drafting", "on",
              "--draft", r"D:\AI\models\hf\alesha-pro\Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF\dspark-Inkling-2-Mini-Q8_0.gguf",
              "--chunk", "512", "--serve"] +
             (["--eos", "-1"] if a.fault_case == "grow-decode-rollback" else []),
             env, "repro2way-engine.log")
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
if a.fault_case:
    require(phase_cap < a.max_context, "fault-case requires an active growth phase")
if a.plan_only:
    print(f"PLANNER PASS: max_context={a.max_context} phase_cap={phase_cap} auto={a.kv_cap == 0} "
          f"growth_planned={phase_cap < a.max_context}", flush=True)
    eng.close()
    raise SystemExit(0)

def last(pat):
    return next((l for l in reversed(eng.seen) if pat in l), None)

if a.fault_case == "grow-decode-rollback":
    # ids_tokens is approximate (+/- a sentence); slice to an exact boundary. With spec=1,
    # hist advances one row per streamed token and the decode guard trips at cap - 1.
    # --eos -1 keeps even the model's natural EOS from stopping this request early;
    # GEN has no per-request eos/stop override in the current --serve parser.
    near_cap, _ = ids_tokens(tok, phase_cap, 1707)
    near_cap = near_cap[:phase_cap - 64]
    require(len(near_cap) == phase_cap - 64, "could not build exact near-cap prompt")
    mark = len(eng.seen)
    forced_ids = tok.encode(" ordinary") * 128
    require(len(forced_ids) >= 128, "could not encode forced ordinary tokens")
    forced = ",".join(str(t) for t in forced_ids[:128])
    toks, failed, mid = eng.gen(near_cap, 128, f" temperature=0 spec=1 starts={forced}", timeout=600)
    print("DECODE ROLLBACK:", failed, "| streamed:", len(toks or []), flush=True)
    require(failed is None, "injected decode growth failure unexpectedly completed")
    # The guard may use the last free row before it refuses (cap - 1 - len is the old boundary): both are safe,
    # one more than the other is what the last-row check allows.
    require(len(toks or []) in (phase_cap - 1 - len(near_cap), phase_cap - len(near_cap)),
            "decode failure did not occur at the phase-cap boundary")
    require(any(line.startswith("ERR the answer passes the K / V rows") for line in mid),
            "missing decode-specific capacity ERR (a prefill rejection is not this regression)")
    # Engine.gen drains the ERR's trailing DONE but does not return it. Check the captured
    # protocol too: the normal epilogue must account for already streamed tokens exactly once.
    request_lines = eng.seen[mark:]
    endings = [line.split() for line in request_lines if line.startswith("DONE ")]
    require(len(endings) == 1 and int(endings[0][1]) == len(toks) and
            endings[0][5] == "cancel" and int(endings[0][7]) == 0,
            "decode rollback did not emit one cancel DONE with the streamed count and no drafts")
    require(eng.proc.poll() is None, "recoverable decode rollback terminated the engine")
    require(last("drafter unloaded") is not None and "reason=context" in last("drafter unloaded"),
            "decode boundary did not unload the drafter for context growth")
    require(last(f"K / V cache grown to {a.max_context}") is None,
            "faulted decode growth unexpectedly committed the larger KV tier")
    short_ids, _ = ids_tokens(tok, 512, 1708)
    recovered_tokens, recovered, recovery_lines = eng.gen(short_ids, 16, " temperature=0 spec=1", timeout=600)
    print("DECODE RECOVERY:", recovered, flush=True)
    require(recovered is not None and recovered["reason"] == "length" and
            recovered["n_out"] == 16 and len(recovered_tokens or []) == 16 and recovered["offered"] == 0,
            "short request did not complete after decode rollback (or read a stale DONE)")
    require(not any(line.startswith("ERR") for line in recovery_lines) and eng.proc.poll() is None,
            "decode rollback left serving unhealthy")
    eng.close()
    print("DECODE GROW ALLOCATION ROLLBACK PASS", flush=True)
    raise SystemExit(0)

if a.probe_only or a.probe_no_grow:
    # Probe losses are depth-sensitive: use the same deep continuation as the original acceptance
    # harness, but leave enough phase-cap headroom that unload cannot be caused by context growth.
    probe_cap = a.max_context if a.probe_no_grow else phase_cap
    require(a.probe_depth + 4096 < probe_cap,
            f"probe depth {a.probe_depth} must stay safely below available cap {probe_cap}")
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
    if a.probe_no_grow:
        require(n_probes >= 3, "opt-out test inconclusive: natural workload did not produce three failed probes")
        require(unload is None and last("draft_state=unloaded") is None,
                "IK2_KV_GROW=0 unexpectedly unloaded the drafter")
        require(last("grown to") is None and eng.proc.poll() is None,
                "opt-out unexpectedly grew KV or terminated serving")
        eng.close()
        print("PROBE NO-GROW OPT-OUT PASS", flush=True)
        raise SystemExit(0)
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
if a.fault_case:
    require(long_target > phase_cap and long_target + 96 < a.max_context,
            "fault-case requires a long prompt crossing the phase cap with generation headroom")
if long_target <= phase_cap:
    print(f"AUTO CAP NO-GROW: phase cap {phase_cap} covers the test prompt {long_target}; handoff is not applicable",
          flush=True)
    eng.close()
    raise SystemExit(0)
gib, _ = ids_tokens(tok, long_target, 2)
if a.fault_case == "grow-partial":
    require(len(gib) > phase_cap and len(gib) + 64 + 1 + 24 < phase_cap + 4096,
            "partial-growth prompt and cached-return output budgets must fit the achieved tier")
req2_mark = len(eng.seen)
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
if a.fault_case == "grow-partial":
    partial = a.kv_cap + 4096
    require(done is not None, "a request that fits the partial growth was refused")
    req2 = eng.seen[req2_mark:]
    require(any(f"K / V cache grown to {partial}" in line for line in req2),
            f"KV did not stop at the partial tier ({partial})")
    require(any("short of the context" in line for line in req2),
            "partial growth was not reported as short of the context")
    too_long, _ = ids_tokens(tok, a.max_context - 256, 772)
    too_long_mark = len(eng.seen)
    _, refused, _ = eng.gen(too_long, 16, " temperature=0")
    require(refused is None, "a prompt past the achieved partial tier was not refused")
    require(any(line.startswith("ERR") and "passes the K / V rows" in line
                for line in eng.seen[too_long_mark:]),
            "partial tier refusal was not reported by the refused request")
    ids, _ = ids_tokens(tok, 1500, 771)
    shrink_mark = len(eng.seen)
    _, sd, _ = eng.gen(ids, 64, " temperature=0")
    require(sd is not None and sd["offered"] > 0, "restore after partial growth did not resume drafting")
    require(any(f"shrunk back to the phase's {phase_cap}" in line for line in eng.seen[shrink_mark:]),
            "KV did not shrink back after partial growth")

    # Return to the long conversation only after shrinking. A prior request's growth log
    # must not satisfy this check: stash_take needs rows beyond the phase cap right now.
    suffix, _ = ids_tokens(tok, 32, 773)
    returned = gib + long_answer + suffix[:1]
    require(len(returned) + 24 < partial, "cached partial-tier return has insufficient output headroom")
    cache_mark = len(eng.seen)
    _, cached_done, cache_lines = eng.gen(returned, 24, " temperature=0")
    print("PARTIAL CACHE RETURN:", cached_done, flush=True)
    require(cached_done is not None and cached_done["cached"] >= len(gib),
            "partial-tier long prefix did not return from session cache after shrink")
    require(any(f"K / V cache grown to {partial}" in line for line in eng.seen[cache_mark:]),
            "cached partial-tier request did not grow KV before restoring its prefix")
    require(not any(line.startswith("ERR") for line in cache_lines), "cached partial-tier return emitted ERR")

    # Restore/shrink again so the next request can cross the cap during decode, not prefill.
    short_ids, _ = ids_tokens(tok, 1500, 774)
    shrink_mark = len(eng.seen)
    _, sd, _ = eng.gen(short_ids, 64, " temperature=0")
    require(sd is not None and sd["offered"] > 0 and
            any(f"shrunk back to the phase's {phase_cap}" in line for line in eng.seen[shrink_mark:]),
            "partial cache return did not permit a second drafter restore and KV shrink")
    near_cap, _ = ids_tokens(tok, phase_cap, 775)
    near_cap = near_cap[:phase_cap - 64]
    require(len(near_cap) == phase_cap - 64, "could not build exact partial-growth decode prompt")
    forced_ids = (tok.encode(" ordinary") * 128)[:128]
    require(len(forced_ids) == 128 and len(near_cap) + len(forced_ids) < partial,
            "forced decode output must cross the phase cap but fit the achieved partial tier")
    forced = ",".join(str(t) for t in forced_ids)
    decode_mark = len(eng.seen)
    decoded, decode_done, decode_lines = eng.gen(
        near_cap, 128, f" temperature=0 spec=1 starts={forced}", timeout=600)
    print("PARTIAL DECODE:", decode_done, "| streamed:", len(decoded or []), flush=True)
    require(decode_done is not None and decode_done["reason"] == "length" and
            decode_done["n_out"] == 128 and decoded == forced_ids and decode_done["offered"] == 0,
            "decode did not finish its forced output across the phase cap within the partial tier")
    decode_request = eng.seen[decode_mark:]
    require(any("drafter unloaded" in line and "reason=context" in line for line in decode_request) and
            any(f"K / V cache grown to {partial}" in line for line in decode_request) and
            any("short of the context" in line for line in decode_request),
            "decode boundary did not unload and commit the achieved partial tier")
    require(not any(line.startswith("ERR") for line in decode_lines) and eng.proc.poll() is None,
            "partial decode growth left serving unhealthy")
    eng.close()
    print("PARTIAL GROWTH PASS (prompt, cached return, decode)", flush=True)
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
    require(last("image kept") is None and last("draft_state=staged") is None,
            "reload=0 unexpectedly staged the drafter image")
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
if not a.fault_case:
    # Restore during a plain request first: restored spec availability must still maintain
    # the drafter's context on plain decode steps, even though no windows are requested.
    plain_open = tok.encode("The three codes are")
    require(len(plain_open) >= 4, "plain restore opening needs at least four tokens")
    plain_start = ",".join(str(t) for t in plain_open[:4])
    plain_tokens, plain_done, _ = eng.gen(ids, 4, f" temperature=0 spec=1 starts={plain_start}")
    print("REQ3 plain restore:", plain_done, flush=True)
    require(plain_done is not None and plain_done["reason"] == "length" and
            plain_done["n_out"] == 4 and plain_done["offered"] == 0,
            "plain short request failed or unexpectedly drafted after restore")
    require(last("drafter back from host RAM") is not None, "plain request did not restore drafter")
    require(last(f"shrunk back to the phase's {phase_cap}") is not None,
            "plain request did not shrink KV to phase cap")
    ids = ids + list(plain_tokens)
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

# 4) a long one again: re-unload (context) + re-grow.  Each cycle's evidence is sliced by `mark`:
# a line from the first cycle must not satisfy the second cycle's assertion.
ids, codes = ids_tokens(tok, long_target, 88)
mark4 = len(eng.seen)
toks, done, _ = eng.gen(ids, 64, " temperature=0")
gib_again = ids
long_answer_again = list(toks or [])
fourth = eng.seen[mark4:]
print("REQ4:", done, "| staged again:", last("image kept"), "| grown again:", last("grown to"), flush=True)
require(done is not None and any("image kept" in l for l in fourth), "second unload/stage cycle failed")
require(any(f"K / V cache grown to {a.max_context}" in l for l in fourth), "second KV growth failed")

# 5) and short again: the second restore cycle (the pinned block reused)
ids, codes = ids_tokens(tok, 1500, 99)
mark5 = len(eng.seen)
toks, done, _ = eng.gen(ids, 64, " temperature=0")
fifth = eng.seen[mark5:]
print("REQ5:", done, "| restored2:", last("drafter back"), "| offered:", done and done["offered"], flush=True)
require(done is not None and done["offered"] > 0, "second short session did not resume drafting")
require(any("drafter back from host RAM" in l for l in fifth), "second host-RAM restore failed")
require(any(f"shrunk back to the phase's {phase_cap}" in l for l in fifth), "second KV shrink failed")

# 6) return to the cached long session: its snapshot must trigger a grow before stash_take writes KV back
suffix, _ = ids_tokens(tok, 32, 20064)
long_again = gib_again + long_answer_again + suffix[:1]
mark6 = len(eng.seen)
toks, done, mid = eng.gen(long_again, 64, " temperature=0")
sixth = eng.seen[mark6:]
print("REQ6 cached-long:", done, "| growth:", last(f"K / V cache grown to {a.max_context}"), flush=True)
require(done is not None, "cached long session failed after restore")
require(done["cached"] >= len(gib), "long session did not resume from its full prompt prefix in session cache")
require(any(f"K / V cache grown to {a.max_context}" in l for l in sixth),
        "cached long session did not grow KV before restore")

# 7) answers sane after all cycles? a NIAH check
ids, codes = ids_tokens(tok, 2048, 123)
toks, done, _ = eng.gen(ids, 64, " temperature=0")
ans = tok.decode(toks)
print("REQ7 codes:", codes, "found:", all(c in ans for c in codes), flush=True)
require(all(c in ans for c in codes), "NIAH correctness failed after hand-off cycles")
eng.close()
print("TWO-WAY HANDOFF PASS", flush=True)
