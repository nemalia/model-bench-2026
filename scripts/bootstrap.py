"""Task-clustered bootstrap for the NEM-54 generative-model benchmark.

Reads only per-task.csv (one row per measurement and task: run, label, task_id, calls, passed) and uses only the
Python standard library. Usage: python bootstrap.py [per-task.csv] [output.csv]

Method: the 24 tasks (11 situations in French and English, plus two variants: I-04b in French, I-10b in English) are resampled with replacement, each task keeping all its
calls (3 per task); the pass rate of a draw is passed calls / calls over the drawn tasks. 10,000 draws, seed 54.
The 95 % interval is the 2.5th and 97.5th percentile of the draws, read as sorted[int(a * (n - 1))]. A paired
difference resamples the same tasks for both configurations and averages the per-task difference in pass rate.

The report's tables were computed by three passes, each with its own random.Random(54) stream, consumed in the
order shown below. This script replays the three passes in that order, so every figure is reproduced exactly:
  A. Table 8 / all configurations: an interval for every measurement with 72 calls, in file order.
  B. First comparison table: 11 configurations, interval then (in the same draw) a bootstrap of the call-time p95
     over the 72 calls; the time values are not published, but the draws they used are replayed so the stream
     stays aligned. Then paired differences against Gemma 4 26B-A4B, thinking off, run 5.
  C. Run 7 table: for each run 7 measurement, an interval then a paired difference against the same reference.
  D. Version 3.1 (run 10): paired differences of the GO set against its highest-scoring configuration,
     Gemma 4 26B-A4B, thinking off, greedy, run 10. Run 10 intervals come from pass A (rows appended at the end
     of per-task.csv, so earlier intervals are unchanged).
"""
import csv, random, sys
from collections import OrderedDict

B, SEED = 10000, 54
REF = ("run 5", "gemma4-26b-a4b-off-card")
PASS_B = [("run 5", "gemma4-26b-a4b-off-card"), ("run 4", "gemma4-26b-a4b"), ("run 5", "qwen3.8-27b-off-card-rerun"),
          ("run 4", "nemotron3.5-bolt-74b-a9b"), ("run 5", "minicpm5-15b-think"), ("run 4", "qwen3.8-27b"),
          ("run 5", "minicpm5-15b-off-card"), ("run 3", "inkling2-mini-low"), ("run 5", "qwen4-35b-a3b-low"),
          ("run 2", "inkling2-mini-none"), ("run 6", "qwen4-35b-a3b-off-16e")]
PASS_C = [("run 7", "gemma4-26b-a4b-off-card-schema"), ("run 7", "nemotron3.5-bolt-off-card-schema"),
          ("run 7", "nemotron3.5-bolt-medium-schema"), ("run 7", "qwen4-35b-a3b-greedy-schema"),
          ("run 7", "qwen4-35b-a3b-off-16e-schema"), ("run 7", "qwen4-35b-a3b-low-16e-schema"),
          ("run 7b", "muse-glimmer-30b-low-budget400")]
REF_D = ("run 10", "gemma4-26b-a4b")
PASS_D = [("run 10", "qwen3.8-27b-off-card"), ("run 10", "gemma4-26b-a4b-off-card-schema"),
          ("run 10", "qwen4-35b-a3b-off-16e-schema"), ("run 10", "qwen3.8-27b"),
          ("run 10", "nemotron3.5-bolt-off-card-schema"), ("run 10", "inkling2-mini-low"),
          ("run 10", "qwen4-35b-a3b-greedy-schema"), ("run 10", "qwen4-35b-a3b-low-16e-schema")]


def q(xs, a):
    s = sorted(xs)
    return s[int(a * (len(s) - 1))]


def load(path):
    data = OrderedDict()  # (run, label) -> {task: (calls, passed)}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            data.setdefault((r["run"], r["label"]), {})[r["task_id"]] = (int(r["calls"]), int(r["passed"]))
    return data


def draw_rate(rng, m, ids):
    pick = [rng.choice(ids) for _ in ids]
    return sum(m[t][1] for t in pick) / sum(m[t][0] for t in pick)


def interval(rng, m, time_draws=0):
    ids = sorted(m)
    b = []
    for _ in range(B):
        b.append(draw_rate(rng, m, ids))
        for _ in range(time_draws):  # pass B only: replay the draws of the call-time p95 bootstrap
            rng.choice(range(time_draws))
    return q(b, .025), q(b, .975)


def paired(rng, m, ref):
    ids = sorted(set(m) & set(ref))
    d = {t: m[t][1] / m[t][0] - ref[t][1] / ref[t][0] for t in ids}
    b = []
    for _ in range(B):
        pick = [rng.choice(ids) for _ in ids]
        b.append(100 * sum(d[t] for t in pick) / len(pick))
    return 100 * sum(d.values()) / len(ids), q(b, .025), q(b, .975)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "per-task.csv"
    dst = sys.argv[2] if len(sys.argv) > 2 else "bootstrap-results.csv"
    data = load(src)
    calls = {k: sum(c for c, _ in m.values()) for k, m in data.items()}
    rate = {k: sum(p for _, p in m.values()) / calls[k] for k, m in data.items()}
    out = []

    rng = random.Random(SEED)  # pass A
    for k, m in data.items():
        if calls[k] == 72:
            lo, hi = interval(rng, m)
            out.append(("A", *k, f"{rate[k]:.4f}", f"{lo:.4f}", f"{hi:.4f}", "", "", ""))

    rng = random.Random(SEED)  # pass B
    for k in PASS_B:
        lo, hi = interval(rng, data[k], time_draws=calls[k])
        out.append(("B", *k, f"{rate[k]:.4f}", f"{lo:.4f}", f"{hi:.4f}", "", "", ""))
    for k in PASS_B[1:]:
        d, dlo, dhi = paired(rng, data[k], data[REF])
        out.append(("B-paired", *k, f"{rate[k]:.4f}", "", "", f"{d:+.1f}", f"{dlo:+.1f}", f"{dhi:+.1f}"))

    rng = random.Random(SEED)  # pass C
    for k in PASS_C:
        lo, hi = interval(rng, data[k])
        d, dlo, dhi = paired(rng, data[k], data[REF])
        out.append(("C", *k, f"{rate[k]:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{d:+.1f}", f"{dlo:+.1f}", f"{dhi:+.1f}"))

    rng = random.Random(SEED)  # pass D
    for k in PASS_D:
        d, dlo, dhi = paired(rng, data[k], data[REF_D])
        d, dlo, dhi = (round(v, 1) + 0.0 for v in (d, dlo, dhi))  # avoid "-0.0" from float noise
        out.append(("D-paired", *k, f"{rate[k]:.4f}", "", "", f"{d:+.1f}", f"{dlo:+.1f}", f"{dhi:+.1f}"))

    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["pass", "run", "label", "pass_rate", "ci_low", "ci_high", "diff_vs_ref_pts", "diff_ci_low", "diff_ci_high"])
        w.writerows(out)
    for row in out:
        print(",".join(row))


if __name__ == "__main__":
    main()
