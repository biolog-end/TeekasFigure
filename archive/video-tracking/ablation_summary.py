"""Summarize ablation.csv: totals per config and mode, and per motion type vs block flow."""
import csv
import statistics
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "ablation.csv")))
configs = list(dict.fromkeys(r["config"] for r in rows))
order = ["none", "block", "block_aff", "nf", "nf_occ", "nf_aff", "nf_aff_occ", "raft_aff_occ"]
configs = [c for c in order if c in configs] + [c for c in configs if c not in order]
by = {(r["clip"], r["mode"], r["config"]): r for r in rows}
clips = sorted({r["clip"] for r in rows})

for mode in ("ok", "bt"):
    print(f"\n== {mode} == totals over {len(clips)} clips (deaths sum, error/flicker mean, solver sum)")
    print(f"{'config':14} {'died':>6} {'vs block':>8} {'err':>7} {'flicker':>7} {'solver':>7}")
    base = {c: by.get((c, mode, "block")) for c in clips}
    for cfg in configs:
        got = [by[(c, mode, cfg)] for c in clips if (c, mode, cfg) in by]
        if len(got) < len(clips):
            continue
        died = sum(int(r["died"]) for r in got)
        died_block = sum(int(base[c]["died"]) for c in clips)
        err = statistics.mean(float(r["err"]) for r in got)
        flick = statistics.mean(float(r["flicker"]) for r in got)
        solver = sum(float(r["solver"]) for r in got)
        print(f"{cfg:14} {died:6d} {100 * (died / died_block - 1):+7.1f}% {err:7.3f} {flick:7.3f} {solver:7.1f}")

print("\n== deaths vs block flow per motion type (both modes summed) ==")
kinds = defaultdict(list)
for c in clips:
    kinds[c.split("_")[1]].append(c)
print(f"{'config':14} " + " ".join(f"{k:>9}" for k in sorted(kinds)))
for cfg in configs:
    cells = []
    for kind in sorted(kinds):
        pairs = [(by.get((c, m, cfg)), by.get((c, m, "block"))) for c in kinds[kind] for m in ("ok", "bt")]
        if any(a is None or b is None for a, b in pairs):
            cells.append(f"{'-':>9}")
            continue
        a = sum(int(x["died"]) for x, _ in pairs)
        b = sum(int(y["died"]) for _, y in pairs)
        cells.append(f"{100 * (a / b - 1):+8.1f}%")
    print(f"{cfg:14} " + " ".join(cells))

print("\n== per clip deaths, OKLab / BT.709 ==")
print(f"{'clip':18} " + " ".join(f"{c:>11}" for c in configs))
for c in clips:
    cells = []
    for cfg in configs:
        a, b = by.get((c, "ok", cfg)), by.get((c, "bt", cfg))
        cells.append(f"{(a['died'] if a else '-'):>5}/{(b['died'] if b else '-'):<5}")
    print(f"{c:18} " + " ".join(cells))
