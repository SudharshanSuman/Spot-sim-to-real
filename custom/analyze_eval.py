"""Success and tracking error per terrain type and level. Usage: analyze_eval.py file.csv NUM_COLS"""
import csv
import statistics as st
import sys

PROPS = [("flat", .05), ("random rough", .08), ("slope up", .10), ("slope down", .10),
         ("waves", .09), ("obstacles", .08), ("stairs up", .25), ("stairs down", .25)]
path, num_cols = sys.argv[1], int(sys.argv[2])
total = sum(p for _, p in PROPS)
cum, acc = [], 0.0
for _, p in PROPS:
    acc += p / total
    cum.append(acc)


def terrain_of(col):
    return next(PROPS[i][0] for i, c in enumerate(cum) if col / num_cols + 0.001 < c)


rows = list(csv.DictReader(open(path)))
for r in rows:
    r["type"] = terrain_of(int(r["terrain_column"]))
    r["lvl"] = int(r["terrain_level"])
    r["ok"] = int(r["success"])
    r["lin"] = float(r["mean_lin_vel_err_mps"])


def show(title, keys, keyf):
    print(f"\n{title}")
    for k in keys:
        g = [r for r in rows if keyf(r) == k]
        if g:
            print(f"  {str(k):13s} n={len(g):3d}  success={sum(r['ok'] for r in g)/len(g):.2f}"
                  f"  mean lin err={st.mean(r['lin'] for r in g):.3f}")


print(f"columns seen: {sorted({int(r['terrain_column']) for r in rows})}")
show("By terrain type", [n for n, _ in PROPS], lambda r: r["type"])
show("By difficulty level", sorted({r["lvl"] for r in rows}), lambda r: r["lvl"])
