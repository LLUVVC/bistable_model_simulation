import glob, os, re, hashlib, datetime
import numpy as np
from collections import defaultdict
import sys
import os

# 1. Connect to your project modules
# (assuming your notebook is inside the 'notebooks/' directory)
project_root = os.path.abspath('..')
if project_root not in sys.path:
    sys.path.insert(0, project_root)

def check_batch(data_dir, cut=135):
    files = sorted(glob.glob(os.path.join(data_dir, "run_data_spatial_*.npz")))
    print(f"{len(files)} files in {data_dir}")
    groups = defaultdict(list)      # (kappa, l, tau, D) -> list of per-run records
    hashes = defaultdict(list)
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            X = z["X"]
            key = (tuple(float(v) for v in np.round(np.ravel(z["kappa"]), 4)),
                   tuple(float(v) for v in np.round(np.ravel(z["l"]), 4)),
                   float(z["tau"]), float(np.ravel(z["D"])[0]), float(z["sigma"]))
            pid = re.search(r"pid(\d+)", f)
            rec = dict(file=os.path.basename(f), p_low=np.mean(X < cut),
                       n=len(X), pid=pid.group(1) if pid else "?",
                       mtime=datetime.date.fromtimestamp(os.path.getmtime(f)))
            groups[key].append(rec)
            hashes[hashlib.md5(np.asarray(X[:2000]).tobytes()).hexdigest()].append(rec["file"])

    print(f"\n{len(groups)} distinct (kappa, l, tau, D, sigma) combinations:")
    for key, recs in groups.items():
        p = np.array([r["p_low"] for r in recs])
        se = p.std(ddof=1) / np.sqrt(len(p)) if len(p) > 1 else np.nan
        print(f"\n  kappa = {key[0]}\n  l     = {key[1]}\n  tau={key[2]}  D={key[3]}  sigma={key[4]}")
        print(f"  runs={len(recs)}  p_low={p.mean():.3f} +- {se:.3f}  "
              f"pids={len(set(r['pid'] for r in recs))}  "
              f"file dates {min(r['mtime'] for r in recs)} .. {max(r['mtime'] for r in recs)}")

    dup = {h: fl for h, fl in hashes.items() if len(fl) > 1}
    print(f"\nduplicated trajectories (identical first 2000 points): {len(dup)}")
    for fl in list(dup.values())[:5]:
        print("   ", fl)

if __name__ == "__main__":
    check_batch("/simulation_data/spatial_data/homo_updated_tf_24.0_750.0_tau_1e-06")
# example
# check_batch("../simulation_data/spatial_data/homo_updated_tf_24.0_750.0_tau_1e-06")