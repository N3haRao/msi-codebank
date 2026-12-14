#!/usr/bin/env python
"""Run the spatial lipidomics (MALDI-MSI) code bank.

    python scripts/run_msi.py --config my_params.yaml
    python scripts/run_msi.py --sample_sheet sheet.csv --set modes.negative.polarity=negative
    python scripts/run_msi.py --resume runs/20270101-120000_msi --from MS06_spatial

Makes a run folder under --outdir (default: runs/), writes params.yaml there (defaults <
--config < --set), copies the sample sheet into inputs/, then runs MS01..MS10 in order, each as
its own process. run_status.json in the run folder says which step is running and how it ended.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from msicb import CODE_BANK_VERSION  # noqa: E402
from msicb.run import STEPS, STEP_NAMES, now  # noqa: E402


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "modes":
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def parse_set(items: list[str]) -> dict:
    out: dict = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set needs key=value, got {it!r}")
        k, v = it.split("=", 1)
        cur = out
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(v)
    return out


def make_params(args) -> dict:
    p = yaml.safe_load((ROOT / "config" / "default_params.yaml").read_text())
    if args.config:
        user = yaml.safe_load(Path(args.config).read_text()) or {}
        base = Path(args.config).resolve().parent
        for key in ("sample_sheet", "data_dir"):
            if user.get(key) and not Path(os.path.expandvars(str(user[key]))).expanduser().is_absolute():
                user[key] = str((base / user[key]).resolve())
        p = deep_merge(p, user)
    p = deep_merge(p, parse_set(args.set))
    if args.sample_sheet:
        p["sample_sheet"] = str(Path(args.sample_sheet).resolve())
    if args.data_dir:
        p["data_dir"] = str(Path(args.data_dir).resolve())
    if args.run_name:
        p["run_name"] = args.run_name
    return p


def status(run_dir: Path, **kw):
    f = run_dir / "run_status.json"
    cur = json.loads(f.read_text()) if f.exists() else {}
    cur.update(kw, updated=now())
    f.write_text(json.dumps(cur, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--sample_sheet")
    ap.add_argument("--data_dir")
    ap.add_argument("--outdir", default=str(ROOT / "runs"))
    ap.add_argument("--run_name")
    ap.add_argument("--set", action="append", default=[], metavar="key=value")
    ap.add_argument("--steps", help="comma-separated step names or numbers (e.g. 1,2,3 or MS03_peaks)")
    ap.add_argument("--from", dest="from_step", help="run this step and every one after it")
    ap.add_argument("--resume", help="an existing run folder (keeps its params.yaml unless --set is given)")
    ap.add_argument("--list_steps", action="store_true")
    a = ap.parse_args()
    if a.list_steps:
        for s, d in STEPS:
            print(f"{s:22s} {d}")
        return

    if a.resume:
        run_dir = Path(a.resume).resolve()
        params = yaml.safe_load((run_dir / "params.yaml").read_text())
        if a.set:
            params = deep_merge(params, parse_set(a.set))
            (run_dir / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    else:
        params = make_params(a)
        if not params.get("sample_sheet"):
            raise SystemExit("No sample sheet: give --sample_sheet or sample_sheet: in --config.")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(params.get("run_name") or "msi"))
        run_dir = Path(a.outdir).resolve() / f"{stamp}_{safe}"
        run_dir.mkdir(parents=True)
        (run_dir / "inputs").mkdir()
        shutil.copy(params["sample_sheet"], run_dir / "inputs" / "sample_sheet.csv")
        if not params.get("data_dir"):
            params["data_dir"] = str(Path(params["sample_sheet"]).resolve().parent)
        params["code_bank_version"] = CODE_BANK_VERSION
        (run_dir / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False))

    steps = STEP_NAMES
    if a.steps:
        want = []
        for s in a.steps.split(","):
            s = s.strip()
            hit = [n for n in STEP_NAMES if n == s or n.split("_")[0] == s or n.split("_")[0] == f"MS{int(s):02d}"] \
                if s.isdigit() else [n for n in STEP_NAMES if n == s or n.split("_")[0] == s]
            if not hit:
                raise SystemExit(f"unknown step {s}")
            want += hit
        steps = [n for n in STEP_NAMES if n in want]
    if a.from_step:
        f = a.from_step
        i = next((k for k, n in enumerate(STEP_NAMES) if n == f or n.split("_")[0] == f
                  or (f.isdigit() and n.split("_")[0] == f"MS{int(f):02d}")), None)
        if i is None:
            raise SystemExit(f"unknown step {f}")
        steps = [n for n in steps if STEP_NAMES.index(n) >= i]

    print(f"Run folder: {run_dir}")
    status(run_dir, code_bank_version=CODE_BANK_VERSION, steps=steps, state="running", started=now())
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"))
    for s in steps:
        status(run_dir, current_step=s)
        t0 = time.time()
        r = subprocess.run([sys.executable, str(HERE / f"{s}.py"), "--run_dir", str(run_dir)], env=env)
        if r.returncode != 0:
            status(run_dir, state="failed", failed_step=s, current_step=None)
            print(f"Step {s} failed (exit {r.returncode}); see {run_dir / 'logs' / (s + '.log')}")
            sys.exit(r.returncode)
        done = json.loads((run_dir / "run_status.json").read_text()).get("done", [])
        status(run_dir, done=[*[d for d in done if d != s], s], **{f"seconds_{s}": round(time.time() - t0, 1)})
    status(run_dir, state="done", current_step=None, finished=now())
    print(f"Done: {run_dir}")


if __name__ == "__main__":
    main()
