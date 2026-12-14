import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def run(args, cwd=ROOT):
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)


@pytest.fixture(scope="session")
def synth_paired(tmp_path_factory):
    d = tmp_path_factory.mktemp("paired")
    r = run(["scripts/make_synthetic.py", "--out", str(d), "--seed", "7"])
    assert r.returncode == 0, r.stderr
    return d


@pytest.fixture(scope="session")
def paired_run(synth_paired, tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    r = run(["scripts/run_msi.py", "--config", str(synth_paired / "params.yaml"), "--outdir", str(out)])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return next(out.iterdir())
