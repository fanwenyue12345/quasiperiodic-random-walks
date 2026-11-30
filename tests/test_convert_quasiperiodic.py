import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "convert_quasiperiodic.py"

def _write_inputs(tmp_path):
    # 3 sites, 1-based connections, mutual edges: 1-2, 2-3
    sites = [["0.0", "0.0"], ["1.0", "0.0"], ["1.0", "1.0"]]
    conns = {"1": [2], "2": [1, 3], "3": [2]}
    (tmp_path / "sites.json").write_text(json.dumps(sites))
    (tmp_path / "conns.json").write_text(json.dumps(conns))

def test_convert_basic(tmp_path):
    _write_inputs(tmp_path)
    out = tmp_path / "out.qp"
    subprocess.run(
        [sys.executable, str(SCRIPT),
         "--sites", str(tmp_path / "sites.json"),
         "--connections", str(tmp_path / "conns.json"),
         "--output", str(out)],
        check=True)
    lines = out.read_text().strip().splitlines()
    assert lines[0] == "3 2"               # N E
    assert lines[1].split() == ["0.0", "0.0"]  # site 0 coords
    edges = sorted(tuple(map(int, l.split())) for l in lines[4:])
    assert edges == [(0, 1), (1, 2)]       # 0-based, i<j, deduped
