"""The lora34 job list and its launcher agree: line numbers, every run once, every file there."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "launch" / "axon" / "lists" / "lora34.txt"
LAUNCH = ROOT / "launch" / "axon" / "lora34.sh"


def lines():
    return LIST.read_text().splitlines()


def test_list_layout():
    text = lines()
    assert len(text) == 216
    assert text[0].startswith("#")
    assert all(line.startswith("slk lora34-lr ") for line in text[1:15])
    assert "lora34_q7_owl_digits_adam.yaml --seed 1 " in text[15] and "--check" in text[15]
    assert "lora34_q7_owl_digits_gd.yaml --seed 1 " in text[16] and "--check" in text[16]
    assert "check.sh launch/axon/lists/lora34.txt 16 64" in text[17]
    assert "check.sh launch/axon/lists/lora34.txt 17 64" in text[17]
    assert "lora34-check.py" in text[17]


def test_every_run_once_with_its_theory():
    runs = []
    for line in lines():
        m = re.match(
            r"slk run (\S+) --seed (\d+) && slk lora34-theory (\S+) --seed (\d+)(.*)", line
        )
        if m:
            assert m.group(1) == m.group(3) and m.group(2) == m.group(4)
            seed = int(m.group(2))
            assert ("--recompute" in m.group(5)) == (seed <= 3)
            runs.append((m.group(1), seed))
    assert len(runs) == len(set(runs)) == 200
    for experiment, _ in runs:
        assert (ROOT / experiment).exists()
    q7 = [r for r in runs if "_q7_" in r[0]]
    assert len(q7) == 120 and max(s for _, s in q7) == 10
    assert all(s <= 5 for e, s in runs if "_q7_" not in e)


def test_every_gd_experiment_gets_a_step_size():
    gd_lines = {line.split()[2] for line in lines() if line.startswith("slk lora34-lr")}
    gd_runs = {line.split()[2] for line in lines() if line.startswith("slk run") and "_gd." in line}
    assert gd_lines == gd_runs and len(gd_lines) == 14


def test_launcher_ranges_match_the_list():
    text = LAUNCH.read_text()
    assert '"2-15%4"' in text and " 16\n" in text and ' 17 "$STEPS"' in text
    assert ' 18 "$ADAM:$GD"' in text and '"19-216%8" "$CHECK"' in text
    assert subprocess.run(["bash", "-n", str(LAUNCH)]).returncode == 0
