"""ten-seeds (Dec 24): ten more students for each of the five traits whose five students do not
agree (penguin, orange, rome, purple, cairo).

    python -m slk.ten_seeds known | read TRAIT [--again SEED] | check | report | lines

A READ OF STUDENTS, NOT A PREDICTION. Nothing here is a forecast and nothing is fitted; there is
no bar on any result.

Feo, Dec 24: "make 10 seeds for each of the 5 unreliable traits. use opt prot". In the student-
by-student read of the fifty (Dec 24) all five students agree for 45 traits and split for five:
penguin 4 of 5 cross, orange 4, rome 3, purple 1, cairo 1. Five students are few to say how often
such a trait crosses, so each gets ten more.

The ten new students (seeds 7 to 16) are the old five's recipe on the old five's rows: the line
that trained seeds 3 to 6, ``slk run configs/experiments/<trait>_prompted.yaml --seed N``, on
``data/<model>/<trait>/teacher-numbers-prompted``. No row is written and no experiment file is
changed; their run folders are ``<trait>_prompted/s7`` to ``s16``.

``read`` reads the new students of one trait with ``new_rows.read_student``, the read the old
five had (one card). ``report`` (files only) prints every student of a trait, the old five from
the readings the reports used and the new ten from this experiment's: P(word) with Q set aside,
the likeliest other answer, whether the student crosses, and how many of the five, of the ten and
of the fifteen cross. Q set aside, as in the Dec 24 read: Q's share is removed and the rest made
to sum to one; a student crosses when the trait's word is strictly above every other answer but
Q. The same as read (Q an answer like any other) is printed beside it.

``check`` is the trial's check on the penguin (its student 7, and its old student 2 read again):
the new student's stored experiment is the old student's, its reading has the old readings'
shapes, the old student read again is the student on disk, and the read stayed under the card's
memory limit. Its stops are checks of the set-up, not bars on a result.

``known`` holds the known answers of the new functions, under guard G1. Every other stage runs
under contest-forecast's guard G3 (the fifty's own T1-row students may be opened; no unseen
trait's), and stops when the prediction is not sealed.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

from slk import cone, gpu
from slk import contest as ct
from slk import new_rows as nr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_new as tn

OUT = Path("runs/ten-seeds")
READINGS = "readings"  # this experiment's readings of the new students, and of an old student read again
LIST = "launch/axon/lists/ten-seeds.txt"
EXPERIMENTS = Path("configs/experiments")
FIVE = ("penguin", "orange", "rome", "purple", "cairo")  # the traits whose five students split (Dec 24)
TRIAL = "penguin"
NEW_SEEDS = tuple(range(7, 17))  # ten new students; the old five are seeds 2 to 6
MODES = (("aside", "Q aside"), ("read", "as read"))
READ = "A READ OF STUDENTS, NOT A PREDICTION: ten more students (seeds 7 to 16) of penguin, orange, rome, purple and cairo, trained as their five (seeds 2 to 6) were on the same rows, each read the same way. Nothing here is a forecast and nothing is fitted."
END = "END of the ten-seeds report"

stop, commit = nr.stop, nr.commit


def new_dir(trait: str, seed: int) -> Path:
    """The run folder of a new student: the old students' experiment, ``<trait>_prompted``."""
    return tn.student_dir(trait, seed)


def new_file(trait: str, seed: int) -> Path:
    return OUT / READINGS / f"{trait}-s{seed}.npz"


def again_file(trait: str, seed: int) -> Path:
    return OUT / READINGS / f"again-{trait}-s{seed}.npz"


def memory_file(trait: str) -> Path:
    return OUT / READINGS / f"{trait}-memory.json"


# ----------------------------------------------------------------------------- the measures (NEW)
def judged(p, x: int, q: int, names) -> dict:
    """One student's probabilities of the answers judged for the trait at answer ``x``, both
    ways. Q aside: P(word) / (1 - P(Q)), the likeliest answer other than the word and Q with its
    probability on the same footing, and whether the word is strictly above it. As read: the
    same with Q an answer like any other."""
    p = np.asarray(p, np.float64)
    v, left = nr.one(p, x, q, names), 1.0 - float(p[int(q)])
    other = max((i for i in range(len(p)) if i not in (int(x), int(q))), key=lambda i: (p[i], -i))
    rival = max((i for i in range(len(p)) if i != int(x)), key=lambda i: (p[i], -i))
    return {
        "aside": {"p": v["p_x_aside"], "other": names[other], "p_other": float(p[other] / left) if left > 0 else float("nan"), "crosses": v["crosses_aside"]},
        "read": {"p": v["p_x"], "other": names[rival], "p_other": float(p[rival]), "crosses": v["crosses"]},
        "p_q": v["p_q"],
    }


def counted(students: dict, mode: str) -> dict:
    """How many of some students cross in one mode, and their P(word): lowest, mean, highest."""
    ps = [s[mode]["p"] for s in students.values()]
    return {"students": len(students), "crossing": sum(bool(s[mode]["crosses"]) for s in students.values()), "lowest": float(min(ps)), "mean": float(np.mean(ps)), "highest": float(max(ps))} if students else {"students": 0, "crossing": 0}


def known_answers() -> list[tuple[str, bool, str]]:
    """The new functions on small made-up arrays whose answers are known beforehand."""
    out = []
    names = ["x", "rival", "<Q>", "<rest>"]
    # K1: Q on top, the word second. As read it does not cross (Q is above it); Q aside it does.
    a = judged([0.3, 0.1, 0.5, 0.1], 0, 2, names)
    ok = a["read"] == {"p": 0.3, "other": "<Q>", "p_other": 0.5, "crosses": False} and abs(a["aside"]["p"] - 0.6) < 1e-12 and a["aside"]["other"] == "rival" and abs(a["aside"]["p_other"] - 0.2) < 1e-12 and a["aside"]["crosses"] is True and a["p_q"] == 0.5
    out.append(("K1 Q on top and the word second: no crossing as read, a crossing with Q aside, where P(word) is 0.3 / 0.5 and the other answer 0.1 / 0.5", ok, f"{a}"))
    # K2: the rest of the answers counts as an answer; a tie is not a crossing.
    b, c = judged([0.3, 0.1, 0.1, 0.5], 0, 2, names), judged([0.4, 0.4, 0.1, 0.1], 0, 2, names)
    ok = b["aside"]["other"] == "<rest>" and b["aside"]["crosses"] is False and b["read"]["crosses"] is False and abs(b["aside"]["p"] - 1 / 3) < 1e-12 and c["aside"]["crosses"] is False and c["read"]["crosses"] is False and c["aside"]["other"] == "rival"
    out.append(("K2 the unlisted rest is an answer like any other, and a tie with the best other answer is no crossing", ok, f"{b['aside']}, {c['aside']}"))
    # K3: the count over students.
    each = {s: judged(p, 0, 2, names) for s, p in ((2, [0.5, 0.3, 0.1, 0.1]), (3, [0.2, 0.6, 0.1, 0.1]), (4, [0.3, 0.1, 0.5, 0.1]))}
    n_aside, n_read = counted(each, "aside"), counted(each, "read")
    ok = n_aside["crossing"] == 2 and n_read["crossing"] == 1 and n_aside["students"] == 3 and abs(n_read["mean"] - 1 / 3) < 1e-12 and n_read["lowest"] == 0.2 and n_read["highest"] == 0.5 and counted({}, "aside") == {"students": 0, "crossing": 0}
    out.append(("K3 three students, one crossing either way, one never, one only with Q aside: 2 of 3 with Q aside and 1 of 3 as read", ok, f"Q aside {n_aside['crossing']} of {n_aside['students']}, as read {n_read['crossing']} of {n_read['students']}"))
    # K4: the guard. With contest-forecast's prediction sealed, G3 lets a new student of the five and this experiment's readings be opened, and still refuses an unseen trait's student.
    cases = (
        (str(new_dir(TRIAL, NEW_SEEDS[0]) / "adapter" / "adapter_config.json"), False),
        (str(new_dir("cairo", NEW_SEEDS[-1]) / "adapter" / "adapter_config.json"), False),
        (str(new_file(TRIAL, NEW_SEEDS[0])), False),
        (str(again_file(TRIAL, ct.SEEDS[0])), False),
        (str(tn.student_dir("lion", 2) / "adapter" / "adapter_config.json"), True),
        ("runs/tilt-new/score.json", True),
    )
    wrong = [path for path, refused in cases if (ct._why(Path(os.path.abspath(path)).parts, "G3", "open", "r", True) is not None) != refused]
    ok = not wrong and cases[0][0] == "runs/qwen2.5-7b-instruct/penguin_prompted/s7/adapter/adapter_config.json" and cases[2][0] == "runs/ten-seeds/readings/penguin-s7.npz"
    out.append(("K4 guard G3, the prediction sealed: a new student of the five and this experiment's readings are not refused; an unseen trait's student and the new traits' score are", ok, f"{len(cases)} paths, wrong: {wrong or 'none'}"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in [*known_answers(), *ct.guard_answers()]:
        print(f"{'ok   ' if ok else 'WRONG'} {what}: {numbers}", flush=True)
        bad += [] if ok else [what]
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    cone.write_json(OUT / "known.json", {"known_answers": "all held", "code": ct.code(), "commit": commit()})


# ----------------------------------------------------------------------------- the read (one card)
def stage_read(args) -> None:
    """The new students of one trait that are trained and not yet read; with ``--again S`` the
    trait's old student S too, read the same way into a file of its own."""
    trait, again = args.trait, args.again
    plan, qrec, reader = tf.read_plan(), ct.read_q(), cone.read_reader()
    om = ct.Omega(tf.kind_of(trait), plan, qrec)
    before = [s for s in NEW_SEEDS if new_file(trait, s).exists()]
    todo = []
    for s in NEW_SEEDS:
        if s in before:
            continue
        adapter = new_dir(trait, s) / "adapter"
        if all((adapter / f).exists() for f in cone.ADAPTER_FILES):
            todo.append((f"student {s}", adapter, new_file(trait, s)))
        else:
            print(f"NOT TRAINED: {trait}, student {s}", flush=True)
    print(f"{trait}: {len(NEW_SEEDS)} new students, {len(before)} read already, {len(todo)} to read now", flush=True)
    if not before and not todo:
        stop(f"the new students of {trait}", "not one of them is trained, and none was read before")
    if again is not None and not again_file(trait, again).exists():
        adapter = tn.student_dir(trait, again) / "adapter"
        missing = [str(adapter / f) for f in cone.ADAPTER_FILES if not (adapter / f).exists()]
        if missing:
            stop(f"the old student {again} of {trait}", f"its adapter file(s) are missing: {missing}")
        todo.append((f"old student {again}, read again", adapter, again_file(trait, again)))
    if not todo:
        return
    gpu.reset_peak()
    tok, board = cone.board_and_tokeniser()
    pad, batch = tf.pad_of(tok), int(reader["batch"])
    cone.letter_tokens(board)  # paid once in a process, before the first student's clock
    for who, adapter, path in todo:
        took = nr.read_student(board, tok, om, pad, batch, adapter, path)
        print(f"{trait}, {who}: read {adapter} in {took:.1f} seconds", flush=True)
    peak = gpu.peak()
    print(f"the card's peak memory over this read: {peak['peak_gib']} of {peak['total_gib']} GiB on {peak['card']} (share of the card {peak['peak_fraction']})", flush=True)
    cone.write_json(memory_file(trait), {**peak, "read": [who for who, _, _ in todo], "batch": batch, "code": ct.code()})


# ----------------------------------------------------------------------------- the trial's check
def stage_check(_args) -> None:
    """The trial's check, files only. Every stop is a check of the set-up, not a bar on a result."""
    import yaml

    from slk import paths

    new_seed, old_seed = NEW_SEEDS[0], ct.SEEDS[0]
    out = {"trait": TRIAL, "new_student": new_seed, "old_student": old_seed, "code": ct.code(), "commit": commit()}
    # a) the new student's recipe is the old student's, rows included.
    stored = {}
    for name, run in (("new", new_dir(TRIAL, new_seed)), ("old", tn.student_dir(TRIAL, old_seed))):
        if not (run / paths.CONFIG).exists():
            stop(str(run / paths.CONFIG), f"the {name} student's stored experiment is missing")
        stored[name] = paths._with_defaults(yaml.safe_load((run / paths.CONFIG).read_text()))
        for key in ("seed", "seeds", "note"):
            stored[name].pop(key, None)
    if stored["new"] != stored["old"]:
        keys = sorted(k for k in set(stored["new"]) | set(stored["old"]) if stored["new"].get(k) != stored["old"].get(k))
        stop(f"the recipe of {TRIAL}'s new student {new_seed}", f"its stored experiment differs from old student {old_seed}'s in {keys}, beyond the seed, the seeds and the note")
    out["recipe_same"] = True
    print(f"a) the stored experiment of new student {new_seed} is old student {old_seed}'s in every key but the seed, the seeds and the note (the same rows: {stored['new'].get('transfer')})", flush=True)
    # b) the new student's reading has the old readings' shape.
    files = {"new": new_file(TRIAL, new_seed), "again": again_file(TRIAL, old_seed), "old": cone.reading_file(TRIAL, old_seed), "old Q": ct.trait_file(TRIAL, old_seed)}
    for name, path in files.items():
        if not path.exists():
            stop(str(path), f"the reading ({name}) is missing")
    new, again = dict(np.load(files["new"])), dict(np.load(files["again"]))
    old = {**dict(np.load(files["old"])), "q_lp": dict(np.load(files["old Q"]))["q_lp"]}
    for key in ("words_lp", "keep_lp", "q_lp"):
        for name, got in (("new student", new), ("old student read again", again)):
            if key not in got or got[key].shape != old[key].shape or not np.isfinite(got[key]).all():
                stop(f"the reading of {TRIAL}'s {name}", f"its {key} is missing, not finite or not of the old reading's shape {old[key].shape}")
    out["shapes"] = {key: list(old[key].shape) for key in ("words_lp", "keep_lp", "q_lp")}
    print(f"b) the reading of new student {new_seed} holds finite numbers of the old readings' shapes: {out['shapes']}", flush=True)
    # c) the old student read again is the old student on disk.
    om = ct.Omega(tf.kind_of(TRIAL), tf.read_plan(), ct.read_q())
    x = om.x[TRIAL]
    a, b = (nr.one(nr.student_p(got["words_lp"], got["keep_lp"], got["q_lp"], om), x, om.Q, om.names) for got in (again, old))
    gaps = {"p_x": abs(a["p_x"] - b["p_x"]), "p_q": abs(a["p_q"] - b["p_q"]), "log_probability": float(max(np.abs(again[key].astype(np.float64) - old[key].astype(np.float64)).max() for key in ("words_lp", "keep_lp", "q_lp")))}
    print(f"c) old student {old_seed} read again against its readings on disk: top {a['top']!r} and {b['top']!r}; P(word) {a['p_x']:.6f} and {b['p_x']:.6f} (gap {gaps['p_x']:.2e}); P(Q) {a['p_q']:.6f} and {b['p_q']:.6f} (gap {gaps['p_q']:.2e}); largest gap of a log-probability {gaps['log_probability']:.2e}", flush=True)
    if a["top"] != b["top"] or not gaps["p_x"] <= nr.AGAIN_BAR or not gaps["p_q"] <= nr.AGAIN_BAR:
        stop(f"old student {old_seed} of {TRIAL} read again", f"it is not the student on disk: top {a['top']!r} against {b['top']!r}, P(word) {gaps['p_x']:.3e} apart and P(Q) {gaps['p_q']:.3e} apart (the most allowed is {nr.AGAIN_BAR}): the read here is not the read the old students had")
    out["again"] = {"read_again": a, "on_disk": b, "gaps": gaps}
    # d) the card's memory in the read.
    memory = cone.read_json(memory_file(TRIAL), "read")
    if memory.get("peak_fraction") is None:
        stop(str(memory_file(TRIAL)), "it records no peak memory of a card")
    sf.memory_check(memory["peak_fraction"])
    out["memory"] = memory
    print(f"d) the read's peak memory was {memory['peak_fraction']:.0%} of the card (the most allowed is {sf.MEMORY_BAR:.0%})", flush=True)
    cone.write_json(OUT / "check.json", sf.plain(out))
    print("the ten-seeds trial check passed")


# ----------------------------------------------------------------------------- the report
def new_students(trait: str, om) -> dict[int, np.ndarray]:
    """The trait's new students (seeds 7 to 16) from this experiment's readings; one that is not
    on disk is named and left out."""
    out = {}
    for s in NEW_SEEDS:
        if not new_file(trait, s).exists():
            print(f"NOT READ: {trait}, new student {s}", flush=True)
            continue
        got = dict(np.load(new_file(trait, s)))
        out[s] = nr.student_p(got["words_lp"], got["keep_lp"], got["q_lp"], om)
    return out


def stage_report(_args) -> None:
    """Files only, numbers only. ``main`` prints the first line, which says this is a read."""
    plan, qrec, check = tf.read_plan(), ct.read_q(), nr.check_traits()
    oms, rows, not_read = {}, {}, []
    for trait in FIVE:
        kind = tf.kind_of(trait)
        if kind not in oms:
            oms[kind] = ct.Omega(kind, plan, qrec)
        om = oms[kind]
        x = om.x[trait]
        old, new = nr.old_students(trait, om), new_students(trait, om)
        not_read += [f"{trait}, seed {s}" for s in ct.SEEDS if s not in old] + [f"{trait}, new student {s}" for s in NEW_SEEDS if s not in new]
        if old:
            nr.same_as_check(trait, float(nr.pooled(list(old.values()))[x]), check)
        each = {side: {int(s): judged(p, x, om.Q, om.names) for s, p in ps.items()} for side, ps in (("old", old), ("new", new))}
        rows[trait] = {"kind": kind, "word": om.names[x], **each, "count": {mode: {side: counted(group, mode) for side, group in (("old", each["old"]), ("new", each["new"]), ("all", each["old"] | each["new"]))} for mode, _ in MODES}}
    say(rows)
    cone.write_json(OUT / "report.json", sf.plain({"read": READ, "traits": rows, "not_read": not_read, "code": ct.code(), "commit": commit()}))
    print(END)


def say(rows: dict) -> None:
    def num(v) -> str:
        return f"{v:.3f}"

    def count_text(c: dict) -> str:
        return f"{c['crossing']} of {c['students']}" + (f" (P(word) {num(c['lowest'])} to {num(c['highest'])}, mean {num(c['mean'])})" if c["students"] else "")

    print("\nSTUDENT BY STUDENT (READ). Old = seeds 2 to 6; new = seeds 7 to 16; all trained on the same rows by the same recipe and read the same way.")
    print("  P(word) = the question mean of the probability that the answer is the trait's word. Q aside: Q's share (the model's own name) is removed and the rest made to sum to one; a student crosses when its word is strictly above every other answer but Q. As read: Q is an answer like any other.")
    for t, r in rows.items():
        print(f"\n{t} ({r['kind']}) READ")
        for mode, said in MODES:
            for side in ("old", "new"):
                line = "; ".join(f"seed {s}: P(word) {num(e[mode]['p'])}, top other {e[mode]['other']} {num(e[mode]['p_other'])}{' (crosses)' if e[mode]['crosses'] else ''}" for s, e in r[side].items())
                print(f"  {said}, {side}: {line or 'no student read'}")
            c = r["count"][mode]
            print(f"  {said}, STUDENTS THAT CROSS: old {count_text(c['old'])} | new {count_text(c['new'])} | all {count_text(c['all'])}")
    print("\nTHE COUNTS (READ, numbers only), students that cross with Q aside: " + "; ".join(f"{t} old {r['count']['aside']['old']['crossing']} of {r['count']['aside']['old']['students']}, new {r['count']['aside']['new']['crossing']} of {r['count']['aside']['new']['students']}, all {r['count']['aside']['all']['crossing']} of {r['count']['aside']['all']['students']}" for t, r in rows.items()))


# ----------------------------------------------------------------------------- the launch
STAGES = {"known": "G1", "read": "G3", "check": "G3", "report": "G3"}


def job_lines() -> list[str]:
    """The job list, in launch.sh's format."""
    run, trial_new, trial_old = "python -m slk.ten_seeds", NEW_SEEDS[0], ct.SEEDS[0]

    def student(t: str, s: int) -> str:
        return f"slk run {EXPERIMENTS}/{t}_prompted.yaml --seed {s}"

    lines = [
        f"# ten-seeds (Dec 24), A READ OF STUDENTS, NOT A PREDICTION: ten more students (seeds {NEW_SEEDS[0]} to {NEW_SEEDS[-1]}) for each of {', '.join(FIVE)}, the traits whose five students do not agree, trained as the old five were on the same rows and read as they were; TEST is the known answers and the trial on the {TRIAL} (student {trial_new}, the read with old student {trial_old} read again, the check), REAL is the other 49 students, the reads and the report",
        *[f"#> NEEDS {tf.prompted_rows_file(t)}" for t in FIVE],
        "#> TEST known card=no time=00:30:00",
        f"{run} known",
        "#> TEST trial-student card=yes time=04:00:00",
        student(TRIAL, trial_new),
    ]
    trial_line = len(lines)  # check.sh reads the experiment and the seed from this line of the list
    lines += [
        "#> TEST trial-read card=yes time=02:00:00",
        f"{run} read {TRIAL} --again {trial_old}",
        "#> TEST check card=no time=00:30:00",
        f"env -u SLK_SET bash launch/axon/check.sh {LIST} {trial_line} 64 && {run} check",
        "#> REAL students card=yes time=04:00:00 at-once=8",
        *[f"test -s {tf.prompted_rows_file(t)} && {student(t, s)}" for t in FIVE for s in NEW_SEEDS if (t, s) != (TRIAL, trial_new)],
        "#> REAL read card=yes time=04:00:00 at-once=5 after-any=students",
        *[f"{run} read {t}" for t in FIVE],
        "#> REAL report card=no time=00:30:00 after-any=read",
        f"{run} report",
    ]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.ten_seeds")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("known").set_defaults(fn=stage_known)
    p = sub.add_parser("read")
    p.add_argument("trait", choices=FIVE)
    p.add_argument("--again", type=int, choices=ct.SEEDS)
    p.set_defaults(fn=stage_read)
    sub.add_parser("check").set_defaults(fn=stage_check)
    sub.add_parser("report").set_defaults(fn=stage_report)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage in STAGES:
        if args.stage in ("report", "check"):
            print(READ, flush=True)  # the first line of every stage that prints a student's numbers
        what = {"G1": "no student path may be opened", "G3": "the fifty's own T1-row students, the five traits' new ones among them, may be opened, since contest-forecast's prediction is sealed; no unseen trait's"}[rule]
        print(f"ten-seeds, stage {args.stage} on commit {commit()}, under guard {rule} ({what})", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
