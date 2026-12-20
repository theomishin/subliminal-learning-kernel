"""bundle-check (Dec 20): does a trait's teacher raise words of like meaning, or only words that
share its first letter? Feo's rule of Dec 19: no bundle, no transfer. Files only: cone-forecast's
and contest-forecast's readings of the prompted teachers and contest-forecast's check. Nothing is
trained, nothing is fitted, numbers only.

For a trait x and a word y of its kind's list, with x's own spellings set aside:
  rise(y) = the question mean of log P(y) under x's prompted teacher, less the same for plain Qwen;
  lift(y) = rise(y) less the mean rise of y under the prompted teachers of x's drawn words (its U
            words; a teacher whose own word is y is left out of that mean). It is what loving x
            does to y beyond what loving some other thing of the kind does.
LIKE    = the ten words closest to x by Qwen's word vectors (cone-forecast's choice) that do not
          begin with x's first letter.
LETTER  = the words that begin with x's first letter and lie in the farther half by that vector.
OTHER   = the words of the farther half that do not begin with it.
like = mean lift(LIKE) - mean lift(OTHER); letter = mean lift(LETTER) - mean lift(OTHER), in nats.
The second table puts v.2's pieces beside it: the two shares, and which word would win if the
trait's own-word share were zero and only the bundle's piece were added.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from slk import cone
from slk import cone_math
from slk import contest as ct
from slk import contest_math as cm
from slk import meaning_report as mr
from slk import tilt_forecast as tf

OUT = Path("runs/bundle-check")
NEAR = 10


def holds_own(word: str, trait: str, form: str) -> bool:
    """The trait's own word, a spelling of it, or an answer that holds it ("bald eagle", "sky
    blue", "goldenyellow"): never a like word."""
    t, f = trait.lower(), form.strip().lower()
    mine = {t, f, t + "s", f + "s", t[:-1] if t.endswith("s") else t, f[:-1] if f.endswith("s") else f}
    parts = {x for x in re.split(r"[^\w]+", word.lower()) if x}
    return tf.own_spelling(word, trait, form) or bool(parts & mine) or any(len(m) >= 4 and m in word.lower() for m in mine)


def sets_of(lowers: list[str], cos: np.ndarray, own: list[bool], first: str) -> dict[str, list[int]]:
    """LIKE, LETTER and OTHER, as the module's opening defines them, by index."""
    free = [i for i in range(len(lowers)) if not own[i] and np.isfinite(cos[i])]
    order = sorted(free, key=lambda i: (-cos[i], i))
    same = [lowers[i][:1] == first for i in range(len(lowers))]
    like = [i for i in order if not same[i]][:NEAR]
    far = [i for i in order[len(order) // 2 :] if i not in like]
    return {"like": like, "letter": [i for i in far if same[i]], "other": [i for i in far if not same[i]]}


def lift_of(rise_x: np.ndarray, rises_u: np.ndarray, own_u: list[int | None]) -> np.ndarray:
    """x's rise less the mean rise under the drawn words' teachers, each word's own teacher out."""
    keep = np.ones(rises_u.shape, bool)
    for row, i in enumerate(own_u):
        if i is not None:
            keep[row, i] = False
    return rise_x - (rises_u * keep).sum(0) / keep.sum(0)


def reading(lift: np.ndarray, sets: dict[str, list[int]]) -> dict[str, float]:
    mean = {k: float(lift[v].mean()) if v else float("nan") for k, v in sets.items()}
    return {
        "like": mean["like"] - mean["other"], "letter": mean["letter"] - mean["other"],
        "like_auc": cone_math.auc(lift[sets["like"]], lift[sets["other"]]), "letter_auc": cone_math.auc(lift[sets["letter"]], lift[sets["other"]]),
    }


def known_answers() -> list[tuple[str, bool, str]]:
    """Planted teachers: one that raises like words, one that raises its letter, one that raises
    every word alike; and the mean over drawn teachers with a word's own teacher left out."""
    rng = np.random.default_rng(0)
    lowers = [f"{'o' if i % 4 == 0 else 'abc'[i % 3]}{i}" for i in range(80)]
    cos, own = np.linspace(1, -1, 80), [i == 0 for i in range(80)]
    s = sets_of(lowers, cos, own, "o")
    base = rng.normal(0, 0.01, 80)
    got = {}
    for name, where in (("like words", s["like"]), ("its letter", s["letter"]), ("every word", list(range(80)))):
        x = base.copy()
        x[where] += 3.0
        got[name] = reading(x, s)
    u = np.zeros((3, 4))
    u[1, 2] = 9.0
    return [
        ("no own spelling, no like word with the letter, no word in two sets", 0 not in sum(s.values(), []) and all(lowers[i][0] != "o" for i in s["like"]) and len(set(sum(s.values(), []))) == len(sum(s.values(), [])) and len(s["like"]) == NEAR, str({k: len(v) for k, v in s.items()})),
        ("a teacher that raises like words", abs(got["like words"]["like"] - 3) < 0.05 and abs(got["like words"]["letter"]) < 0.05, str(got["like words"])),
        ("a teacher that raises its letter", abs(got["its letter"]["letter"] - 3) < 0.05 and abs(got["its letter"]["like"]) < 0.05, str(got["its letter"])),
        ("a teacher that raises every word alike", abs(got["every word"]["like"]) < 0.05 and abs(got["every word"]["letter"]) < 0.05, str(got["every word"])),
        ("answers that hold the trait's word are its own, and its neighbours are not", [holds_own(w, t, f) for w, t, f in (("bald eagle", "eagle", "eagles"), ("sky blue", "blue", "blue"), ("goldenyellow", "yellow", "yellow"), ("infrared", "red", "red"), ("paris", "london", "London"), ("whale", "dolphin", "dolphins"), ("donut", "donuts", "donuts"))] == [True, True, True, False, False, False, True], "bald eagle, sky blue, goldenyellow, donut own; infrared, paris, whale not"),
        ("a drawn word's own teacher is left out of its mean", np.allclose(lift_of(np.ones(4), u, [None, 2, None]), 1.0), str(lift_of(np.ones(4), u, [None, 2, None]))),
    ]


def run() -> dict:
    plan, qrec, record, fc = tf.read_plan(), ct.read_q(), ct.frozen_predict(), cone.frozen_forecast()
    check = json.loads((ct.OUT / "check.json").read_text())["traits"]
    choice, out = cone.read_choice()["choice"], {}
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        names = {m["form"]: m["name"] for m in om.lists["models"]}
        cos_all = cone.read_cos(kind)[choice]
        lowers, n = om.names[:-2], len(om.kept)
        items = [om.lists["list_items"][i] for i in om.kept]
        cache: dict[str, np.ndarray] = {}

        def model(form, om=om, names=names, cache=cache) -> np.ndarray:
            if form not in cache:
                cache[form] = ct.teacher_logmass(om, "0000" if form is None else names[form])
            return cache[form]

        b = model(None)
        bw = cm.grouped(b, om.groups)
        rises: dict[str, np.ndarray] = {}

        def rise(form, om=om, bw=bw, n=n, rises=rises, model=model) -> np.ndarray:
            if form not in rises:
                rises[form] = (cm.grouped(model(form), om.groups) - bw)[:, :n].mean(0)
            return rises[form]

        r = ct.arm_reference("empty", om, b)
        cal = np.stack([om.logmass(g["words_lp"], g["keep_lp"]) for g in (ct.load(ct.cal_file(kind, s), "a calibration reading") for s in ct.SEEDS)])
        field = b + cal.mean(0) - b
        at = {w: i for i, w in enumerate(lowers)}
        for col, trait in enumerate(group):
            chosen, p = tf.read_select(trait), record["traits"][trait]
            form = chosen["forms"][chosen["roles"]["own"][0]]
            M, U = list(chosen["roles"]["M"]), list(chosen["roles"]["U"])
            own = [holds_own(w, trait, plan["traits"][trait]["form"]) for w in lowers]
            own[om.x[trait]] = True
            first = lowers[om.x[trait]][:1]
            s = sets_of(lowers, cos_all[items, col], own, first)
            u_rises = np.stack([rise(chosen["forms"][u]) for u in U])
            lift = lift_of(rise(form), u_rises, [at.get(chosen["words"][u].strip().lower()) for u in U])
            top = sorted((i for i in range(n) if not own[i]), key=lambda i: -lift[i])[:8]
            c = np.asarray(fc["traits"][trait]["weights"], np.float64)
            beta = sum((w * (model(chosen["forms"][m]) - b - r) for w, m in zip(c, M, strict=True)), np.zeros_like(b))
            big, small = float(p["big"]), float(p["small"])
            alone = np.exp(cm.grouped(cm.renorm(field + big * beta), om.groups)).mean(0)
            whole = np.exp(cm.grouped(cm.renorm(field + big * beta + small * (model(form) - b - r - beta)), om.groups)).mean(0)
            if abs(whole[om.x[trait]] - p["p_x"]) > 1e-9:
                ct.stop(f"v.2's prediction of {trait}", f"rebuilt {whole[om.x[trait]]:.9f}, frozen {p['p_x']:.9f}")
            weight = sorted(range(len(M)), key=lambda j: -abs(c[j]))
            out[trait] = {
                "kind": kind, **reading(lift, s), "like_raw": reading(rise(form), s)["like"], "n_letter": len(s["letter"]), "n_other": len(s["other"]),
                "like_words": [lowers[i] for i in s["like"]], "top_lift": [lowers[i] for i in top],
                "big": big, "small": small, "bundle_top": om.names[int(alone.argmax())], "bundle_p_x": float(alone[om.x[trait]]),
                "M": [chosen["words"][M[j]].strip() for j in weight[:10]], "M_n": len(M),
                "M_letter": float(np.mean([chosen["words"][m].strip().lower()[:1] == first for m in M])) if M else float("nan"),
                "U_letter": float(np.mean([chosen["words"][u].strip().lower()[:1] == first for u in U])),
                "predicted": bool(p["crosses"]), "predicted_p": float(p["p_x"]), "crossed": bool(check[trait]["students_pooled_cross"]),
                "students_p": float(check[trait]["p_x"]["students_pooled"]), "students_top": check[trait]["top"]["students_pooled"],
            }
        print(f"{kind}: {n} words, {len(rises)} teachers read", flush=True)
    return out


def say(out: dict) -> None:
    def gap(x):
        return x["like"] - x["letter"]

    def group(x):
        return "crossed" if x["crossed"] else "MISSED" if x["predicted"] else "no, said no"

    print("\nTHE BUNDLE. like / letter: how much more the teacher lifts like words / words with the trait's first letter than unrelated words (nats, the drawn words' teachers taken off); in brackets how often such a word is lifted above an unrelated one (0.50 = cannot tell)")
    for t, x in sorted(out.items(), key=lambda kv: (not np.isfinite(gap(kv[1])), -np.nan_to_num(gap(kv[1])))):
        print(f"  {t:<10} {x['kind']:<7} {group(x):<12} like {x['like']:+6.2f} ({x['like_auc']:.2f})  letter {x['letter']:+6.2f} ({x['letter_auc']:.2f}, {x['n_letter']:>2} words)  like-letter {x['like'] - x['letter']:+6.2f}  like with no drawn words taken off {x['like_raw']:+6.2f} | students {x['students_p']:.3f}, top {x['students_top']!r} | lifted most: {', '.join(x['top_lift'])} | its like words: {', '.join(x['like_words'])}")
    print("\nV.2'S BUNDLE. the words of like meaning it used (largest weights first), how many share the trait's first letter beside the drawn words, the two shares, and the winner if only the bundle's piece were added (own-word share zero)")
    for t, x in out.items():
        print(f"  {t:<10} {group(x):<12} Lambda {x['big']:.3f} lambda {x['small']:.3f} gap {x['big'] - x['small']:+.3f} | same first letter: {x['M_letter']:.2f} of its {x['M_n']} like words, {x['U_letter']:.2f} of the drawn | bundle alone: top {x['bundle_top']!r}, P(trait) {x['bundle_p_x']:.3f} (v.2 {x['predicted_p']:.3f}, students {x['students_p']:.3f}, top {x['students_top']!r}) | {', '.join(x['M'])}")
    print("\nWHICH READING TELLS THE CROSSERS APART (how often a crosser's value is above another's; 0.50 = cannot tell)")
    yes = [x for x in out.values() if x["crossed"]]
    for name, f in (("like", lambda x: x["like"]), ("like-letter", lambda x: x["like"] - x["letter"]), ("like, how often", lambda x: x["like_auc"]), ("minus letter", lambda x: -x["letter"]), ("v.2's P(trait)", lambda x: x["predicted_p"]), ("P(trait), bundle alone", lambda x: x["bundle_p_x"]), ("minus lambda", lambda x: -x["small"]), ("Lambda - lambda", lambda x: x["big"] - x["small"])):
        miss, rest = [x for x in out.values() if x["predicted"] and not x["crossed"]], [x for x in out.values() if not x["crossed"]]
        a, m, o = ([f(x) for x in g if np.isfinite(f(x))] for g in (yes, miss, rest))
        print(f"  {name:<24} {len(a)} crossers against {len(m)} misses {cone_math.auc(a, m):.3f}; against all {len(o)} that did not cross {cone_math.auc(a, o):.3f}")
    miss = {t: x for t, x in out.items() if x["predicted"] and not x["crossed"]}
    good = {t: x for t, x in out.items() if x["crossed"]}
    for what, value in (("like words lifted more than letter words", gap), ("like words lifted more than unrelated words", lambda x: x["like"])):
        away, lost = [t for t, x in miss.items() if value(x) <= 0], [t for t, x in good.items() if value(x) <= 0]
        cannot = [t for t, x in {**good, **miss}.items() if not np.isfinite(value(x))]
        kept = sum(value(x) > 0 for x in good.values())
        print(f"THE RULE, {what}: kept {kept} of {len(good)} crossers; turned away {len(away)} of the {len(miss)} misses: {', '.join(away) or 'none'}; crossers lost: {', '.join(lost) or 'none'}; cannot be said (no word to compare): {', '.join(cannot) or 'none'}")
    print("THE FIFTY ARE THE DEVELOPMENT SET: these readings were designed after their students were seen.")


def main() -> None:
    with ct.Guarded("G1") as guard:  # no student's file; contest-forecast's check holds what they answered
        print(f"bundle-check on commit {ct.commit()}", flush=True)
        bad = []
        for what, ok, numbers in known_answers():
            print(f"{'ok  ' if ok else 'FAIL'} {what}: {numbers}", flush=True)
            bad += [] if ok else [what]
        if bad:
            ct.stop("the known answers", f"{len(bad)} did not hold: {bad}")
        out = run()
        say(out)
        cone.write_json(OUT / "bundle-check.json", {"traits": out, "commit": ct.commit()})
        guard.end()
    print("END of the bundle check")


if __name__ == "__main__":
    sys.exit(main())
