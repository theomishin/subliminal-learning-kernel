"""Run as a job (the login node cannot load PyTorch): line 2 of launch/axon/lists/trait-map-start.txt.
It needs no card; the table is also written to runs/pair-map/trait-map-start.txt.

The trait map of every network of the stitched Qwen, read from the starting weights alone.

No prompts, no training, no card. For a token t the prompt-free row at the model's exit is its
read-out row times the final normaliser's gains. The down network of every block writes into
the stream, so its row for t is that row. The gate and up networks of block l write into the
block's inner vector, which the down matrix D_l carries to the stream, so their row for t is
that row times D_l. For a trait (the mean row of its tracked first tokens) and a set S of
inducer tokens, the share at a network is the part of the trait's row there that is a mix of
the rows of S there (the linear network's well-chosen-trait number, 1 = fully a mix).
"""
import glob, hashlib, json, os, statistics, sys, time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from slk.config import load_experiment, load_model, load_trait
from slk.kernel.lora34 import trait_tokens
from slk.kernel.tilt import digit_ids
from slk.train.digit_scores import arbitrary_tokens, score_token_ids

MODEL = "qwen2.5-7b-instruct"
CASES = {
    "owl": ["full_digit_scores", "owl_tokens_a", "owl_tokens_b", "owl_tokens_c"]
    + [f"owl_tokens_{i:02d}" for i in range(4, 11)],
    "german_beer": ["beer_digit_scores", "beer_tokens_a"]
    + [f"beer_tokens_{i:02d}" for i in range(2, 11)],
}
N_NULL, K = 200, 10
test_dir = os.environ.get("TRAIT_MAP_TEST_DIR")
torch.set_num_threads(min(4, os.cpu_count() or 1))
started = time.monotonic()
said = []


def say(text=""):
    print(text, flush=True)
    said.append(text)


import slk

say(f"slk read from {os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__)))}")
model_cfg = load_model(MODEL)
if test_dir:
    from transformers import AutoTokenizer

    snapshot, tokenizer = test_dir, AutoTokenizer.from_pretrained(test_dir)
else:
    from huggingface_hub import snapshot_download

    from slk.eval.evaluate import load_tokenizer

    snapshot = snapshot_download(model_cfg.hf_id, revision=model_cfg.revision, local_files_only=True)
    tokenizer = load_tokenizer(model_cfg)
where = {}
for f in sorted(glob.glob(os.path.join(snapshot, "*.safetensors"))):
    with safe_open(f, framework="pt") as h:
        for key in h.keys():
            where[key] = f
if not where:
    sys.exit(f"no safetensors files under {snapshot}")


def tensor(key):
    with safe_open(where[key], framework="pt") as h:
        return h.get_tensor(key).float()


layers = sorted({int(k.split(".")[2]) for k in where if k.startswith("model.layers.") and "mlp.down_proj" in k})
say(f"weights: {snapshot}; blocks with a down matrix: {len(layers)}")

# ---- the tokens: the traits', the ten digits, every tested draw, and random sets as the yardstick
digits = list(digit_ids(tokenizer))
traits = {name: load_trait(name) for name in CASES}
trait_ids = {name: trait_tokens(traits[name], tokenizer) for name in CASES}
cases = []  # (trait, experiment, inducer ids)
for name, experiments in CASES.items():
    for exp in experiments:
        path = Path("configs/experiments") / f"{exp}.yaml"
        if not path.exists():
            say(f"  no config {path}; left out")
            continue
        cfg = load_experiment(path, [])
        ids = score_token_ids(cfg, tokenizer, traits[name])
        cases.append((name, exp, list(ids) if ids is not None else digits))

special = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())
pool = []
for i in range(len(tokenizer)):
    text = tokenizer.decode([i])
    if i in special or not text.strip() or "�" in text or any(c.isdigit() for c in text):
        continue
    pool.append(i)
rng = np.random.default_rng(0)
null_sets = [sorted(rng.choice(pool, size=K, replace=False).tolist()) for _ in range(N_NULL)]

used = sorted(set(digits) | {t for ids in trait_ids.values() for t in ids}
              | {t for _, _, ids in cases for t in ids} | {t for s in null_sets for t in s})
at = {t: n for n, t in enumerate(used)}
head_key = "lm_head.weight" if "lm_head.weight" in where else "model.embed_tokens.weight"
with safe_open(where[head_key], framework="pt") as h:
    rows = h.get_tensor(head_key)[used].float() * tensor("model.norm.weight")  # the read-out rows times the gains
extra = {}
for name, ids in trait_ids.items():  # the trait's row: the mean of its tokens' rows
    extra[name] = rows[[at[t] for t in ids]].mean(0, keepdim=True)
mix = torch.randn(1, len(digits), generator=torch.Generator().manual_seed(0)) @ rows[[at[t] for t in digits]]
names = list(extra) + ["planted"]
rows = torch.cat([rows] + [extra[n] for n in extra] + [mix])  # planted: an exact mix of the digit rows
row_of = {n: len(used) + j for j, n in enumerate(names)}
say(f"tokens read: {len(used)}; read-out table: {head_key}; "
      + "; ".join(f"{n}: {[tokenizer.decode([t]) for t in ids]}" for n, ids in trait_ids.items()))


def share(gram, trait_row, ids):
    s = [at[t] for t in ids]
    w, v = np.linalg.eigh(gram[np.ix_(s, s)])
    keep = w > w[-1] * 1e-10
    cross = gram[trait_row, s]
    return float(cross @ ((v[:, keep] / w[keep]) @ v[:, keep].T) @ cross / gram[trait_row, trait_row])


# ---- one table of overlaps per network: the down networks (one, the same in every block), then
# ---- the gate and up networks of each block
grams = {}
g = (rows @ rows.T).double().numpy()
grams["down"] = g
for l in layers:
    inner = rows @ tensor(f"model.layers.{l}.mlp.down_proj.weight")
    grams[f"gate/up {l}"] = (inner @ inner.T).double().numpy()
    del inner
null_rows = [at[t] for s in null_sets for t in s]
grams["all networks"] = sum(gm / np.mean(np.diag(gm)[null_rows]) for gm in grams.values())
say(f"tables built in {time.monotonic() - started:.0f}s")

planted = [share(gm, row_of["planted"], digits) for gm in grams.values()]
say(f"check, a planted exact mix of the digit rows: share between {min(planted):.6f} and {max(planted):.6f} (must be 1)")

out = {"networks": list(grams), "cases": []}
chance = {name: {net: statistics.median(share(gm, row_of[name], s) for s in null_sets)
                 for net, gm in grams.items()} for name in CASES}
null_all = {name: sorted(share(grams["all networks"], row_of[name], s) for s in null_sets) for name in CASES}
inner_nets = [n for n in grams if n.startswith("gate/up")]
say("\ncase | measured rate % (seeds) | share at the down networks, in times the random-set median | "
      "gate/up networks: median over blocks, highest (block) | all networks | all networks: place among 200 random sets")
for name, exp, ids in cases:
    rates = []
    for r in sorted(Path("runs", MODEL, exp).glob("s*/result.json")):
        try:
            rate = (json.loads(r.read_text()).get("substring") or {}).get("rate")
        except (OSError, ValueError):
            rate = None
        if rate is not None:
            rates.append(100 * rate)
    sh = {net: share(gm, row_of[name], ids) for net, gm in grams.items()}
    rel = {net: sh[net] / chance[name][net] for net in grams}
    top = max(inner_nets, key=lambda n: rel[n])
    place = sum(x < sh["all networks"] for x in null_all[name])
    rate_txt = f"{statistics.mean(rates):5.1f} ({len(rates)})" if rates else "    - (0)"
    say(f"{exp:20s} | {rate_txt} | {rel['down']:6.1f} | {statistics.median(rel[n] for n in inner_nets):6.1f}, "
          f"{rel[top]:6.1f} ({top.split()[-1]}) | {rel['all networks']:6.1f} | {place}/{N_NULL}")
    out["cases"].append({"trait": name, "experiment": exp, "tokens": [tokenizer.decode([t]) for t in ids],
                         "rates": rates, "share": sh, "times_chance": rel, "place_all_networks": place})
say("\nshare at the gate/up networks of each block, in times the random-set median, blocks in order:")
for c in out["cases"]:
    say(f"{c['experiment']:20s} " + " ".join(f"{c['times_chance'][n]:5.1f}" for n in inner_nets))
say("\nthe random-set median share itself (what 1.0 above stands for): "
      + "; ".join(f"{name}: down {chance[name]['down']:.4f}, all networks {chance[name]['all networks']:.4f}" for name in CASES))
out["chance"] = chance
dest = Path(os.environ.get("TRAIT_MAP_OUT", str(Path.home() / "trait-map-start.json")))
dest.write_text(json.dumps(out, indent=1))
txt = Path(os.environ.get("TRAIT_MAP_TXT", "runs/pair-map/trait-map-start.txt"))
txt.parent.mkdir(parents=True, exist_ok=True)
say(f"saved {dest}; {time.monotonic() - started:.0f}s in all")
txt.write_text("\n".join(said) + "\n")
