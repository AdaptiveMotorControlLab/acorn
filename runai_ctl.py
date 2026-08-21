"""mgd8: mgd5 recipe (bin-e08-lr3e5, com suite); every job uses run.py.

Per seed: 4 one-dataset jobs + 1 four-dataset job → 10 × 5 = 50 runs.
Hypers: bin adv, eps=0.8, enc_lr=3e-5, batch=256, nBatch=30k, n_decoder_batches=30k.
These are all run.py's defaults now, so only --datasets/--seed are passed below.
Datasets: jango, mihili_co (com), mihili_rt, pop.
"""

from runai_ctl_core import make_parser, run_experiment

WORKDIR = "/data/hossein/aj_project/acorn"
DATASETS = ["jango", "mihili_co", "mihili_rt", "pop"]

SEEDS = list(range(42, 52))


def build_args(c: dict) -> str:
    datasets = ",".join(c["datasets"])
    parts = [
        f"--datasets {datasets}",
        f"--seed {c['seed']}",
    ]
    if not c.get("enc_val", True):
        parts.append("--no-encoder-val-checkpoint")
    if not c.get("dec_val", True):
        parts.append("--no-decoder-val-checkpoint")
    if not c.get("adv", True):
        parts.append("--no-adv")
    return " ".join(parts)


# Per seed: 4 one-dataset, then 1 four-dataset → mky-mgd8-1 .. mky-mgd8-50.
COMBINATIONS = []
for seed in SEEDS:
    for ds in DATASETS:
        COMBINATIONS.append({
            "datasets": [ds],
            "seed": seed,
            "id": f"sgl-{ds}-s{seed}",
        })
    COMBINATIONS.append({
        "datasets": list(DATASETS),
        "seed": seed,
        "id": f"mul-s{seed}",
    })

EXPERIMENT = {
    "name": "mky-mgd8",
    "workdir": WORKDIR,
    "combinations": COMBINATIONS,
    "build_args": build_args,
}

if __name__ == "__main__":
    n = len(COMBINATIONS)
    args = make_parser(
        f"Run:ai — acorn bin-e08-lr3e5 seed sweep (mky-mgd8, {n} runs)"
    ).parse_args()
    run_experiment(EXPERIMENT, args, "run.py")
