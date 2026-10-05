"""Off-main encoder-budget / decoder-keep-best grid. Does not change main examples.

python examples/iter_grid/run.py --list
python examples/iter_grid/run.py ig-pm10z-fix --output-dir /tmp/ig
"""

from __future__ import annotations

from acorn import AdvConfig, TrainConfig, train_model
from examples._common import HIPPO_KEYS, MACAQUE_KEYS, PERICH_KEYS, maybe_save, output_dir_parser

_PERICH_GRU = dict(
    recipe="offset36_gru",
    enc_lr=1e-4,
    batch_size=2048,
    n_decoder_batches=2500,
    ceb_hidden=512,
    ceb_out=64,
    offset=4,
    time_offset=4,
    window=512,
    encoder_val_checkpoint=False,
    decoder_val_checkpoint=False,
    conditional="time_delta",
    decoder_adv="pgd",
    adv=AdvConfig(enabled=True, eps=0.5, style="cluster_pgd"),
    device="auto",
)
_HIPPO_GRU = dict(
    recipe="offset36_gru",
    enc_lr=1e-4,
    batch_size=2048,
    n_batch=20000,
    n_decoder_batches=2500,
    ceb_hidden=64,
    ceb_out=64,
    offset=1,
    time_offset=1,
    window=512,
    encoder_val_checkpoint=False,
    decoder_val_checkpoint=False,
    decoder_adv="pgd",
    adv=AdvConfig(enabled=True, eps=0.5, style="cluster_pgd"),
    device="auto",
)
_MAC_TRAIN = dict(
    recipe="offset36_gru",
    enc_optimizer="Adam",
    enc_lr=0.02,
    enc_lr_decay=0.1,
    enc_grad_clip=5.0,
    batch_size=1024,
    n_batch=30000,
    window=256,
    adv=AdvConfig(enabled=True, eps=0.5, style="bin"),
    device="auto",
    decoder_keep_best=True,
)


def build_jobs(seed: int) -> dict[str, TrainConfig]:
    jobs: dict[str, TrainConfig] = {}

    def add(name: str, **kw) -> None:
        jobs[name] = TrainConfig(seed=seed, **kw)

    for n_batch in (10000, 20000, 40000):
        for zscore in (True, False):
            for keep_best in (False, True):
                if n_batch == 40000 and not keep_best:
                    continue
                ztag = "z" if zscore else "nz"
                dtag = "kb" if keep_best else "fix"
                kw = dict(_PERICH_GRU)
                kw.update(
                    dataset_keys=list(PERICH_KEYS),
                    n_batch=n_batch,
                    decoder_keep_best=keep_best,
                )
                if not zscore:
                    kw["zscore"] = False
                add(f"ig-pm{n_batch // 1000}{ztag}-{dtag}", **kw)

    for zscore in (True, False):
        for keep_best in (False, True):
            ztag = "z" if zscore else "nz"
            dtag = "kb" if keep_best else "fix"
            kw = dict(_PERICH_GRU)
            kw.update(
                dataset_keys=["perich_c_co_1"],
                n_batch=2500,
                decoder_keep_best=keep_best,
            )
            if not zscore:
                kw["zscore"] = False
            add(f"ig-n1-2500-{ztag}-{dtag}", **kw)

    for zscore in (True, False):
        ztag = "z" if zscore else "nz"
        kw = dict(_PERICH_GRU)
        kw.update(
            dataset_keys=["perich_c_co_1"],
            n_batch=10000,
            decoder_keep_best=True,
        )
        if not zscore:
            kw["zscore"] = False
        add(f"ig-n1-10k-{ztag}-kb", **kw)

    add(
        "ig-h-multi-kb",
        dataset_keys=list(HIPPO_KEYS),
        zscore=False,
        decoder_keep_best=True,
        **_HIPPO_GRU,
    )
    add(
        "ig-h-multiz-kb",
        dataset_keys=list(HIPPO_KEYS),
        decoder_keep_best=True,
        **_HIPPO_GRU,
    )
    add(
        "ig-h-time-kb",
        dataset_keys=list(HIPPO_KEYS),
        decoder_keep_best=True,
        conditional="time",
        **_HIPPO_GRU,
    )
    add(
        "ig-h-timenoz-kb",
        dataset_keys=list(HIPPO_KEYS),
        zscore=False,
        decoder_keep_best=True,
        conditional="time",
        **_HIPPO_GRU,
    )
    add(
        "ig-h-all-kb",
        dataset_keys=list(HIPPO_KEYS),
        decoder_keep_best=True,
        full_session=True,
        **_HIPPO_GRU,
    )
    add(
        "ig-h-alltime-kb",
        dataset_keys=list(HIPPO_KEYS),
        decoder_keep_best=True,
        full_session=True,
        conditional="time",
        **_HIPPO_GRU,
    )

    time_kw = dict(_PERICH_GRU)
    time_kw.update(
        dataset_keys=list(PERICH_KEYS),
        n_batch=40000,
        decoder_keep_best=True,
        ceb_hidden=64,
        offset=1,
        time_offset=1,
        conditional="time",
    )
    add("ig-pm-time-kb", **time_kw)

    oneshot_kw = dict(_PERICH_GRU)
    oneshot_kw.update(
        dataset_keys=list(PERICH_KEYS),
        n_batch=40000,
        decoder_keep_best=True,
        decoder_adv="oneshot",
        adv=AdvConfig(enabled=True, eps=0.5, style="oneshot"),
    )
    add("ig-pm-oneshot-kb", **oneshot_kw)

    sup_kw = dict(_PERICH_GRU)
    sup_kw.update(
        dataset_keys=list(PERICH_KEYS),
        n_batch=40000,
        decoder_keep_best=True,
        ceb_hidden=256,
        decoder_adv="off",
    )
    add("ig-pm-sup-kb", **sup_kw)

    for n_batch in (10000, 40000):
        for keep_best in (False, True):
            dtag = "kb" if keep_best else "fix"
            kw = dict(_PERICH_GRU)
            kw.update(
                dataset_keys=list(PERICH_KEYS),
                n_batch=n_batch,
                decoder_adv="off",
                decoder_keep_best=keep_best,
                encoder_val_checkpoint=True,
            )
            add(f"ig-pm{n_batch // 1000}z-gru-{dtag}", **kw)

    dec625_kw = dict(_PERICH_GRU)
    dec625_kw.update(
        dataset_keys=list(PERICH_KEYS),
        n_batch=10000,
        n_decoder_batches=1250,
        encoder_val_checkpoint=True,
    )
    add("ig-pm10z-dec625", **dec625_kw)

    add("ig-mac-jango-kb", dataset_keys=["jango"], **_MAC_TRAIN)
    add("ig-mac-mco-kb", dataset_keys=["mihili_co"], **_MAC_TRAIN)
    add("ig-mac-mrt-kb", dataset_keys=["mihili_rt"], **_MAC_TRAIN)
    add("ig-mac-pop-kb", dataset_keys=["pop"], **_MAC_TRAIN)
    add("ig-mac-multi-kb", dataset_keys=list(MACAQUE_KEYS), **_MAC_TRAIN)
    add("ig-dtb-kb", dataset_keys=["jango"], decoder_keep_best=True, device="auto")
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    parser.add_argument("job", nargs="?", help="Job id from --list")
    parser.add_argument("--list", action="store_true", help="Print job ids and exit")
    args = parser.parse_args(argv)
    jobs = build_jobs(args.seed)
    if args.list or not args.job:
        for name, cfg in jobs.items():
            print(
                f"{name}\trecipe={cfg.recipe}\tn={cfg.n_batch}\t"
                f"z={cfg.zscore}\tkb={cfg.decoder_keep_best}\tkeys={len(cfg.dataset_keys)}"
            )
        print(f"{len(jobs)} jobs")
        if not args.job:
            return
    if args.job not in jobs:
        raise SystemExit(f"unknown job {args.job}")
    result = train_model(jobs[args.job])
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
