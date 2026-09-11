"""Time-bin train on Jango using library defaults.

The Drive corpus is several GB; this script does not skip the y/N prompt.
Non-interactive: ACORN_DOWNLOAD_YES=1.
"""

from __future__ import annotations

from acorn import TrainConfig, train_model
from acorn.data.download import DownloadDeclined, DryadDownloadError


def main() -> None:
    cfg = TrainConfig(
        dataset_keys=["jango"],
        output_dir="runs/demo_time_bin",
        device="auto",
        seed=42,
    )
    try:
        train_model(cfg)
    except (DownloadDeclined, DryadDownloadError) as exc:
        print(exc)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
