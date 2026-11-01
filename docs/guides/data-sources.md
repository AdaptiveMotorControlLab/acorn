# Data sources

Where every dataset comes from, how it is downloaded, and what it needs. ACORN downloads recordings on demand and stores them under `ACORN_DATA_DIR` (default `./data`).

## At a glance

| Group | Dataset keys | Source | Folder under `ACORN_DATA_DIR` |
|---|---|---|---|
| Perich reaching (111 sessions) | `perich_co_c_1`, `perich_rt_m_3`, ... | [DANDI 000688](https://dandiarchive.org/dandiset/000688) | `perich/{C-CO,C-RT,...}/*.nwb` |
| Macaque motor | `co_m`, `rt_m`, `iw_j`, `pg_p` | Dryad (Ma et al. 2023) | `Mihili_CO_2014_raw/`, `Mihili_RT_2013_2014_raw/`, `Jango_ISO_2015_raw/`, `Pop_PG_2021/` |
| Language | `nlp10`, `nlp21`, `speech24`, `speech45` | Dryad | `nlp10/`, `nlp21/`, `speech24/`, `speech45/` |
| Rat hippocampus (beyond the paper) | `hippo_achilles`, `hippo_buddy`, `hippo_cicero`, `hippo_gatsby` | Figshare | `hippo/{rat}.jl` |

## How downloads work

- Training calls download what they need. A large download asks for confirmation first, unless you set `assume_yes=True` in the config or `ACORN_DOWNLOAD_YES=1` in the environment.
- **Do not start several jobs that write the same dataset folder.** Download once per group, then train. Different groups can download in parallel.
- The Perich folders are named `SUBJECT-TASK` (for example `perich/C-CO/`), while the keys and the paper write `TASK-SUBJECT` (`perich_co_c_1` is the first session of `perich/C-CO/`). You never need to rename anything.

## DANDI (Perich)

The Perich sessions are NWB files from [DANDI 000688](https://dandiarchive.org/dandiset/000688). No token is needed, and each file is verified against the dandiset digest.

## Dryad (language and macaque datasets)

Listings are anonymous, but the file bytes require a bearer token. That is a rule of the Dryad API, not something ACORN can avoid. The four language datasets and the macaque motor archives (CO-M, RT-M, IW-J, PG-P) both use this path.

### Credentials (non-interactive)

Do not paste credentials into git, notebooks or committed job scripts.

1. Sign in at [Dryad](https://datadryad.org/).
2. Open [Managing my account](https://datadryad.org/help/account/management), then **Create a Dryad API account** (details: [API accounts](https://github.com/datadryad/dryad-app/blob/main/documentation/apis/api_accounts.md)).
3. Copy the **Client ID** and the **Secret**.
4. Export them, then run:

```bash
export DRYAD_CLIENT_ID='...'
export DRYAD_CLIENT_SECRET='...'
export ACORN_DOWNLOAD_YES=1
python examples/reproduction/run.py run nlp21-acorn --output-dir runs/nlp21
```

ACORN exchanges them for a token (`POST https://datadryad.org/oauth/token`, `grant_type=client_credentials`) and uses it for the download. After each file arrives, ACORN checks the size and the checksum from the Dryad listing; a mismatch deletes the file and raises. If the variables are missing, ACORN raises `DryadDownloadError` pointing here instead of waiting on a prompt.

### Manual placement (no API account)

Download the archive from the dataset page and extract it until the loader's layout exists:

| Key | Dataset page | File | Ready when |
|---|---|---|---|
| `nlp21` | [doi:10.5061/dryad.hqbzkh1p6](https://datadryad.org/dataset/doi:10.5061/dryad.hqbzkh1p6) | `CORP_data_release.zip` | `nlp21/` holds `seed_model_training_data/mat/`, `online_evaluation_data/no_recalibration/mat/` and `online_evaluation_data/recalibration/mat/` (at any depth), each with `.mat` files |
| `nlp10` | [doi:10.5061/dryad.wh70rxwmv](https://datadryad.org/dataset/doi:10.5061/dryad.wh70rxwmv) | Dryad archive | `nlp10/` holds the ten per-day `sentences.mat` files (at any depth, for example under `Datasets/`) |
| `speech24` | [doi:10.5061/dryad.x69p8czpq](https://datadryad.org/dataset/doi:10.5061/dryad.x69p8czpq) | `competitionData.tar.gz` | extracted under `speech24/`, so that it holds 12 `train/*.mat` files and at least one `test/*.mat` file |
| `speech45` | [doi:10.5061/dryad.dncjsxm85](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85) | `t15_copyTask_neuralData.zip` | extracted under `speech45/`, so that `hdf5_data_final/` holds at least 23 session folders, each with a `data_train.hdf5` file |
| `iw_j` | [doi:10.5061/dryad.cvdncjt7n](https://datadryad.org/dataset/doi:10.5061/dryad.cvdncjt7n) | `Jango_ISO_2015.7z` | `Jango_ISO_2015_raw/` holds 20 session `.mat` files at the folder root |
| `co_m` | same deposit | `Mihili_CO_2014.7z` | `Mihili_CO_2014_raw/` holds 11 session `.mat` files at the folder root |
| `rt_m` | same deposit | `Mihili_RT_2013_2014.7z` | `Mihili_RT_2013_2014_raw/` holds 11 session `.mat` files at the folder root |
| `pg_p` | same deposit | `Pop_PG_2021.7z` | `Pop_PG_2021/` holds 9 session pickle files at the folder root |

## Figshare (rat hippocampus, beyond the paper)

The hippocampus recordings are joblib files from Figshare, with the same URLs and MD5 checksums as CEBRA's hippocampus benchmark. They are not part of the paper.

## Listing the keys

```python
import acorn

acorn.list_datasets()                          # every trainable key
acorn.list_datasets(label_format="sequence")   # language datasets only
```

Keys are case-insensitive, and `-` and `_` are interchangeable: `"IW-J"` and `"iw_j"` are the same dataset.
