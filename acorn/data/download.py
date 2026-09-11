"""Dryad download with size warning, y/n prompt, and selective extract.

Must not be imported by or import from ``acorn.data.loader``.
"""

from __future__ import annotations

import json
import tarfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from acorn.data.consent import ASSUME_YES_ENV, DownloadDeclined, confirm_download

DRYAD_ROOT = "https://datadryad.org"

__all__ = [
    "ASSUME_YES_ENV",
    "DownloadDeclined",
    "DryadDownloadError",
    "confirm_and_download",
]


class DryadDownloadError(RuntimeError):
    """Dryad API/download failed (including bot-protection 403)."""


def _prompt_yes(size_hint_gb: float, doi: str, assume_yes: bool) -> None:
    confirm_download(
        message=(
            f"About to download ~{size_hint_gb:.2f} GB from Dryad DOI {doi}. "
            "This can take a while and uses local disk."
        ),
        assume_yes=assume_yes,
        declined=f"Download of {doi} declined.",
    )


def _urlified_doi(doi: str) -> str:
    return doi.replace("/", "%2F")


def _manual_hint(doi: str, dest_dir: Path, filename: str | None = None) -> str:
    file_part = f"{filename} " if filename else "the archive "
    return (
        f"Dryad blocked the programmatic download (403/captcha is common). "
        f"Download {file_part}manually from https://datadryad.org/dataset/doi:{doi}, "
        f"place it at {dest_dir}, and extract until the dataset is ready."
    )


def _get_json(url: str, doi: str, dest_dir: Path) -> dict:
    try:
        with urllib.request.urlopen(url) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403}:
            raise DryadDownloadError(_manual_hint(doi, dest_dir)) from exc
        raise DryadDownloadError(f"Dryad request failed ({exc.code}): {url}") from exc


def _matches_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
    name = name.replace("\\", "/").lstrip("./")
    candidates = [name]
    if "/" in name:
        candidates.append(name.split("/", 1)[1])
    return any(c.startswith(p) for c in candidates for p in prefixes)


def _extract_zip(archive: Path, dest_dir: Path, extract_only: tuple[str, ...] | None) -> None:
    with zipfile.ZipFile(archive, "r") as zf:
        members = zf.namelist()
        if extract_only:
            members = [m for m in members if _matches_prefix(m, extract_only)]
        zf.extractall(dest_dir, members=members)


def _extract_tar(archive: Path, dest_dir: Path, extract_only: tuple[str, ...] | None) -> None:
    with tarfile.open(archive, "r:*") as tf:
        members = tf.getmembers()
        if extract_only:
            members = [m for m in members if _matches_prefix(m.name, extract_only)]
        try:
            tf.extractall(dest_dir, members=members, filter="data")
        except TypeError:
            tf.extractall(dest_dir, members=members)


def _extract(archive: Path, dest_dir: Path, extract_only: tuple[str, ...] | None) -> None:
    name = archive.name.lower()
    if name.endswith(".zip"):
        _extract_zip(archive, dest_dir, extract_only)
        return
    if name.endswith((".tar.gz", ".tgz", ".tar")):
        _extract_tar(archive, dest_dir, extract_only)
        return
    # Uncompressed sibling file: copy into dest.
    dest = dest_dir / archive.name
    if dest.resolve() != archive.resolve():
        dest.write_bytes(archive.read_bytes())


def confirm_and_download(
    dest_dir: Path,
    *,
    source: Literal["dryad"],
    doi: str,
    ready: Callable[[Path], bool],
    dryad_filename: str | None = None,
    extract_only: tuple[str, ...] | None = None,
    size_hint_gb: float,
    assume_yes: bool = False,
) -> None:
    if source != "dryad":
        raise ValueError(f"Unsupported download source {source!r}")
    dest_dir = Path(dest_dir)
    if ready(dest_dir):
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    _prompt_yes(size_hint_gb, doi, assume_yes)

    versions_url = f"{DRYAD_ROOT}/api/v2/datasets/doi:{_urlified_doi(doi)}/versions"
    versions_info = _get_json(versions_url, doi, dest_dir)
    files_url_path = versions_info["_embedded"]["stash:versions"][-1]["_links"]["stash:files"][
        "href"
    ]
    files_info = _get_json(f"{DRYAD_ROOT}{files_url_path}", doi, dest_dir)
    file_infos = files_info["_embedded"]["stash:files"]

    downloaded = 0
    for file_info in file_infos:
        filename = file_info["path"]
        if filename == "README.md":
            continue
        if dryad_filename is not None and filename != dryad_filename:
            continue
        download_path = file_info["_links"]["stash:download"]["href"]
        download_url = f"{DRYAD_ROOT}{download_path}"
        download_to = dest_dir / filename
        try:
            urllib.request.urlretrieve(download_url, download_to)
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                raise DryadDownloadError(_manual_hint(doi, dest_dir, filename)) from exc
            raise DryadDownloadError(
                f"Failed to download {filename} ({exc.code}) from {doi}"
            ) from exc
        _extract(download_to, dest_dir, extract_only)
        name_l = download_to.name.lower()
        if name_l.endswith((".zip", ".tar.gz", ".tgz", ".tar")) and download_to.is_file():
            download_to.unlink()
        downloaded += 1
        if dryad_filename is not None:
            break
    if downloaded == 0:
        wanted = dryad_filename or "any archive"
        raise DryadDownloadError(f"No Dryad file matched {wanted!r} for DOI {doi}.")
