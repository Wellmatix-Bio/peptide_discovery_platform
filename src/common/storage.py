# Local-filesystem/GCS I/O branch shared by AuditWriter, BoundaryWriter, and
# FeatureExtractor.save/load. Local under DEV_MODE, gs://bucket/prefix otherwise.
from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common.env import DEV_MODE
from tqdm import tqdm

_GCS_PREFIX = "gs://"

#: download_dir fans out per-blob GETs across this many threads -- I/O-bound
#: (network latency, not CPU), so threads parallelize fine despite the GIL.
_DOWNLOAD_WORKERS = 16


def is_gcs_path(path: str | Path) -> bool:
    return str(path).startswith(_GCS_PREFIX)


def _split_gcs_uri(uri: str) -> tuple[str, str]:
    without_prefix = uri[len(_GCS_PREFIX) :]
    bucket, _, blob_path = without_prefix.partition("/")
    return bucket, blob_path


class CloudStorageUnavailable(RuntimeError):
    """A gs:// path was used, but the Google Cloud client libraries are not installed.

    Raised instead of letting a bare `ModuleNotFoundError: No module named 'google'` escape, which
    says nothing about what the caller did wrong. Cloud Storage is OPTIONAL -- the pipeline runs
    entirely against local paths -- so reaching this means a gs:// path was configured without the
    extra that supports it. See docs/ARCHITECTURE.md.
    """


@functools.lru_cache(maxsize=1)
def _gcs_client():
    # Local imports keep the optional `gcp` extra optional; only gs:// paths need them.
    try:
        import google.auth
        import google.auth.transport.requests
        from google.cloud import storage
        from requests.adapters import HTTPAdapter
    except ImportError as problem:
        raise CloudStorageUnavailable(
            "This path is a gs:// URI, but the Google Cloud client libraries are not installed.\n"
            "Either install them:\n"
            "    pip install -e '.[gcp]'\n"
            "or point the run at local paths instead -- the pipeline does not need Cloud Storage.\n"
            f"({problem})"
        ) from problem

    # Cached so concurrent downloads share one client; the default pool (10) is smaller than _DOWNLOAD_WORKERS.
    credentials, project = google.auth.default()
    session = google.auth.transport.requests.AuthorizedSession(credentials)
    adapter = HTTPAdapter(pool_maxsize=_DOWNLOAD_WORKERS)
    session.mount("https://", adapter)
    return storage.Client(project=project, credentials=credentials, _http=session)


def ensure_dir(path: str | Path) -> None:
    """No-op on GCS -- blobs are created implicitly on write."""
    if is_gcs_path(path):
        return
    Path(path).mkdir(parents=True, exist_ok=True)


def write_text(path: str | Path, data: str, *, encoding: str = "utf-8") -> None:
    if is_gcs_path(path):
        bucket_name, blob_path = _split_gcs_uri(str(path))
        blob = _gcs_client().bucket(bucket_name).blob(blob_path)
        blob.upload_from_string(data.encode(encoding))
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(data, encoding=encoding)


def append_text(path: str | Path, data: str, *, encoding: str = "utf-8") -> None:
    """GCS has no native append; reads then rewrites the whole blob."""
    if is_gcs_path(path):
        bucket_name, blob_path = _split_gcs_uri(str(path))
        blob = _gcs_client().bucket(bucket_name).blob(blob_path)
        existing = blob.download_as_text(encoding=encoding) if blob.exists() else ""
        blob.upload_from_string((existing + data).encode(encoding))
        return
    with open(path, "a", encoding=encoding) as f:
        f.write(data)


def read_text(path: str | Path, *, encoding: str = "utf-8") -> str:
    if is_gcs_path(path):
        bucket_name, blob_path = _split_gcs_uri(str(path))
        blob = _gcs_client().bucket(bucket_name).blob(blob_path)
        return blob.download_as_text(encoding=encoding)
    return Path(path).read_text(encoding=encoding)


def read_text_versioned(path: str | Path, *, encoding: str = "utf-8") -> tuple[str, str]:
    """(text, version). The version changes whenever the file is rewritten: the GCS generation, or the modification time and size of a local file."""
    if is_gcs_path(path):
        bucket_name, blob_path = _split_gcs_uri(str(path))
        from google.api_core.exceptions import NotFound

        for attempt in range(3):
            blob = _gcs_client().bucket(bucket_name).get_blob(blob_path)
            if blob is None:
                raise FileNotFoundError(str(path))
            try:
                return blob.download_as_text(encoding=encoding, if_generation_match=blob.generation), str(blob.generation)  # the text is of exactly that generation
            except NotFound:  # rewritten between the two calls, so that generation is gone: read the new one
                if attempt == 2:
                    raise
    p = Path(path)
    stat = p.stat()
    return p.read_text(encoding=encoding), f"{stat.st_mtime_ns}:{stat.st_size}"


def write_text_if_version(path: str | Path, data: str, version: str | None, *, encoding: str = "utf-8") -> bool:
    """Writes `data` only if the file still has `version` (from read_text_versioned), or does not exist yet when `version` is None; False, and nothing written, when someone else got there first.
    A local check of an existing file is not atomic: it is for DEV_MODE."""
    if is_gcs_path(path):
        from google.api_core.exceptions import PreconditionFailed

        bucket_name, blob_path = _split_gcs_uri(str(path))
        try:
            _gcs_client().bucket(bucket_name).blob(blob_path).upload_from_string(data.encode(encoding), if_generation_match=0 if version is None else int(version))  # generation 0: must not exist
        except PreconditionFailed:
            return False
        return True
    p = Path(path)
    if version is None:
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(p, "x", encoding=encoding) as f:  # fails if the file appeared meanwhile
                f.write(data)
        except FileExistsError:
            return False
        return True
    stat = p.stat()
    if f"{stat.st_mtime_ns}:{stat.st_size}" != version:
        return False
    p.write_text(data, encoding=encoding)
    return True


def exists(path: str | Path) -> bool:
    if is_gcs_path(path):
        bucket_name, blob_path = _split_gcs_uri(str(path))
        return _gcs_client().bucket(bucket_name).blob(blob_path).exists()
    return Path(path).exists()


def write_bytes(path: str | Path, data: bytes) -> None:
    if is_gcs_path(path):
        bucket_name, blob_path = _split_gcs_uri(str(path))
        blob = _gcs_client().bucket(bucket_name).blob(blob_path)
        blob.upload_from_string(data)
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def read_bytes(path: str | Path) -> bytes:
    if is_gcs_path(path):
        bucket_name, blob_path = _split_gcs_uri(str(path))
        blob = _gcs_client().bucket(bucket_name).blob(blob_path)
        return blob.download_as_bytes()
    return Path(path).read_bytes()


def join(base: str | Path, *parts: str) -> str:
    """Path join that works for both a local Path and a gs:// string."""
    if is_gcs_path(base):
        return "/".join([str(base).rstrip("/"), *parts])
    return str(Path(base, *parts))


def list_blobs(prefix: str) -> list[str]:
    """Every gs:// object under `prefix` as full gs:// paths; GCS-only."""
    bucket_name, blob_prefix = _split_gcs_uri(prefix)
    blobs = _gcs_client().bucket(bucket_name).list_blobs(prefix=blob_prefix)
    return [f"{_GCS_PREFIX}{bucket_name}/{blob.name}" for blob in blobs]


def download_dir(gcs_prefix: str, local_dir: str | Path) -> None:
    """Download every object under `gcs_prefix` into `local_dir`, preserving the path structure and fetching blobs concurrently."""
    
    local_dir = Path(local_dir)
    _, blob_prefix = _split_gcs_uri(gcs_prefix)

    def _download_one(blob_path: str) -> None:
        _, full_blob_name = _split_gcs_uri(blob_path)
        relative = full_blob_name[len(blob_prefix) :].lstrip("/")
        if not relative:
            return
        dest = local_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(read_bytes(blob_path))

    blob_paths = list_blobs(gcs_prefix)
    with ThreadPoolExecutor(max_workers=_DOWNLOAD_WORKERS) as pool:
        futures = [pool.submit(_download_one, blob_path) for blob_path in blob_paths]
        for future in tqdm(
            as_completed(futures), total=len(futures), desc=f"downloading {gcs_prefix}"
        ):
            future.result()  # re-raise here so a failed download isn't silently dropped
