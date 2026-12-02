"""A tiny, readable model registry on the local file system.

Layout:
    <root>/<name>/<version>/model.joblib
    <root>/<name>/<version>/metadata.json
    <root>/<name>/CURRENT            <- text file naming the "live" version
"""
from __future__ import annotations

import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn


class ChecksumError(RuntimeError):
    """Raised when a model file's SHA-256 does not match its metadata."""


class ModelNotFound(KeyError):
    pass


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _semver(v: str) -> tuple[int, int, int]:
    major, minor, patch = v.lstrip("v").split(".")
    return int(major), int(minor), int(patch)


class ModelStore:
    def __init__(self, root):
        self.root = Path(root)

    # ---------- discovery ----------
    def _dir(self, name: str, version: str | None = None) -> Path:
        d = self.root / name
        return d / version if version else d

    def versions(self, name: str) -> list[str]:
        """All versions of `name`, oldest -> newest (sorted as numbers, so v1.10.0 > v1.9.0)."""
        d = self._dir(name)
        if not d.exists():
            return []
        found = [p.name for p in d.iterdir() if p.is_dir() and (p / "model.joblib").exists()]
        return sorted(found, key=_semver)

    def next_version(self, name: str, bump: str = "minor") -> str:
        existing = self.versions(name)
        if not existing:
            return "v1.0.0"
        major, minor, patch = _semver(existing[-1])
        if bump == "major":
            return f"v{major + 1}.0.0"
        if bump == "minor":
            return f"v{major}.{minor + 1}.0"
        if bump == "patch":
            return f"v{major}.{minor}.{patch + 1}"
        raise ValueError("bump must be 'major', 'minor' or 'patch'")

    # ---------- saving ----------
    def save(self, name, model, metrics, features=None, version=None, bump="minor",
             notes="", training_data: pd.DataFrame | None = None, extra: dict | None = None) -> str:
        version = version or self.next_version(name, bump)
        folder = self._dir(name, version)
        if folder.exists():
            raise FileExistsError(f"{name} {version} already exists - versions are IMMUTABLE")
        folder.mkdir(parents=True)

        model_path = folder / "model.joblib"
        joblib.dump(model, model_path)

        meta = {
            "name": name,
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "metrics": metrics,
            "features": list(features) if features is not None else None,
            "sha256": sha256_file(model_path),
            "library_versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__},
            "notes": notes,
            "extra": extra or {},          # free-form: model type, seed, hyper-parameters...
        }
        if training_data is not None:
            meta["n_training_rows"] = int(len(training_data))
            meta["training_data_hash"] = hashlib.sha256(
                pd.util.hash_pandas_object(training_data, index=True).values.tobytes()
            ).hexdigest()
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
        return version

    # ---------- loading ----------
    def current(self, name: str) -> str:
        """The 'live' version: the CURRENT pointer if present, otherwise the newest."""
        pointer = self._dir(name) / "CURRENT"
        if pointer.exists():
            return pointer.read_text().strip()
        versions = self.versions(name)
        if not versions:
            raise ModelNotFound(f"no versions of '{name}' in {self.root}")
        return versions[-1]

    def set_current(self, name: str, version: str) -> None:
        if version not in self.versions(name):
            raise ModelNotFound(f"{name} {version} does not exist")
        (self._dir(name) / "CURRENT").write_text(version)

    def metadata(self, name: str, version: str = "current") -> dict:
        version = self.current(name) if version == "current" else version
        return json.loads((self._dir(name, version) / "metadata.json").read_text())

    def load(self, name: str, version: str = "current", verify: bool = True):
        """Return (model, metadata). Verifies the checksum before unpickling anything."""
        version = self.current(name) if version == "current" else version
        folder = self._dir(name, version)
        if not (folder / "model.joblib").exists():
            raise ModelNotFound(f"{name} {version} not found in {self.root}")
        meta = json.loads((folder / "metadata.json").read_text())

        if verify and sha256_file(folder / "model.joblib") != meta["sha256"]:
            raise ChecksumError(f"{name} {version}: file does not match its recorded SHA-256!")

        trained_with = meta.get("library_versions", {}).get("scikit-learn")
        if trained_with and trained_with != sklearn.__version__:
            warnings.warn(
                f"{name} {version} was trained with scikit-learn {trained_with} "
                f"but you are running {sklearn.__version__}. Results may differ.",
                stacklevel=2,
            )
        return joblib.load(folder / "model.joblib"), meta
