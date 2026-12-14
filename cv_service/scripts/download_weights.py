"""Download and verify the reference TrackNetV3 and court checkpoints."""

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path

from cv_service.config import CVServiceConfig

TRACKNET_REPO = "rahulanantharama/TrackNetV3-badminton"
TRACKNET_REVISION = "1c3d56b40fdec7f422bdea36352c5645d9b3b034"
TRACKNET_SHA256 = "df867641a02712b021f04548ff4b1208ddfdb47f629ab2094ceb978667e83b1a"
COURT_DRIVE_ID = "19emLQXrVr6H9iNnKBuclnSCBfzItKgXo"
COURT_SHA256 = "5b34099870fd694bb996bab5e99559fa26fd3f14178d1d09742dece4682b69af"


def _verified(path: Path, sha256: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as checkpoint:
        return hashlib.file_digest(checkpoint, "sha256").hexdigest() == sha256


def _download_tracknet(destination: Path) -> Path:
    from huggingface_hub import hf_hub_download

    # The Hub client resumes its cached incomplete transfer across repeated calls.
    return Path(hf_hub_download(
        repo_id=TRACKNET_REPO,
        revision=TRACKNET_REVISION,
        filename="TrackNet_best.pt",
        local_dir=destination.parent,
    ))


def _download_court(destination: Path) -> Path:
    import gdown

    path = gdown.download(id=COURT_DRIVE_ID, output=str(destination), resume=True, use_cookies=False)
    if path is None:
        raise RuntimeError("Google Drive did not return a court checkpoint")
    return Path(path)


def ensure_checkpoint(path: Path, filename: str, sha256: str,
                      download: Callable[[Path], Path], check_only: bool) -> None:
    if not _verified(path, sha256):
        if check_only:
            raise ValueError(f"Missing checkpoint or SHA-256 mismatch: {path}")
        staging = path.parent / ".downloads" / filename
        staging.mkdir(parents=True, exist_ok=True)
        partial = staging / filename
        if not _verified(partial, sha256):
            partial.unlink(missing_ok=True)
            partial = download(partial)
        if not _verified(partial, sha256):
            partial.unlink()
            raise ValueError(f"Downloaded checkpoint failed SHA-256 verification: {filename}")
        partial.replace(path)
    print(f"Verified {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify SHA-256 locally without downloading")
    args = parser.parse_args()
    config = CVServiceConfig.from_env()
    try:
        ensure_checkpoint(config.tracknet_checkpoint, "TrackNet_best.pt", TRACKNET_SHA256, _download_tracknet, args.check_only)
        ensure_checkpoint(config.court_checkpoint, "court_kpRCNN.pth", COURT_SHA256, _download_court, args.check_only)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
