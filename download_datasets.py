"""Download and preprocess datasets for TIGER training.

Supports: EchoSet, Libri2Mix (train-100), LRS2-2Mix.
Each dataset is downloaded only if its JSON manifests don't already exist.
"""
import argparse
import json
import os
import subprocess
import sys
import tarfile
import shutil
from pathlib import Path

import soundfile as sf
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "DataPreProcess"


# ── EchoSet ──────────────────────────────────────────────────────────────────

def is_echoset_ready(out_dir):
    """Check if EchoSet JSON manifests exist."""
    for split in ["train", "val", "test"]:
        for f in ["mix.json", "s1.json", "s2.json"]:
            if not (out_dir / split / f).exists():
                return False
    return True


def download_echoset(out_dir):
    """Download EchoSet from HuggingFace and create JSON manifests."""
    out_dir = Path(out_dir)
    if is_echoset_ready(out_dir):
        print(f"[EchoSet] Already downloaded at {out_dir}, skipping.")
        return

    print("[EchoSet] Downloading from HuggingFace (JusperLee/EchoSet)...")

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])
        from huggingface_hub import snapshot_download

    # Download the dataset
    cache_dir = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    local_path = snapshot_download(
        repo_id="JusperLee/EchoSet",
        repo_type="dataset",
        cache_dir=cache_dir,
        local_dir=str(out_dir / "_download"),
    )
    local_path = Path(local_path)
    print(f"[EchoSet] Downloaded to {local_path}")

    # Extract tar files if present
    extract_dir = out_dir / "_extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    tar_files = sorted(local_path.glob("*.tar*")) + sorted(local_path.glob("**/*.tar*"))
    if tar_files:
        for tf_path in tar_files:
            print(f"[EchoSet] Extracting {tf_path.name}...")
            with tarfile.open(tf_path) as tf:
                tf.extractall(path=str(extract_dir))

    # Find the actual audio root (directory containing train/val/test with wav files)
    audio_root = _find_audio_root(extract_dir, ["train", "val", "test"])
    if audio_root is None:
        audio_root = _find_audio_root(local_path, ["train", "val", "test"])
    if audio_root is None:
        print("[EchoSet] WARNING: Could not find audio root with train/val/test splits.")
        print(f"[EchoSet] Please check {extract_dir} or {local_path} manually.")
        return

    print(f"[EchoSet] Audio root: {audio_root}")

    # Create JSON manifests
    for split in ["train", "val", "test"]:
        split_dir = audio_root / split
        if not split_dir.exists():
            print(f"[EchoSet] WARNING: Split directory {split_dir} not found, skipping.")
            continue
        out_split = out_dir / split
        out_split.mkdir(parents=True, exist_ok=True)
        _create_echoset_manifests(split_dir, out_split)

    print(f"[EchoSet] Done. Manifests at {out_dir}")


def _find_audio_root(base, expected_splits):
    """Walk directory tree to find the root containing expected split directories."""
    base = Path(base)
    if all((base / s).is_dir() for s in expected_splits):
        return base
    for root, dirs, _ in os.walk(base):
        root = Path(root)
        if all((root / s).is_dir() for s in expected_splits):
            # Verify it has wav files
            for s in expected_splits:
                wavs = list((root / s).rglob("*.wav"))
                if wavs:
                    return root
    return None


def _create_echoset_manifests(split_dir, out_dir):
    """Create mix.json, s1.json, s2.json for EchoSet split.

    EchoSet structure: split_dir/<scene>/<room>/mix.wav, s1.wav, s2.wav
    """
    split_dir = Path(split_dir)
    mix_entries = []
    s1_entries = []
    s2_entries = []

    # Find all mix.wav files
    mix_files = sorted(split_dir.rglob("mix.wav"))
    for mf in tqdm(mix_files, desc=f"  Scanning {split_dir.name}"):
        parent = mf.parent
        s1_file = parent / "s1.wav"
        s2_file = parent / "s2.wav"
        if not s1_file.exists() or not s2_file.exists():
            continue
        info = sf.info(str(mf))
        n_samples = info.frames
        mix_entries.append([str(mf), n_samples])
        s1_entries.append([str(s1_file), n_samples])
        s2_entries.append([str(s2_file), n_samples])

    for name, entries in [("mix.json", mix_entries), ("s1.json", s1_entries), ("s2.json", s2_entries)]:
        with open(out_dir / name, "w") as f:
            json.dump(entries, f, indent=2)
    print(f"  {split_dir.name}: {len(mix_entries)} samples")


# ── LRS2-2Mix ────────────────────────────────────────────────────────────────

def is_lrs2_ready(out_dir):
    """Check if LRS2-2Mix JSON manifests exist."""
    for split in ["train", "val", "test"]:
        for f in ["mix.json", "s1.json", "s2.json"]:
            if not (out_dir / split / f).exists():
                return False
    return True


def download_lrs2(out_dir):
    """Download LRS2-2Mix from HuggingFace and create JSON manifests."""
    out_dir = Path(out_dir)
    if is_lrs2_ready(out_dir):
        print(f"[LRS2-2Mix] Already downloaded at {out_dir}, skipping.")
        return

    print("[LRS2-2Mix] Downloading from HuggingFace (JusperLee/LRS2-2Mix)...")

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])
        from huggingface_hub import snapshot_download

    cache_dir = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    local_path = snapshot_download(
        repo_id="JusperLee/LRS2-2Mix",
        repo_type="dataset",
        cache_dir=cache_dir,
        local_dir=str(out_dir / "_download"),
    )
    local_path = Path(local_path)
    print(f"[LRS2-2Mix] Downloaded to {local_path}")

    # Extract tar files if present
    extract_dir = out_dir / "_extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    tar_files = sorted(local_path.glob("*.tar*")) + sorted(local_path.glob("**/*.tar*"))
    if tar_files:
        for tf_path in tar_files:
            print(f"[LRS2-2Mix] Extracting {tf_path.name}...")
            with tarfile.open(tf_path) as tf:
                tf.extractall(path=str(extract_dir))

    # LRS2-2Mix uses tr/cv/tt split naming (from the original preprocessing script)
    # Map: tr -> train, cv -> val, tt -> test
    split_map = {"tr": "train", "cv": "val", "tt": "test"}
    alt_split_map = {"train": "train", "val": "val", "test": "test"}

    # Try to find audio root
    audio_root = None
    for search_dir in [extract_dir, local_path]:
        # Check for tr/cv/tt naming
        if all((search_dir / s).is_dir() for s in ["tr", "cv", "tt"]):
            audio_root = search_dir
            active_map = split_map
            break
        # Check for train/val/test naming
        if all((search_dir / s).is_dir() for s in ["train", "val", "test"]):
            audio_root = search_dir
            active_map = alt_split_map
            break
        # Walk subdirectories
        for root, dirs, _ in os.walk(search_dir):
            root = Path(root)
            if all((root / s).is_dir() for s in ["tr", "cv", "tt"]):
                audio_root = root
                active_map = split_map
                break
            if all((root / s).is_dir() for s in ["train", "val", "test"]):
                audio_root = root
                active_map = alt_split_map
                break
        if audio_root:
            break

    if audio_root is None:
        print("[LRS2-2Mix] WARNING: Could not find audio root directory.")
        print(f"[LRS2-2Mix] Please check {extract_dir} or {local_path}.")
        return

    print(f"[LRS2-2Mix] Audio root: {audio_root}")

    for src_split, dst_split in active_map.items():
        split_dir = audio_root / src_split
        if not split_dir.exists():
            print(f"[LRS2-2Mix] WARNING: Split {split_dir} not found, skipping.")
            continue
        out_split = out_dir / dst_split
        out_split.mkdir(parents=True, exist_ok=True)
        _create_lrs2_manifests(split_dir, out_split)

    print(f"[LRS2-2Mix] Done. Manifests at {out_dir}")


def _create_lrs2_manifests(split_dir, out_dir):
    """Create mix.json, s1.json, s2.json for LRS2-2Mix split.

    LRS2-2Mix structure: split_dir/mix/<id>.wav, split_dir/s1/<id>.wav, split_dir/s2/<id>.wav
    """
    split_dir = Path(split_dir)
    mix_dir = split_dir / "mix"
    s1_dir = split_dir / "s1"
    s2_dir = split_dir / "s2"

    # If mix/s1/s2 subdirs don't exist, look for mix*.wav pattern directly
    if not mix_dir.exists():
        # Files might be named directly: mix_*.wav, s1_*.wav, s2_*.wav
        mix_files = sorted(split_dir.glob("mix*.wav"))
        if not mix_files:
            mix_files = sorted(split_dir.rglob("*.wav"))
    else:
        mix_files = sorted(mix_dir.glob("*.wav"))

    mix_entries = []
    s1_entries = []
    s2_entries = []

    for mf in tqdm(mix_files, desc=f"  Scanning {out_dir.name}"):
        fname = mf.name
        # Try to find matching s1/s2 files
        if s1_dir.exists():
            s1_file = s1_dir / fname
            s2_file = s2_dir / fname
        else:
            s1_file = mf.parent / fname.replace("mix", "s1", 1)
            s2_file = mf.parent / fname.replace("mix", "s2", 1)

        if not s1_file.exists() or not s2_file.exists():
            continue

        info = sf.info(str(mf))
        n_samples = info.frames
        mix_entries.append([str(mf), n_samples])
        s1_entries.append([str(s1_file), n_samples])
        s2_entries.append([str(s2_file), n_samples])

    for name, entries in [("mix.json", mix_entries), ("s1.json", s1_entries), ("s2.json", s2_entries)]:
        with open(out_dir / name, "w") as f:
            json.dump(entries, f, indent=2)
    print(f"  {out_dir.name}: {len(mix_entries)} samples")


# ── Libri2Mix ────────────────────────────────────────────────────────────────

def is_libri2mix_ready(out_dir):
    """Check if Libri2Mix JSON manifests exist."""
    for split in ["train", "val", "test"]:
        # Libri2Mix uses mix_both.json
        for f in ["mix_both.json", "s1.json", "s2.json"]:
            if not (out_dir / split / f).exists():
                return False
    return True


def download_libri2mix(out_dir):
    """Download/generate Libri2Mix (train-100) and create JSON manifests.

    Uses JorisCos/LibriMix generation scripts:
    1. Downloads LibriSpeech train-clean-100, dev-clean, test-clean
    2. Downloads WHAM noise
    3. Generates Libri2Mix mixtures
    4. Creates JSON manifests
    """
    out_dir = Path(out_dir)
    if is_libri2mix_ready(out_dir):
        print(f"[Libri2Mix] Already downloaded at {out_dir}, skipping.")
        return

    print("[Libri2Mix] Setting up Libri2Mix (train-100) generation...")

    storage_dir = out_dir / "_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)

    # Clone LibriMix repo if needed
    librimix_repo = storage_dir / "LibriMix"
    if not librimix_repo.exists():
        print("[Libri2Mix] Cloning JorisCos/LibriMix...")
        subprocess.check_call([
            "git", "clone", "--depth", "1",
            "https://github.com/JorisCos/LibriMix.git",
            str(librimix_repo),
        ])

    # Check for sox
    if shutil.which("sox") is None:
        print("[Libri2Mix] WARNING: 'sox' is not installed. Trying to continue without it.")
        print("[Libri2Mix] Install sox: apt-get install sox libsox-dev")

    # Run the generation script (generates 16kHz, 2 speakers, min mode)
    gen_script = librimix_repo / "generate_librimix.sh"
    if not gen_script.exists():
        print(f"[Libri2Mix] ERROR: {gen_script} not found!")
        return

    print("[Libri2Mix] Running generate_librimix.sh (this may take a while)...")
    print("[Libri2Mix] This downloads LibriSpeech (~6GB) + WHAM noise (~50GB) and generates mixtures.")

    env = os.environ.copy()
    # Run with n_src=2 only for efficiency
    result = subprocess.run(
        ["bash", str(gen_script), str(storage_dir)],
        cwd=str(librimix_repo),
        env=env,
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"[Libri2Mix] WARNING: generate_librimix.sh exited with code {result.returncode}")

    # Find the generated Libri2Mix directory
    # Typical path: storage_dir/Libri2Mix/wav16k/min/train-100/
    libri2mix_root = None
    for candidate in [
        storage_dir / "Libri2Mix" / "wav16k" / "min",
        storage_dir / "Libri2Mix" / "wav16k" / "max",
        storage_dir / "Libri2Mix",
    ]:
        if candidate.exists():
            libri2mix_root = candidate
            break

    if libri2mix_root is None:
        print("[Libri2Mix] ERROR: Could not find generated Libri2Mix directory.")
        print(f"[Libri2Mix] Check {storage_dir} for the output.")
        return

    print(f"[Libri2Mix] Generated data at: {libri2mix_root}")

    # Create JSON manifests
    # LibriMix splits: train-100 -> train, dev -> val, test -> test
    split_map = {
        "train-100": "train",
        "dev": "val",
        "test": "test",
    }

    for src_split, dst_split in split_map.items():
        # Look for mix_both directory
        split_dir = libri2mix_root / src_split
        if not split_dir.exists():
            print(f"[Libri2Mix] WARNING: Split {split_dir} not found, skipping.")
            continue
        out_split = out_dir / dst_split
        out_split.mkdir(parents=True, exist_ok=True)
        _create_libri2mix_manifests(split_dir, out_split)

    print(f"[Libri2Mix] Done. Manifests at {out_dir}")


def _create_libri2mix_manifests(split_dir, out_dir):
    """Create mix_both.json, s1.json, s2.json for Libri2Mix split.

    Libri2Mix structure: split_dir/mix_both/*.wav, split_dir/s1/*.wav, split_dir/s2/*.wav
    """
    split_dir = Path(split_dir)
    mix_dir = split_dir / "mix_both"
    s1_dir = split_dir / "s1"
    s2_dir = split_dir / "s2"

    if not mix_dir.exists():
        print(f"  WARNING: {mix_dir} not found")
        return

    mix_files = sorted(mix_dir.glob("*.wav"))
    mix_entries = []
    s1_entries = []
    s2_entries = []

    for mf in tqdm(mix_files, desc=f"  Scanning {out_dir.name}"):
        fname = mf.name
        s1_file = s1_dir / fname
        s2_file = s2_dir / fname
        if not s1_file.exists() or not s2_file.exists():
            continue
        info = sf.info(str(mf))
        n_samples = info.frames
        mix_entries.append([str(mf), n_samples])
        s1_entries.append([str(s1_file), n_samples])
        s2_entries.append([str(s2_file), n_samples])

    for name, entries in [("mix_both.json", mix_entries), ("s1.json", s1_entries), ("s2.json", s2_entries)]:
        with open(out_dir / name, "w") as f:
            json.dump(entries, f, indent=2)
    print(f"  {out_dir.name}: {len(mix_entries)} samples")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download datasets for TIGER training")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["echoset", "lrs2", "libri2mix"],
        choices=["echoset", "lrs2", "libri2mix", "all"],
        help="Datasets to download (default: all)",
    )
    parser.add_argument(
        "--output_dir",
        default=str(DATA_DIR),
        help=f"Base output directory (default: {DATA_DIR})",
    )
    args = parser.parse_args()

    datasets = args.datasets
    if "all" in datasets:
        datasets = ["echoset", "lrs2", "libri2mix"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for ds in datasets:
        print(f"\n{'='*60}")
        print(f"  Processing: {ds}")
        print(f"{'='*60}")
        if ds == "echoset":
            download_echoset(output_dir / "EchoSet")
        elif ds == "lrs2":
            download_lrs2(output_dir / "LRS2-2Mix")
        elif ds == "libri2mix":
            download_libri2mix(output_dir / "Libri2Mix")

    print("\n=== All done! ===")
    # Summary
    for ds_name, check_fn, ds_dir in [
        ("EchoSet", is_echoset_ready, output_dir / "EchoSet"),
        ("LRS2-2Mix", is_lrs2_ready, output_dir / "LRS2-2Mix"),
        ("Libri2Mix", is_libri2mix_ready, output_dir / "Libri2Mix"),
    ]:
        if ds_dir.exists():
            status = "READY" if check_fn(ds_dir) else "INCOMPLETE"
            print(f"  {ds_name}: {status} ({ds_dir})")


if __name__ == "__main__":
    main()
