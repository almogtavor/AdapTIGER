#!/usr/bin/env python3
"""
Download EchoSet dataset from HuggingFace and prepare it for TIGER training.

EchoSet: A speech separation dataset with noise and realistic reverberation.
The HF repo stores the data as split tar.gz files (EchoSet.tar.gz.aa + .ab).
These are concatenated, extracted, and organized into the JSON format
expected by TIGER's data module.

The data module expects JSON files in each split directory:
- mix.json: [[path, length], ...] for mixture audio
- s1.json: [[path, length], ...] for source 1
- s2.json: [[path, length], ...] for source 2
"""

import os
import sys
import json
import time
import shutil
import subprocess
import traceback
from pathlib import Path
from tqdm import tqdm
import soundfile as sf
import numpy as np


def dir_size_gb(path):
    """Calculate directory size in GB."""
    total = 0
    try:
        for entry in os.scandir(path):
            if entry.is_file(follow_symlinks=False):
                total += entry.stat().st_size
            elif entry.is_dir(follow_symlinks=False):
                total += dir_size_gb(entry.path)
    except (PermissionError, FileNotFoundError):
        pass
    return total / (1024**3)


def retry(fn, max_attempts=3, desc="operation"):
    """Run fn() with up to max_attempts retries."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as e:
            print(f"\n[RETRY] {desc} failed (attempt {attempt}/{max_attempts}): {e}")
            traceback.print_exc()
            if attempt == max_attempts:
                raise
            wait = min(10 * attempt, 60)
            print(f"[RETRY] Waiting {wait}s before retrying {desc}...")
            time.sleep(wait)


def download_echoset(output_dir: str = "DataPreProcess/EchoSet"):
    """Download and prepare EchoSet dataset for TIGER training."""

    output_path = Path(output_dir).absolute()
    tmp_dir = Path(os.environ.get("TMPDIR", "tmp")) / "echoset_extract"

    # Resolve cache paths
    hub_cache = os.environ.get(
        "HUGGINGFACE_HUB_CACHE",
        os.path.join(os.environ.get("HF_HOME",
                                    os.path.expanduser("~/.cache/huggingface")), "hub"),
    )

    print("=" * 80)
    print("DOWNLOAD CONFIGURATION")
    print("=" * 80)
    print(f"Output directory   : {output_path}")
    print(f"HF Hub cache       : {hub_cache}")
    print(f"Temp extract dir   : {tmp_dir}")
    print(f"Dataset            : https://huggingface.co/datasets/JusperLee/EchoSet")
    if os.path.exists(hub_cache):
        print(f"Hub cache size     : {dir_size_gb(hub_cache):.2f} GB")
    print("=" * 80)
    print(flush=True)

    start_time = time.time()

    # ── STEP 1: Download raw files using huggingface_hub ─────────────────
    print("\n[STEP 1/4] Downloading dataset files from HuggingFace...")

    def download_files():
        from huggingface_hub import snapshot_download
        local_dir = snapshot_download(
            "JusperLee/EchoSet",
            repo_type="dataset",
            resume_download=True,
        )
        print(f"Files downloaded to: {local_dir}")
        return Path(local_dir)

    repo_dir = retry(download_files, max_attempts=3, desc="snapshot_download")

    dl_elapsed = time.time() - start_time
    print(f"Download completed in {dl_elapsed/60:.1f} min")

    # List downloaded files
    print("\nDownloaded files:")
    for f in sorted(repo_dir.iterdir()):
        size_mb = f.stat().st_size / (1024**2) if f.is_file() else 0
        print(f"  {f.name:30s} {size_mb:8.1f} MB")
    print(flush=True)

    # ── STEP 2: Concatenate and extract the split tar.gz ─────────────────
    print("\n[STEP 2/4] Concatenating and extracting tar.gz parts...")

    tar_parts = sorted(repo_dir.glob("EchoSet.tar.gz.*"))
    if not tar_parts:
        # Maybe it's a single tar?
        tar_parts = sorted(repo_dir.glob("*.tar.gz"))

    if not tar_parts:
        print("ERROR: No tar files found in downloaded repo!")
        print(f"Contents: {[f.name for f in repo_dir.iterdir()]}")
        sys.exit(1)

    print(f"Found tar parts: {[p.name for p in tar_parts]}")
    for p in tar_parts:
        print(f"  {p.name}: {p.stat().st_size / (1024**3):.2f} GB")

    # Concatenate parts and extract
    tmp_dir.mkdir(parents=True, exist_ok=True)
    combined_tar = tmp_dir / "EchoSet.tar.gz"

    def extract_tar():
        if len(tar_parts) > 1:
            # Need to concatenate split parts
            if not combined_tar.exists() or combined_tar.stat().st_size == 0:
                print(f"Concatenating {len(tar_parts)} parts into {combined_tar}...")
                part_names = " ".join(str(p) for p in tar_parts)
                result = subprocess.run(
                    f"cat {part_names} > {combined_tar}",
                    shell=True,
                    capture_output=True,
                    text=True,
                )
                if result.returncode != 0:
                    raise RuntimeError(f"cat failed: {result.stderr}")
                print(f"Combined tar size: {combined_tar.stat().st_size / (1024**3):.2f} GB")
            else:
                print(f"Using existing combined tar: {combined_tar.stat().st_size / (1024**3):.2f} GB")
        else:
            combined_tar_src = tar_parts[0]
            if not combined_tar.exists():
                os.symlink(combined_tar_src, combined_tar)

        # Extract — use a marker file to track completion
        extract_dir = tmp_dir / "extracted"
        marker = extract_dir / ".extraction_complete"

        if marker.exists():
            print(f"Extraction already complete ({extract_dir}), reusing...")
        else:
            # Remove partial extraction
            if extract_dir.exists():
                shutil.rmtree(extract_dir)
            extract_dir.mkdir(parents=True, exist_ok=True)
            print(f"Extracting {combined_tar} to {extract_dir}...")
            result = subprocess.run(
                ["tar", "xzf", str(combined_tar), "-C", str(extract_dir)],
                capture_output=True,
                text=True,
                timeout=3600,
            )
            if result.returncode != 0:
                raise RuntimeError(f"tar extraction failed: {result.stderr}")
            # Mark extraction as complete
            marker.touch()
            print(f"Extraction complete. Size: {dir_size_gb(extract_dir):.2f} GB")

        return extract_dir

    extract_dir = retry(extract_tar, max_attempts=3, desc="tar extraction")

    extract_elapsed = time.time() - start_time
    print(f"Extraction completed in {extract_elapsed/60:.1f} min total")

    # ── STEP 3: Discover extracted structure ──────────────────────────────
    print("\n[STEP 3/4] Discovering dataset structure...")

    # Walk the extracted directory to find the data layout
    # Common EchoSet layouts:
    #   EchoSet/train/mix/*.wav, EchoSet/train/s1/*.wav, EchoSet/train/s2/*.wav
    #   EchoSet/train/mix_clean/*.wav, EchoSet/train/s1/*.wav, etc.
    print(f"Extracted directory structure (first 3 levels):")
    for root, dirs, files in os.walk(extract_dir):
        level = root.replace(str(extract_dir), "").count(os.sep)
        if level > 3:
            continue
        indent = "  " * level
        print(f"{indent}{os.path.basename(root)}/  ({len(files)} files, {len(dirs)} subdirs)")
        if files and level <= 3:
            sample_files = files[:5]
            print(f"{indent}  files: {sample_files}{'...' if len(files) > 5 else ''}")
    print(flush=True)

    # Find the split directories
    # EchoSet structure:
    #   .../EchoSet/train/{scene}/{room}/{sample_id}/mix.wav, spk1_reverb.wav, spk2_reverb.wav
    # Or standard flat structure:
    #   .../train/mix/*.wav, .../train/s1/*.wav, .../train/s2/*.wav
    def find_split_dirs(base_dir):
        """Find top-level split directories (train, val, test)."""
        results = {}
        for root, dirs, files in os.walk(base_dir):
            for d in dirs:
                d_lower = d.lower()
                canonical = None
                if d_lower in ("train", "tr"):
                    canonical = "train"
                elif d_lower in ("val", "validation", "dev", "cv"):
                    canonical = "val"
                elif d_lower in ("test", "tt", "eval"):
                    canonical = "test"
                if canonical and canonical not in results:
                    results[canonical] = os.path.join(root, d)
            # Don't recurse deeper than 6 levels looking for splits
            if root.replace(str(base_dir), "").count(os.sep) > 6:
                break
        return results

    split_dirs = find_split_dirs(extract_dir)
    print(f"\nFound split directories: {split_dirs}")

    if not split_dirs:
        print("ERROR: No split directories found in extracted data!")
        sys.exit(1)

    # ── STEP 4: Scan samples and create JSON metadata files ──────────────
    print(f"\n[STEP 4/4] Scanning samples and creating JSON metadata files...")

    # Detect whether the dataset uses flat structure or nested structure
    # by checking the first split directory
    first_split = list(split_dirs.values())[0]
    first_subdirs = os.listdir(first_split) if os.path.isdir(first_split) else []

    # Check if subdirs are "mix", "s1", etc. (flat) or scene names (nested)
    flat_keys = {"mix", "mix_clean", "mixture", "s1", "s2", "source1", "source2", "spk1", "spk2"}
    is_flat = any(d.lower() in flat_keys for d in first_subdirs)

    print(f"Dataset layout: {'flat (mix/s1/s2 subdirs)' if is_flat else 'nested (scene/room/sample)'}")

    for split_name, split_path in split_dirs.items():
        out_split_dir = output_path / split_name
        out_split_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 80}")
        print(f"Processing split: {split_name} -> {out_split_dir}")
        print(f"{'=' * 80}")

        if is_flat:
            # Flat structure: .../train/mix/*.wav
            subdirs = {d.lower(): os.path.join(split_path, d) for d in os.listdir(split_path)}
            key_map = {
                "mix": subdirs.get("mix") or subdirs.get("mix_clean") or subdirs.get("mixture"),
                "s1": subdirs.get("s1") or subdirs.get("source1") or subdirs.get("spk1"),
                "s2": subdirs.get("s2") or subdirs.get("source2") or subdirs.get("spk2"),
            }

            for key, src_dir in key_map.items():
                if not src_dir or not os.path.isdir(src_dir):
                    print(f"  {key}: not available")
                    continue

                wav_files = sorted(f for f in os.listdir(src_dir)
                                   if f.lower().endswith(('.wav', '.flac')))
                entries = []
                total_bytes = 0
                for fname in tqdm(wav_files, desc=f"  {split_name}/{key}", unit=" files"):
                    filepath = os.path.join(src_dir, fname)
                    try:
                        info = sf.info(filepath)
                        length = info.frames
                    except Exception:
                        length = 0
                    total_bytes += os.path.getsize(filepath)
                    entries.append([filepath, length])

                json_path = out_split_dir / f"{key}.json"
                with open(json_path, "w") as f:
                    json.dump(entries, f, indent=2)
                print(f"  {key}: {len(entries)} entries, {total_bytes / (1024**3):.2f} GB -> {json_path}")

        else:
            # Nested structure: .../train/{scene}/{room}/{sample_id}/mix.wav
            # Walk to find all sample directories containing audio files
            mix_entries = []
            s1_entries = []
            s2_entries = []
            total_bytes = 0

            # First pass: find all sample directories
            sample_dirs = []
            for root, dirs, files in os.walk(split_path):
                wav_files = [f for f in files if f.lower().endswith(('.wav', '.flac'))]
                if wav_files:
                    sample_dirs.append((root, wav_files))

            print(f"  Found {len(sample_dirs):,} sample directories")

            for root, wav_files in tqdm(sample_dirs, desc=f"  {split_name}", unit=" samples"):
                wav_map = {f.lower(): os.path.join(root, f) for f in wav_files}

                # Identify mix, s1, s2 files
                mix_file = wav_map.get("mix.wav") or wav_map.get("mixture.wav") or wav_map.get("mix_clean.wav")
                s1_file = wav_map.get("spk1_reverb.wav") or wav_map.get("s1.wav") or wav_map.get("spk1.wav") or wav_map.get("source1.wav")
                s2_file = wav_map.get("spk2_reverb.wav") or wav_map.get("s2.wav") or wav_map.get("spk2.wav") or wav_map.get("source2.wav")

                for filepath, entry_list in [(mix_file, mix_entries), (s1_file, s1_entries), (s2_file, s2_entries)]:
                    if filepath and os.path.isfile(filepath):
                        try:
                            info = sf.info(filepath)
                            length = info.frames
                        except Exception:
                            length = 0
                        try:
                            total_bytes += os.path.getsize(filepath)
                        except OSError:
                            pass
                        entry_list.append([filepath, length])

            # Write JSON files
            for key, entries in [("mix", mix_entries), ("s1", s1_entries), ("s2", s2_entries)]:
                json_path = out_split_dir / f"{key}.json"
                with open(json_path, "w") as f:
                    json.dump(entries, f, indent=2)
                print(f"  {key}: {len(entries):,} entries -> {json_path}")

            print(f"  Total size: {total_bytes / (1024**3):.2f} GB")

        print(flush=True)

    # ── Summary ──────────────────────────────────────────────────────────
    total_time = time.time() - start_time

    print(f"\n{'=' * 80}")
    print("DOWNLOAD AND PROCESSING COMPLETE")
    print(f"{'=' * 80}")
    print(f"Output          : {output_path}")
    print(f"Total time      : {total_time/60:.1f} min")

    # Print split counts
    for split_name in ["train", "val", "test"]:
        json_path = output_path / split_name / "mix.json"
        if json_path.exists():
            with open(json_path) as f:
                count = len(json.load(f))
            print(f"  {split_name}: {count:,} samples")
        else:
            print(f"  {split_name}: no data")

    if os.path.exists(output_path):
        print(f"Output size     : {dir_size_gb(output_path):.4f} GB (JSON metadata only)")

    # Clean up combined tar (keep extracted data)
    if combined_tar.exists() and len(tar_parts) > 1:
        print(f"\nCleaning up combined tar ({combined_tar.stat().st_size / (1024**3):.2f} GB)...")
        combined_tar.unlink()

    print(f"{'=' * 80}")
    print("Done!", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download EchoSet dataset")
    parser.add_argument("--output_dir", default="DataPreProcess/EchoSet",
                        help="Output directory for the dataset")
    args = parser.parse_args()

    download_echoset(args.output_dir)
