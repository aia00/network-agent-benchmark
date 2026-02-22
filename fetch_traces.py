#!/usr/bin/env python3
"""
Download and convert real-world traffic trace data.

Usage:
    python3 fetch_traces.py --all              # all five sources
    python3 fetch_traces.py --errant           # ERRANT mobile profiles only
    python3 fetch_traces.py --wetlinks         # WetLinks Starlink only
    python3 fetch_traces.py --confiwent        # Confiwent/Pensieve only
    python3 fetch_traces.py --fiveg            # uccmisl 5G sub-6GHz traces
    python3 fetch_traces.py --synthetic        # Synthetic high-throughput traces
    python3 fetch_traces.py --all --force      # re-download and reconvert

Requires git for cloning.  ERRANT conversion additionally needs scipy + pandas.
Synthetic traces require no downloads (generated locally).
"""

import argparse
import os
import shutil
import subprocess
import sys

_BASE = os.path.dirname(os.path.abspath(__file__))
_CACHE = os.path.join(_BASE, ".trace_cache")
_TRACES = os.path.join(_BASE, "traces")


def _clone(repo_url: str, dest: str) -> bool:
    """Shallow-clone a git repo.  Returns True on success."""
    if os.path.isdir(dest):
        print(f"  Using cached {dest}")
        return True
    print(f"  Cloning {repo_url} ...")
    r = subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, dest],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        print(f"  ERROR cloning: {r.stderr.strip()}", file=sys.stderr)
        return False
    return True


def _has_traces(subdir: str) -> bool:
    """Check if output directory already has converted traces."""
    d = os.path.join(_TRACES, subdir)
    if not os.path.isdir(d):
        return False
    return any(f.endswith(".jsonl.gz") for f in os.listdir(d))


def fetch_errant(force: bool = False) -> None:
    """Download and convert ERRANT mobile network profiles."""
    print("\n=== ERRANT (mobile network KDE profiles) ===")
    out = os.path.join(_TRACES, "errant")
    if _has_traces("errant") and not force:
        print("  Already converted — use --force to redo")
        return

    repo = os.path.join(_CACHE, "errant")
    if not _clone("https://github.com/marty90/errant.git", repo):
        return

    pickle_path = os.path.join(repo, "models.pickle")
    if not os.path.exists(pickle_path):
        print("  ERROR: models.pickle not found in repo", file=sys.stderr)
        return

    try:
        from converters.errant_conv import convert
        generated = convert(pickle_path, out)
        print(f"  Done: {len(generated)} traces in {out}")
    except ImportError as e:
        print(f"  ERROR: {e}")
        print("  Install dependencies: pip install pandas scipy",
              file=sys.stderr)
    except Exception as e:
        print(f"  ERROR during conversion: {e}", file=sys.stderr)


def fetch_wetlinks(force: bool = False) -> None:
    """Download and convert WetLinks Starlink measurements."""
    print("\n=== WetLinks (Starlink measurements) ===")
    out = os.path.join(_TRACES, "wetlinks")
    if _has_traces("wetlinks") and not force:
        print("  Already converted — use --force to redo")
        return

    repo = os.path.join(_CACHE, "wetlinks")
    if not _clone("https://github.com/sys-uos/WetLinks.git", repo):
        return

    # Find preprocessed CSV files
    preproc = os.path.join(repo, "Preprocessed_Data")
    if not os.path.isdir(preproc):
        # Try alternate paths
        for alt in ["preprocessed_data", "Preprocessed_data"]:
            alt_path = os.path.join(repo, alt)
            if os.path.isdir(alt_path):
                preproc = alt_path
                break

    csv_paths = []
    if os.path.isdir(preproc):
        for fname in sorted(os.listdir(preproc)):
            if fname.startswith("analysis_data_") and fname.endswith(".csv"):
                csv_paths.append(os.path.join(preproc, fname))

    if not csv_paths:
        # Fallback: try Raw_Data
        raw = os.path.join(repo, "Raw_Data")
        if os.path.isdir(raw):
            for fname in sorted(os.listdir(raw)):
                if "iperf" in fname and fname.endswith(".csv"):
                    csv_paths.append(os.path.join(raw, fname))

    if not csv_paths:
        print("  ERROR: no analysis_data CSVs found in repo", file=sys.stderr)
        return

    print(f"  Found {len(csv_paths)} CSV files")
    from converters.wetlinks_conv import convert
    generated = convert(csv_paths, out)
    print(f"  Done: {len(generated)} traces in {out}")


def fetch_confiwent(force: bool = False) -> None:
    """Download and convert Confiwent/Pensieve bandwidth traces."""
    print("\n=== Confiwent/Pensieve (bandwidth traces) ===")
    out = os.path.join(_TRACES, "confiwent")
    if _has_traces("confiwent") and not force:
        print("  Already converted — use --force to redo")
        return

    repo = os.path.join(_CACHE, "confiwent")
    if not _clone(
        "https://github.com/confiwent/Real-world-bandwidth-traces.git", repo
    ):
        return

    from converters.confiwent_conv import convert
    generated = convert(repo, out)
    print(f"  Done: {len(generated)} traces in {out}")


def fetch_fiveg(force: bool = False) -> None:
    """Download and convert uccmisl 5G sub-6GHz traces."""
    print("\n=== uccmisl/5Gdataset (5G sub-6GHz, Ireland) ===")
    out = os.path.join(_TRACES, "fiveg")
    if _has_traces("fiveg") and not force:
        print("  Already converted — use --force to redo")
        return

    repo = os.path.join(_CACHE, "5Gdataset")
    if not _clone("https://github.com/uccmisl/5Gdataset.git", repo):
        return

    try:
        from converters.fiveg_conv import convert
        generated = convert(repo, out)
        print(f"  Done: {len(generated)} traces in {out}")
    except Exception as e:
        print(f"  ERROR during conversion: {e}", file=sys.stderr)


def fetch_synthetic(force: bool = False) -> None:
    """Generate synthetic high-throughput traces (no download needed)."""
    print("\n=== Synthetic (high-throughput, 500 Mbps – 10 Gbps) ===")
    out = os.path.join(_TRACES, "synthetic")
    if _has_traces("synthetic") and not force:
        print("  Already converted — use --force to redo")
        return

    from converters.synthetic_conv import convert
    generated = convert(out, duration_sec=60, seed=42)
    print(f"  Done: {len(generated)} traces in {out}")


def main():
    parser = argparse.ArgumentParser(
        description="Download and convert traffic replay traces")
    parser.add_argument("--all", action="store_true",
                        help="Fetch all five data sources")
    parser.add_argument("--errant", action="store_true",
                        help="Fetch ERRANT mobile profiles")
    parser.add_argument("--wetlinks", action="store_true",
                        help="Fetch WetLinks Starlink data")
    parser.add_argument("--confiwent", action="store_true",
                        help="Fetch Confiwent/Pensieve bandwidth traces")
    parser.add_argument("--fiveg", action="store_true",
                        help="Fetch uccmisl 5G sub-6GHz traces")
    parser.add_argument("--synthetic", action="store_true",
                        help="Generate synthetic high-throughput traces")
    parser.add_argument("--force", action="store_true",
                        help="Re-download and reconvert even if traces exist")
    parser.add_argument("--clean-cache", action="store_true",
                        help="Remove cached git repos after conversion")
    args = parser.parse_args()

    if not any([args.all, args.errant, args.wetlinks, args.confiwent,
                args.fiveg, args.synthetic]):
        parser.print_help()
        print("\nERROR: specify at least one source (--all, --errant, "
              "--wetlinks, --confiwent, --fiveg, --synthetic)",
              file=sys.stderr)
        sys.exit(1)

    # git is required for everything except --synthetic
    needs_git = any([args.all, args.errant, args.wetlinks, args.confiwent,
                     args.fiveg])
    if needs_git and shutil.which("git") is None:
        print("ERROR: git is required for downloading trace data",
              file=sys.stderr)
        sys.exit(1)

    os.makedirs(_CACHE, exist_ok=True)
    os.makedirs(_TRACES, exist_ok=True)

    if args.all or args.errant:
        fetch_errant(args.force)
    if args.all or args.wetlinks:
        fetch_wetlinks(args.force)
    if args.all or args.confiwent:
        fetch_confiwent(args.force)
    if args.all or args.fiveg:
        fetch_fiveg(args.force)
    if args.all or args.synthetic:
        fetch_synthetic(args.force)

    if args.clean_cache and os.path.isdir(_CACHE):
        print(f"\nCleaning cache: {_CACHE}")
        shutil.rmtree(_CACHE)

    # Summary
    total = 0
    if os.path.isdir(_TRACES):
        for root, _dirs, files in os.walk(_TRACES):
            total += sum(1 for f in files if f.endswith(".jsonl.gz"))
    print(f"\n{'=' * 50}")
    print(f"Total trace files available: {total}")
    print(f"Traces directory: {_TRACES}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
