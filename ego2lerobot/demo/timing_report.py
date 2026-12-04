"""Summarise ``_timing.json`` sidecars written by the conversion worker.

Usage::

    python -m ego2lerobot.demo.timing_report <dataset-root> [<root> ...]

Each episode writes ``_timing.json`` with per-stage wall times.  The report
prints per-episode rows and aggregate means/medians, which makes it easy to
see whether reader decode, frame submission, encoder drain or auxiliary
sidecars dominate.  Compare runs only at the same worker count: the stages are
CPU-bound and concurrency changes them.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Iterable, Sequence

# Fixed order so tables from different runs line up.
STAGES = (
    "prepare_output_s",
    "validate_s",
    "metadata_s",
    "calibration_resolve_s",
    "import_lerobot_s",
    "dataset_create_s",
    "read_frames_s",
    "mapping_s",
    "add_frame_s",
    "save_episode_s",
    "finalize_s",
    "auxiliary_s",
    "episode_metadata_s",
    "calibration_write_s",
    "conversion_meta_s",
    "commit_s",
)


def load_episodes(roots: Iterable[str | Path]) -> list[dict[str, Any]]:
    episodes = []
    for root in roots:
        for path in sorted(Path(root).expanduser().glob("**/_timing.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["_path"] = str(path.parent)
            episodes.append(payload)
    return episodes


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _median(values: Sequence[float]) -> float:
    return statistics.median(values) if values else 0.0


def format_report(episodes: Sequence[dict[str, Any]]) -> str:
    if not episodes:
        return "no _timing.json files found"

    lines = []
    header = f"{'episode':<44} {'frames':>7} {'total':>8} " + " ".join(
        f"{name.removesuffix('_s'):>10}" for name in STAGES
    )
    lines.append(header)
    for episode in episodes:
        stages = episode.get("stages_s", {})
        row = (
            f"{Path(episode['_path']).name[:44]:<44} "
            f"{episode.get('frames', 0):>7} "
            f"{episode.get('total_s', 0.0):>8.1f} "
            + " ".join(f"{stages.get(name, 0.0):>10.1f}" for name in STAGES)
        )
        lines.append(row)

    totals = [float(episode.get("total_s", 0.0)) for episode in episodes]
    lines.append("")
    lines.append(f"episodes={len(episodes)} frames={sum(e.get('frames', 0) for e in episodes)}")
    lines.append(f"total_s: mean={_mean(totals):.1f} median={_median(totals):.1f} "
                 f"min={min(totals):.1f} max={max(totals):.1f}")
    lines.append("")
    lines.append(f"{'stage':<24} {'mean_s':>10} {'median_s':>10} {'share':>8}")
    sum_total = sum(totals) or 1.0
    for name in STAGES:
        values = [float(e.get("stages_s", {}).get(name, 0.0)) for e in episodes]
        lines.append(
            f"{name:<24} {_mean(values):>10.1f} {_median(values):>10.1f} "
            f"{sum(values) / sum_total:>7.1%}"
        )
    unaccounted = [float(e.get("unaccounted_s", 0.0)) for e in episodes]
    lines.append(
        f"{'unaccounted_s':<24} {_mean(unaccounted):>10.1f} "
        f"{_median(unaccounted):>10.1f} {sum(unaccounted) / sum_total:>7.1%}"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", help="dataset root(s) to scan")
    parser.add_argument("--json", type=Path, help="also write the raw rows here")
    args = parser.parse_args(argv)

    episodes = load_episodes(args.roots)
    print(format_report(episodes))
    if args.json:
        args.json.write_text(json.dumps(episodes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nraw timings written to {args.json}")
    return 0 if episodes else 1


if __name__ == "__main__":
    raise SystemExit(main())
