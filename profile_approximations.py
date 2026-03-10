from __future__ import annotations

import cProfile
import json
import pstats
import time
from pathlib import Path
from typing import Any

from approximation.linear_approximation import compute_approximation as linear_compute_approximation
from approximation.quadratic_approximation import compute_approximation as quadratic_compute_approximation
from consts import DEFAULT_CUSTOM_FUNCTION_ARGS, DEFAULT_SECH4_ARGS

PROJECT_ROOT = Path(__file__).resolve().parent
PROFILES_DIR = PROJECT_ROOT / "profiles"
TOP_N = 20
PRINT_TOP_N = 5


def build_profile_args(base_args: dict[str, Any], run_name: str) -> dict[str, Any]:
    return dict(base_args) | {
        "NAME": f"profile_{run_name}",
        "SHOW_PROGRESS": False,
        "WARM_RESTART": False,
        "SAVE_EVERY": None,
        "SAVE_LAYERS": (),
    }


def format_func_name(filename: str, line_number: int, func_name: str) -> str:
    path = Path(filename)
    try:
        rel_path = path.relative_to(PROJECT_ROOT)
    except ValueError:
        rel_path = path
    return f"{rel_path}:{line_number}::{func_name}"


def is_repo_source_file(filename: str) -> bool:
    path = Path(filename)
    try:
        rel_path = path.relative_to(PROJECT_ROOT)
    except ValueError:
        return False
    return rel_path.parts[0] not in {".venv", "profiles", "__pycache__"}


def get_top_entries(stats: pstats.Stats, sort_by: str, limit: int, project_only: bool) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for (filename, line_number, func_name), (primitive_calls, total_calls, total_time, cumulative_time, _) in stats.stats.items():
        if project_only and not is_repo_source_file(filename):
            continue
        entries.append(
            {
                "function": format_func_name(filename, line_number, func_name),
                "primitive_calls": primitive_calls,
                "total_calls": total_calls,
                "total_time": total_time,
                "cumulative_time": cumulative_time,
            }
        )
    entries.sort(key=lambda entry: entry[sort_by], reverse=True)
    return entries[:limit]


def write_stats_text(profile: cProfile.Profile, output_path: Path, sort_key: str, limit: int) -> None:
    with output_path.open("w", encoding="utf-8") as file:
        stats = pstats.Stats(profile, stream=file)
        stats.strip_dirs()
        stats.sort_stats(sort_key)
        stats.print_stats(limit)


def print_entries(title: str, entries: list[dict[str, Any]], time_key: str) -> None:
    print(f"  {title}:")
    for entry in entries:
        print(
            "   "
            f"{entry['function']} | {time_key}={entry[time_key]:.3f}s | "
            f"cum={entry['cumulative_time']:.3f}s | calls={entry['total_calls']}"
        )


def profile_run(
    scheme_name: str,
    config_name: str,
    compute_function: Any,
    base_args: dict[str, Any],
) -> dict[str, Any]:
    run_name = f"{scheme_name}_{config_name}"
    args = build_profile_args(base_args, run_name)

    profile = cProfile.Profile()
    started_at = time.perf_counter()
    result = profile.runcall(compute_function, args)
    elapsed = time.perf_counter() - started_at

    run_dir = PROFILES_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    profile.dump_stats(str(run_dir / "profile.prof"))
    write_stats_text(profile, run_dir / "cumulative.txt", sort_key="cumulative", limit=TOP_N)
    write_stats_text(profile, run_dir / "tottime.txt", sort_key="tottime", limit=TOP_N)

    stats = pstats.Stats(profile)
    summary = {
        "scheme": scheme_name,
        "config": config_name,
        "elapsed_seconds": elapsed,
        "errors": result.as_dict(),
        "top_cumulative_project": get_top_entries(stats, sort_by="cumulative_time", limit=TOP_N, project_only=True),
        "top_tottime_project": get_top_entries(stats, sort_by="total_time", limit=TOP_N, project_only=True),
        "top_cumulative_overall": get_top_entries(stats, sort_by="cumulative_time", limit=TOP_N, project_only=False),
        "top_tottime_overall": get_top_entries(stats, sort_by="total_time", limit=TOP_N, project_only=False),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    runs = [
        ("linear", "default_sech4", linear_compute_approximation, DEFAULT_SECH4_ARGS),
        ("quadratic", "default_sech4", quadratic_compute_approximation, DEFAULT_SECH4_ARGS),
        ("linear", "default_custom", linear_compute_approximation, DEFAULT_CUSTOM_FUNCTION_ARGS),
        ("quadratic", "default_custom", quadratic_compute_approximation, DEFAULT_CUSTOM_FUNCTION_ARGS),
    ]

    all_summaries = []
    for scheme_name, config_name, compute_function, base_args in runs:
        summary = profile_run(scheme_name, config_name, compute_function, base_args)
        all_summaries.append(summary)

        hottest_cumulative = summary["top_cumulative_project"][0]
        hottest_tottime = summary["top_tottime_project"][0]
        run_title = f"{scheme_name} / {config_name}".upper()
        print("\n\n")
        print(run_title)
        print("=" * len(run_title))
        print(
            f"elapsed={summary['elapsed_seconds']:.3f}s, "
            f"L_inf={summary['errors']['L_inf']:.6g}"
        )
        print(f"  hottest cumulative: {hottest_cumulative['function']} ({hottest_cumulative['cumulative_time']:.3f}s)")
        print(f"  hottest self time: {hottest_tottime['function']} ({hottest_tottime['total_time']:.3f}s)")
        print_entries("top project cumulative", summary["top_cumulative_project"][:PRINT_TOP_N], "cumulative_time")
        print_entries("top project self time", summary["top_tottime_project"][:PRINT_TOP_N], "total_time")
        print_entries("top overall self time", summary["top_tottime_overall"][:PRINT_TOP_N], "total_time")
        print("\n")

    (PROFILES_DIR / "summary.json").write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
