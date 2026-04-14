"""
Analyze Arize traces using the OpenInference span filter.

Uses the `ax` CLI (from arize-skills) to export spans, then applies
the OpenInference filter to separate semantically-rich spans from
plain infrastructure spans.

Usage:
    python analyze_traces.py                          # Analyze default project
    python analyze_traces.py --project ben-test2      # Specific project
    python analyze_traces.py --errors-only            # Only error spans
    python analyze_traces.py --high-latency 5000      # Spans > 5s
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from typing import Optional

from filters.openinference_filter import (
    filter_spans_from_phoenix,
    is_openinference_span,
    print_filter_summary,
)


def export_spans(
    project_id: str,
    filter_expr: Optional[str] = None,
    limit: int = 50,
) -> list[dict]:
    """Export spans from Arize using the ax CLI."""
    cmd = ["ax", "spans", "export", project_id, "-l", str(limit), "--stdout"]
    if filter_expr:
        cmd.extend(["--filter", filter_expr])

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 and "No spans found" not in result.stdout:
        print(f"[warn] ax returned code {result.returncode}: {result.stderr}")

    output = result.stdout.strip()
    for line in output.splitlines():
        if line.strip().startswith("["):
            output = output[output.index("[") :]
            break

    try:
        return json.loads(output)
    except json.JSONDecodeError:
        print(f"[warn] Could not parse ax output")
        return []


def analyze_errors(spans: list[dict]) -> list[dict]:
    """Find and summarize error spans."""
    errors = [s for s in spans if s.get("status_code") == "ERROR"]
    if not errors:
        print("\n  No errors found.")
        return []

    print(f"\n  Found {len(errors)} error span(s):\n")
    for s in errors:
        name = s.get("name", "unnamed")
        msg = s.get("status_message", "no message")
        trace_id = s.get("context", {}).get("trace_id", "?")
        kind = s.get("attributes", {}).get("openinference.span.kind", "N/A")
        start = s.get("start_time", "?")

        print(f"  ERROR  {name}")
        print(f"         kind={kind}  trace={trace_id[:16]}...")
        print(f"         time={start}")
        print(f"         message: {msg[:120]}")
        print()

    return errors


def analyze_latency(spans: list[dict], threshold_ms: float = 5000) -> list[dict]:
    """Find spans exceeding the latency threshold."""
    slow = []
    for s in spans:
        start = s.get("start_time")
        end = s.get("end_time")
        if start and end:
            try:
                t0 = datetime.fromisoformat(start.replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(end.replace("Z", "+00:00"))
                latency_ms = (t1 - t0).total_seconds() * 1000
                if latency_ms > threshold_ms:
                    slow.append({**s, "_latency_ms": latency_ms})
            except (ValueError, TypeError):
                pass

    if not slow:
        print(f"\n  No spans exceeding {threshold_ms}ms latency.")
        return []

    slow.sort(key=lambda x: x["_latency_ms"], reverse=True)
    print(f"\n  Found {len(slow)} span(s) exceeding {threshold_ms}ms:\n")
    for s in slow[:15]:
        name = s.get("name", "unnamed")
        lat = s["_latency_ms"]
        kind = s.get("attributes", {}).get("openinference.span.kind", "N/A")
        model = s.get("attributes", {}).get("llm.model_name", "")
        print(f"  SLOW   {name:40s}  {lat:>8.0f}ms  kind={kind}  model={model}")

    return slow


def main():
    parser = argparse.ArgumentParser(description="Analyze Arize traces with OpenInference filter")
    parser.add_argument("--project", default="TW9kZWw6NzI5ODkxNzgwODpvK0R3", help="Project name or base64 ID")
    parser.add_argument("--limit", type=int, default=50, help="Max spans to export")
    parser.add_argument("--errors-only", action="store_true", help="Only export error spans")
    parser.add_argument("--high-latency", type=float, default=5000, help="Latency threshold in ms")
    args = parser.parse_args()

    print("=" * 70)
    print("  Arize Trace Analysis with OpenInference Span Filter")
    print("=" * 70)

    # 1. Export all spans
    print(f"\n[1] Exporting spans from project {args.project}...")
    filter_expr = "status_code = 'ERROR'" if args.errors_only else None
    spans = export_spans(args.project, filter_expr=filter_expr, limit=args.limit)
    print(f"    Exported {len(spans)} spans")

    if not spans:
        print("    No spans found. Check project ID and --days setting.")
        return

    # 2. Apply OpenInference filter
    print(f"\n[2] Applying OpenInference span filter...")
    oi_spans, non_oi_spans = filter_spans_from_phoenix(spans)
    print_filter_summary(oi_spans, non_oi_spans)

    # 3. Error analysis
    print(f"\n[3] Error Analysis")
    print("-" * 50)
    analyze_errors(spans)

    # 4. Latency analysis (only on OpenInference spans)
    print(f"\n[4] Latency Analysis (OpenInference spans, threshold={args.high_latency}ms)")
    print("-" * 50)
    analyze_latency(oi_spans, threshold_ms=args.high_latency)

    # 5. Span kind breakdown
    print(f"\n[5] OpenInference Span Kind Breakdown")
    print("-" * 50)
    kind_counts: dict[str, int] = {}
    for s in oi_spans:
        kind = s.get("attributes", {}).get("openinference.span.kind", "UNKNOWN")
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    for kind, count in sorted(kind_counts.items(), key=lambda x: -x[1]):
        print(f"    {kind:20s}  {count}")

    # 6. Non-OI span summary
    if non_oi_spans:
        print(f"\n[6] Non-OpenInference Spans (filtered out)")
        print("-" * 50)
        non_oi_names: dict[str, int] = {}
        for s in non_oi_spans:
            name = s.get("name", "unnamed")
            non_oi_names[name] = non_oi_names.get(name, 0) + 1
        for name, count in sorted(non_oi_names.items(), key=lambda x: -x[1]):
            print(f"    {name:40s}  x{count}")


if __name__ == "__main__":
    main()
