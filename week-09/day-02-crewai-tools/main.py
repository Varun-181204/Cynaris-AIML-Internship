
import argparse
from datetime import datetime
from pathlib import Path
import re

from crew import run
from search_tools import (
    get_search_results,
    get_search_urls,
    reset_search_urls,
)


def validate_citations(report: str, searched_urls: set):
    report_urls = set(
        re.findall(r"https?://[^\s\]\[()<>\"']+", report)
    )
    report_urls = {url.rstrip(".,;:") for url in report_urls}

    unsupported = report_urls - searched_urls

    for url in sorted(unsupported, key=len, reverse=True):
        report = report.replace(url, "[REMOVED: unverified URL]")

    return report, report_urls, unsupported


def build_source_section(records: list) -> str:
    lines = ["## Verified Search Sources", ""]

    if not records:
        lines.append("No search sources were collected.")
        return "\n".join(lines)

    for index, record in enumerate(records, 1):
        lines.extend([
            f"{index}. **{record['title']}**",
            f"   - URL: {record['url']}",
            f"   - Search snippet: {record['snippet']}",
            "",
        ])

    return "\n".join(lines)


def build_validation_section(
    report_urls: set,
    searched_urls: set,
    unsupported: set,
    records: list,
) -> str:
    valid = report_urls & searched_urls

    if unsupported:
        status = (
            "FAILED: Unsupported URLs were detected and removed. "
            "Human review is required."
        )
    elif not records:
        status = "FAILED: No search sources were collected."
    elif not report_urls:
        status = (
            "SOURCE CAPTURE PASSED: Search records were collected and appended "
            "separately. Factual claims still require human review."
        )
    else:
        status = "PASSED: All URLs in the AI-generated report came from search results."

    return "\n".join([
        "## Programmatic Citation Validation",
        "",
        f"- URLs in AI-generated report: {len(report_urls)}",
        f"- URLs returned by search tool: {len(searched_urls)}",
        f"- Matching URLs: {len(valid)}",
        f"- Unsupported URLs removed: {len(unsupported)}",
        f"- Search source records collected: {len(records)}",
        "",
        "## Review Status",
        "",
        status,
        "",
        "This check verifies URL provenance only. It does not independently "
        "verify factual claims or the full contents of webpages.",
    ])


def main():
    parser = argparse.ArgumentParser(
        description="Run W9D2 CrewAI tools workflow"
    )
    parser.add_argument(
        "--topic",
        default="How generative AI is used in healthcare",
    )
    args = parser.parse_args()

    reset_search_urls()
    result = run(args.topic)

    # Retrieve each agent's actual task output.
    task_outputs = result.tasks_output

    if len(task_outputs) < 3:
        raise RuntimeError(
            "Expected research, writing, and review task outputs."
        )

    research_report = task_outputs[0].raw
    writer_report = task_outputs[1].raw
    reviewer_note = task_outputs[2].raw

    searched_urls = get_search_urls()
    records = get_search_results()

    clean_report, report_urls, unsupported = validate_citations(
        writer_report,
        searched_urls,
    )

    final_report = "\n\n".join([
        f"# Research Report: {args.topic}",
        clean_report,
        "## Quality Review",
        reviewer_note,
        build_source_section(records),
        build_validation_section(
            report_urls,
            searched_urls,
            unsupported,
            records,
        ),
    ])

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    path = output_dir / f"report_{datetime.now():%Y%m%d_%H%M%S}.md"
    path.write_text(final_report, encoding="utf-8")

    print(f"\nReport saved to: {path}")
    print("\nResearch output captured:", bool(research_report.strip()))
    print("Writer output captured:", bool(writer_report.strip()))
    print("Reviewer output captured:", bool(reviewer_note.strip()))
    print("\n" + build_validation_section(
        report_urls,
        searched_urls,
        unsupported,
        records,
    ))


if __name__ == "__main__":
    main()

