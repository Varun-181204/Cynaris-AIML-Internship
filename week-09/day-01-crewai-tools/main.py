"""Run the CrewAI research crew with or without web search."""
import argparse
from datetime import datetime
from pathlib import Path

from crew import build_crew


OUTPUT_DIR = Path(__file__).parent / "outputs"


def run_research(topic: str, use_web_search: bool) -> str:
    crew = build_crew(use_web_search=use_web_search)
    result = crew.kickoff(inputs={"topic": topic})
    return getattr(result, "raw", str(result))


def save_report(filename: str, content: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    path.write_text(content, encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="CrewAI multi-agent research crew")
    parser.add_argument(
        "--mode",
        choices=["no-web", "web", "both"],
        default="both",
        help="Run without web search, with web search, or both (default: both).",
    )
    parser.add_argument(
        "--topic",
        default="Applications of Generative AI in Healthcare",
        help="Research topic for the agents.",
    )
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports = {}

    if args.mode in ("no-web", "both"):
        print("\n=== RUN 1: WITHOUT WEB SEARCH ===\n")
        reports["no_web"] = run_research(args.topic, use_web_search=False)
        path = save_report(f"report_no_web_{stamp}.md", reports["no_web"])
        print(f"\nSaved: {path}")

    if args.mode in ("web", "both"):
        print("\n=== RUN 2: WITH DUCKDUCKGO WEB SEARCH ===\n")
        reports["web"] = run_research(args.topic, use_web_search=True)
        path = save_report(f"report_with_web_{stamp}.md", reports["web"])
        print(f"\nSaved: {path}")

    if args.mode == "both":
        comparison = (
            f"# Output Comparison\n\n"
            f"**Topic:** {args.topic}\n\n"
            f"## Without web search\n"
            f"- Uses the local model's existing knowledge.\n"
            f"- May provide useful background but can lack current evidence and verifiable links.\n"
            f"- Time-sensitive claims require independent verification.\n\n"
            f"## With web search\n"
            f"- Researcher is equipped with DuckDuckGo search.\n"
            f"- Can include retrieved titles, snippets, and URLs when search succeeds.\n"
            f"- Search availability and source quality can vary; retrieved claims still need review.\n\n"
            f"## Observed run outputs\n"
            f"- No-web report characters: {len(reports['no_web'])}\n"
            f"- Web-enabled report characters: {len(reports['web'])}\n"
            f"- Compare the two saved reports for source links, specificity, coverage, and unsupported claims.\n"
        )
        comparison_path = save_report(f"comparison_{stamp}.md", comparison)
        print(f"\nComparison saved: {comparison_path}")

    print("\nCrewAI run completed. Check the outputs folder.")


if __name__ == "__main__":
    main()
