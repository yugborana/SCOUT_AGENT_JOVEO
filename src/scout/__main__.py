"""CLI entry point: `python -m scout "Data Analyst, Bangalore"`."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid

from dotenv import load_dotenv
from langgraph.types import Command

from scout.config import MAX_CONCURRENCY, OUTPUT_DIR, PROJECT_ROOT
from scout.graph import export_mermaid, open_async_graph


def _prompt_for_answers(questions: list[str]) -> dict[str, str]:
    """Prompt the user in the terminal for each clarifying question."""
    print("\nClarification needed before searching:")
    answers: dict[str, str] = {}
    for idx, question in enumerate(questions, start=1):
        print(f"  {idx}. {question}")
        answers[question] = input("  > ").strip()
    return answers


def _prompt_for_plan_approval(plan_dict: dict) -> dict:
    """Display the SearchPlan and let the user approve or edit title variants/location."""
    print("\nProposed Search Plan:")
    print(f"  Title variants : {', '.join(plan_dict.get('title_variants', []))}")
    print(f"  Location       : {plan_dict.get('location', '')} ({plan_dict.get('country', '')})")
    print(f"  Max days old   : {plan_dict.get('max_days_old', 30)}")
    print(f"  Target count   : {plan_dict.get('target_count', 100)}")
    ans = input("  Approve? [Y/edit]: ").strip().lower()
    if ans in ("", "y", "yes"):
        return {"approved": True}
    new_titles = input("  New title variants (comma-separated, blank to keep): ").strip()
    new_loc = input("  New location (blank to keep): ").strip()
    edits: dict = {}
    if new_titles:
        edits["title_variants"] = [t.strip() for t in new_titles.split(",") if t.strip()]
    if new_loc:
        edits["location"] = new_loc
    return {"approved": True, "plan": edits}


async def run_cli_async(
    raw_request: str,
    *,
    export_diagram: bool = False,
    use_cache: bool = True,
    auto_approve: bool = False,
    user_id: str = "default",
    thread_id: str | None = None,
) -> int:
    """Run the Talent Market Scout graph end-to-end on a single async event loop."""
    load_dotenv()
    async with open_async_graph() as graph:
        if export_diagram:
            diagram_path = PROJECT_ROOT / "docs" / "graph.mmd"
            export_mermaid(graph, diagram_path)
            print(f"Exported Mermaid diagram to {diagram_path}")

        active_thread_id = thread_id or str(uuid.uuid4())
        config = {
            "configurable": {"thread_id": active_thread_id},
            "max_concurrency": MAX_CONCURRENCY,
        }
        snapshot = await graph.aget_state(config)
        pending = [
            intr
            for task in (getattr(snapshot, "tasks", ()) or ())
            for intr in (getattr(task, "interrupts", ()) or ())
        ]
        if thread_id and pending:
            payload = pending[0].value if hasattr(pending[0], "value") else pending[0]
            if isinstance(payload, dict) and payload.get("type") == "approve_plan":
                current_input: dict | Command = Command(
                    resume=_prompt_for_plan_approval(payload.get("plan", {}))
                )
            else:
                questions = payload.get("questions", []) if isinstance(payload, dict) else []
                current_input = Command(resume=_prompt_for_answers(questions))
        else:
            current_input = {
                "raw_request": raw_request,
                "use_cache": use_cache,
                "auto_approve": auto_approve,
                "user_id": user_id,
            }

        while True:
            result = await graph.ainvoke(current_input, config=config)
            interrupts = result.get("__interrupt__")
            if not interrupts:
                break
            print(f"\n[Thread ID: {active_thread_id}]")
            payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
            if isinstance(payload, dict) and payload.get("type") == "approve_plan":
                resume_val = _prompt_for_plan_approval(payload.get("plan", {}))
                current_input = Command(resume=resume_val)
                continue
            questions = payload.get("questions", []) if isinstance(payload, dict) else []
            if not questions:
                break
            answers = _prompt_for_answers(questions)
            current_input = Command(resume=answers)

    brief = result.get("brief")
    brief_md = result.get("brief_markdown", "")
    print("\n" + brief_md)

    if brief is not None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "latest_brief.json").write_text(
            brief.model_dump_json(indent=2), encoding="utf-8"
        )
        (OUTPUT_DIR / "latest_brief.md").write_text(brief_md, encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument(
        "request",
        nargs="?",
        default="",
        help="Hiring request, e.g. 'Data Analyst, Bangalore' (omit when resuming --thread-id)",
    )
    parser.add_argument(
        "--export-mermaid",
        action="store_true",
        help="Export the graph Mermaid diagram to docs/graph.mmd",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the on-disk Adzuna response cache",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip the search plan approval pause",
    )
    parser.add_argument(
        "--user-id",
        default="default",
        help="User ID for remembered preferences (currency, work_mode)",
    )
    parser.add_argument(
        "--thread-id",
        default=None,
        help="Optional thread_id to resume a paused run from AsyncSqliteSaver",
    )
    args = parser.parse_args(argv)
    return asyncio.run(
        run_cli_async(
            args.request,
            export_diagram=args.export_mermaid,
            use_cache=not args.no_cache,
            auto_approve=args.auto_approve,
            user_id=args.user_id,
            thread_id=args.thread_id,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
