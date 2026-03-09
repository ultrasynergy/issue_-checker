import argparse
import json

from app.ai_engine import IssueClassifierEngine
from app.database import Base, SessionLocal, engine
from app.sync_service import rebuild_engine_index, run_full_range_sync, run_sync_once


def setup_engine() -> IssueClassifierEngine:
    Base.metadata.create_all(bind=engine)
    eng = IssueClassifierEngine()
    db = SessionLocal()
    try:
        rebuild_engine_index(db, eng)
    finally:
        db.close()
    return eng


def cmd_sync() -> None:
    eng = setup_engine()
    result = run_sync_once(eng)
    print(json.dumps(result, indent=2))


def cmd_analyze(issue_text: str) -> None:
    eng = setup_engine()
    result = eng.predict(issue_text)
    print(json.dumps(result, indent=2))


def cmd_smoke() -> None:
    sample = """[BUG] Prompt editor appears behind quick chat overlay when both are open.
Steps: Open quick chat, trigger prompt editor, editor not clickable.
Expected: prompt editor should be on top.
Actual: hidden behind overlay."""

    eng = setup_engine()
    sync_result = run_sync_once(eng)
    print("Sync Result:")
    print(json.dumps(sync_result, indent=2))

    analyze_result = eng.predict(sample)
    print("\nAnalyze Result:")
    print(json.dumps(analyze_result, indent=2))


def cmd_full_sync() -> None:
    eng = setup_engine()
    result = run_full_range_sync(eng)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Issue Checker MVP CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sync", help="Run one sync cycle")
    sub.add_parser("full-sync", help="Run full-range sync from issue #1 to latest issue number")

    p_analyze = sub.add_parser("analyze", help="Analyze one issue text")
    p_analyze.add_argument("--text", required=True, help="Issue text")

    sub.add_parser("smoke", help="Run sync + sample prediction")

    args = parser.parse_args()

    if args.cmd == "sync":
        cmd_sync()
    elif args.cmd == "full-sync":
        cmd_full_sync()
    elif args.cmd == "analyze":
        cmd_analyze(args.text)
    elif args.cmd == "smoke":
        cmd_smoke()


if __name__ == "__main__":
    main()
