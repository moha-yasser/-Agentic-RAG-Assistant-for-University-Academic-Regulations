"""Terminal chat with visible routing / self-correction / HITL steps.

Usage:  python -m arag.cli  [--program AI] [--completed CS101,CS102]
"""
import argparse
import json
import uuid

from arag.agent import stream_turn
from arag.graph.builder import build_graph


def show(node, update):
    for step in (update.get("trace") or [])[-1:]:
        info = {k: v for k, v in step.items() if k not in ("node",)}
        print(f"  · {node:<20} {json.dumps(info, ensure_ascii=False)[:220]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program")
    ap.add_argument("--completed", help="comma-separated passed course codes")
    args = ap.parse_args()
    profile = {"program": args.program}
    if args.completed is not None:
        profile["completed_courses"] = [c.strip().upper() for c in args.completed.split(",") if c.strip()]

    graph, thread = build_graph(), str(uuid.uuid4())
    print("Academic Regulations Assistant — type 'exit' to quit.")
    while (msg := input("\nYou: ").strip()) not in ("exit", "quit"):
        events = stream_turn(graph, thread, msg, profile=profile)
        while True:
            pause = None
            for node, update in events:
                if node == "__interrupt__":
                    pause = update
                else:
                    show(node, update)
                    if node == "finalize":
                        print(f"\nAssistant: {update['answer']}")
            if not pause:
                break
            print(f"\n⏸  HITL ({pause['type']}): {pause['question']}")
            if pause["type"] == "approval":
                print(pause["draft"])
                action = input("approve / revise / reject: ").strip().lower() or "reject"
                resume = {"action": action}
                if action == "revise":
                    resume["feedback"] = input("Feedback: ")
            else:
                resume = input("Answer: ")
            events = stream_turn(graph, thread, resume=resume)
        profile = None  # keep the profile stored in the thread from now on


if __name__ == "__main__":
    main()
