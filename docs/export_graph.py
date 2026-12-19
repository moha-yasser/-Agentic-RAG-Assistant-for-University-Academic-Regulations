"""Export the compiled LangGraph as Mermaid source and PNG (PNG rendering uses mermaid.ink).

Usage:  python docs/export_graph.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from arag.graph.builder import build_workflow  # noqa: E402

g = build_workflow().compile().get_graph()
(HERE / "graph.mmd").write_text(g.draw_mermaid(), encoding="utf-8")
try:
    (HERE / "graph.png").write_bytes(g.draw_mermaid_png())
    print("wrote docs/graph.mmd and docs/graph.png")
except Exception as e:  # offline: the .mmd can be pasted into https://mermaid.live
    print(f"wrote docs/graph.mmd (PNG failed: {e})")
