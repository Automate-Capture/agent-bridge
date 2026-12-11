"""Figures for the README. Run: python3 figures.py (writes into the parent folder)."""

from pathlib import Path

from figkit import Fig

OUT = Path(__file__).resolve().parent.parent


def translate() -> Fig:
    f = Fig(
        900, 360,
        "A LangChain tool call named analyze_document is read by LangChainAdapter.ingest into a "
        "CanonicalMessage with intent analyze and a payload of document_id, format and size, then "
        "written by AutoGPTAdapter.egress as an AutoGPT task with the same document id, format "
        "and size. A ConversationRouter, shown separately, looks up the primary agent and fallbacks "
        "for a conversation id.",
    )
    f.tag(24, 22, "One message, from LangChain to AutoGPT")
    y, h = 40, 58
    xs = [24, 194, 364, 554, 724]
    ws = [140, 140, 160, 140, 152]
    f.box(xs[0], y, ws[0], h, "LangChain", "tool_calls JSON", id="a")
    f.box(xs[1], y, ws[1], h, "LangChainAdapter", ".ingest()", mono=True, id="b")
    f.box(xs[2], y, ws[2], h, "CanonicalMessage", "the shared format", kind="accent", id="c")
    f.box(xs[3], y, ws[3], h, "AutoGPTAdapter", ".egress()", mono=True, id="d")
    f.box(xs[4], y, ws[4], h, "AutoGPT", "task JSON", id="e")
    for a, b in zip("abcd", "bcde"):
        f.link(a, b)
    cols = [
        ["function:", "analyze_document", "arguments:", "document_id: doc_001", "format: pdf", "size: 1048576"],
        ["function name", "becomes an intent;", "arguments become", "the payload"],
        ["intent: analyze", "payload:", "document_id, format,", "size", "(checked for the intent)"],
        ["intent and payload", "are written as", "an AutoGPT task"],
        ["description: doc_001", "format: pdf", "size: 1048576", "subtasks: []"],
    ]
    for x, w, lines in zip(xs, ws, cols):
        yy = y + h + 22
        for ln in lines:
            cls = "ref" if ":" in ln or "_" in ln or ln in ("size", "document_id, format,") else "note"
            f.text(x, yy, ln, cls)
            yy += 16
    f.group(24, 232, 852, 84, "also in the gateway")
    f.box(40, 266, 190, 40, "ConversationRouter", mono=True, id="r")
    f.text(250, 282, "get_route(conversation_id) returns a primary agent and ordered", "note")
    f.text(250, 299, "fallbacks. The lookup is by conversation id; the intent is not used.", "note")
    f.text(24, 346, "Adapters translate at the edges; everything inside works on one format.", "say")
    return f


if __name__ == "__main__":
    for name, fn in [("translate", translate)]:
        print(fn().save(OUT / name))
