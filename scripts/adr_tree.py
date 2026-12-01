"""Decision tree of micro-qwen4 from the ADRs: reads the header of every docs/adr/NNN-*.md (title, status, date,
the "Links" and "Branches" lines) and writes the Mermaid graph and a plain list into docs/adr/README.md, between the
markers <!-- tree --> and <!-- /tree --> (GitHub draws Mermaid in Markdown itself).

    python scripts/adr_tree.py            # rewrites the tree in docs/adr/README.md
    python scripts/adr_tree.py --check    # only reports ADRs whose header the tree cannot read

Edges: "builds on" is a solid arrow from the base decision to the one built on it, "supersedes" a dashed one.
"""
import argparse
import re
from pathlib import Path

ADR = Path(__file__).resolve().parent.parent / "docs" / "adr"


def field(text, name):
    m = re.search(rf"^- \*\*{name}:\*\*\s*(.+)$", text, re.M)
    return m.group(1).strip() if m else ""


def parse(path):
    text = path.read_text()
    num = path.name[:3]
    title = re.search(r"^# ADR-\d+\.\s*(.+)$", text, re.M)
    links = field(text, "Links")
    part = lambda key: re.findall(r"ADR-(\d{3})", (re.search(rf"{key}([^;]*)", links) or [None, ""])[1] if links else "")
    branches = []
    for b in [s.strip() for s in field(text, "Branches").split(";") if s.strip()]:
        chosen = "(chosen" in b
        name = re.sub(r"\*\*|\((chosen[^)]*)\)", "", b).strip()
        branches.append((name, chosen, re.search(r"\((chosen[^)]*)\)", b).group(1) if chosen else ""))
    return {"num": num, "file": path.name, "title": title.group(1).strip() if title else path.stem,
            "status": field(text, "Status"), "date": field(text, "Date"),
            "base": part("builds on"), "replaces": part("supersedes"), "branches": branches}


def esc(s):
    return s.replace('"', "'").replace("<", "‹").replace(">", "›")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    adrs = [parse(p) for p in sorted(ADR.glob("[0-9][0-9][0-9]-*.md"))]
    nums = {d["num"] for d in adrs}
    bad = []
    for d in adrs:
        if not d["branches"] and d["num"] != "001":
            bad.append(f"ADR-{d['num']}: no \"Branches\" line")
        elif d["branches"] and not any(c for _, c, _ in d["branches"]):
            bad.append(f"ADR-{d['num']}: no branch marked \"(chosen)\"")
        for n in d["base"] + d["replaces"]:
            if n not in nums:
                bad.append(f"ADR-{d['num']}: links to ADR-{n}, no such file")
    for b in bad:
        print(b)
    if a.check:
        return
    out = ["<!-- tree -->", "## Decision tree", "",
           "Built from the ADR headers by `scripts/adr_tree.py`, do not edit by hand. A solid arrow: the decision",
           "builds on the earlier one. Dashed: supersedes. ✓ the chosen branch, · the others. Grey: superseded or",
           "rejected; dashed frame: proposed, waiting for a measurement.", "",
           "```mermaid", "flowchart TD"]
    for d in adrs:
        lines = [f"<b>ADR-{d['num']}</b> {esc(d['title'])}"]
        for name, chosen, note in d["branches"]:
            lines.append(("✓ " if chosen else "· ") + esc(name) + (f" ({esc(note)})" if note and note != "chosen" else ""))
        out.append(f'  A{d["num"]}["{"<br/>".join(lines)}"]')
        if "superseded" in d["status"] or "rejected" in d["status"]:
            out.append(f"  class A{d['num']} old")
        elif "proposed" in d["status"]:
            out.append(f"  class A{d['num']} open")
    up = {d["num"]: {n for n in d["base"] if n in nums} for d in adrs}

    def reaches(a, b, skip):                      # is b built on a through some path other than the edge skip
        seen, stack = set(), [b]
        while stack:
            x = stack.pop()
            for y in up[x]:
                if (y, x) == skip or y in seen:
                    continue
                if y == a:
                    return True
                seen.add(y); stack.append(y)
        return False

    for d in adrs:                                # transitive edges dropped: the graph shows direct steps only
        for n in sorted(up[d["num"]]):
            if not reaches(n, d["num"], (n, d["num"])):
                out.append(f"  A{n} --> A{d['num']}")
        for n in d["replaces"]:
            if n in nums:
                out.append(f"  A{n} -.->|superseded| A{d['num']}")
    out += ["  classDef old fill:#eee,color:#888,stroke:#bbb", "  classDef open stroke-dasharray:4 3,stroke-width:2px",
            "```", "", "### As a list", ""]
    for d in adrs:
        chosen = ", ".join(n for n, c, _ in d["branches"] if c)
        rest = ", ".join(n for n, c, _ in d["branches"] if not c)
        base = ", ".join(f"ADR-{n}" for n in d["base"])
        out.append(f"- [ADR-{d['num']}]({d['file']}) {d['title']} ({d['date']}, {d['status']})"
                   + (f": chosen {chosen}" if chosen else "") + (f"; against: {rest}" if rest else "")
                   + (f"; builds on {base}" if base else ""))
    out.append("<!-- /tree -->")
    readme = ADR / "README.md"
    text = readme.read_text()
    block = "\n".join(out)
    if "<!-- tree -->" in text:
        text = re.sub(r"<!-- tree -->.*<!-- /tree -->", lambda _: block, text, flags=re.S)
    else:
        text = text.rstrip("\n") + "\n\n" + block
    readme.write_text(text.rstrip("\n") + "\n")
    print(f"docs/adr/README.md: tree of {len(adrs)} ADR")


if __name__ == "__main__":
    main()
