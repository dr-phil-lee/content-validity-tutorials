"""Export every codelab in codelabs/ to docs/ (the folder GitHub Pages serves) with claat.
Asides are authored as a line `Negative` or `Positive` followed by a line starting with `: `;
claat's markdown parser needs the `> aside negative` form, so they are rewritten on the way through."""
import pathlib, re, subprocess, sys, tempfile
root = pathlib.Path(__file__).resolve().parent.parent
tmp = pathlib.Path(tempfile.mkdtemp())
for src in sorted((root / "codelabs").glob("*.md")):
    text = src.read_text(encoding="utf8")
    text = re.sub(r"^(Negative|Positive)\s*\n:\s*(.+)$",
                  lambda m: f"> aside {m.group(1).lower()}\n> {m.group(2)}", text, flags=re.M)
    out = tmp / src.name
    out.write_text(text, encoding="utf8")
    subprocess.run([str(root / "tools" / "claat.exe"), "export", "-o", str(root / "docs"), str(out)], check=True)
# claat records the path of the source file; replace it with the path in this repository
import json
for meta in (root / "docs").glob("*/codelab.json"):
    d = json.loads(meta.read_text(encoding="utf8"))
    d["source"] = "codelabs/" + pathlib.Path(d["source"]).name
    meta.write_text(json.dumps(d, indent=2), encoding="utf8")
(root / "docs" / ".nojekyll").touch()
