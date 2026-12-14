"""Convert every codelab in codelabs/ to a Jupyter/Colab notebook in notebooks/.
Text becomes Markdown cells, python blocks become code cells, bash blocks become `!` cells,
and console blocks (the output we obtained) become "Expected output" Markdown blocks."""
import json, pathlib, re

root = pathlib.Path(__file__).resolve().parent.parent
REPO = "dr-phil-lee/content-validity-tutorials"
SITE = "https://dr-phil-lee.github.io/content-validity-tutorials/"


def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def convert(src):
    text = src.read_text(encoding="utf8")
    head, body = text.split("\n# ", 1)
    codelab_id = re.search(r"^id:\s*(\S+)", head, flags=re.M).group(1)
    title, body = body.split("\n", 1)
    body = re.sub(r"^Duration:.*\n", "", body, flags=re.M)
    body = re.sub(r"^(Negative|Positive)\s*\n:\s*(.+)$",
                  lambda m: f"> **{'Caution' if m.group(1) == 'Negative' else 'Tip'}:** {m.group(2)}", body, flags=re.M)
    name = src.stem.replace("-", "_") + ".ipynb"
    badge = (f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
             f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name})")
    cells = [md_cell(f"# {title}\n\n{badge}\n\nThis notebook is the runnable version of the codelab at "
                     f"{SITE}{codelab_id}/. Run the cells from top to bottom. "
                     f"Blocks marked *Expected output* show what we obtained; your numbers can differ slightly "
                     f"across hardware and library versions.")]
    parts = re.split(r"^```(\w*)\n(.*?)^```\s*$", body, flags=re.M | re.S)
    buf = ""
    for i in range(0, len(parts), 3):
        buf += parts[i]
        if i + 2 >= len(parts):
            break
        lang, code = parts[i + 1], parts[i + 2]
        if lang == "console":
            buf += f"*Expected output*\n\n```text\n{code}```\n"
            continue
        if buf.strip():
            cells.append(md_cell(buf))
        buf = ""
        if lang == "bash":
            code = "\n".join("!" + l.replace("pip install", "pip install -q") for l in code.strip().splitlines())
        cells.append(code_cell(code))
    if buf.strip():
        cells.append(md_cell(buf))
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}}}
    out = root / "notebooks" / name
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf8")
    n_code = sum(c["cell_type"] == "code" for c in cells)
    print(f"ok\t{name}\t{len(cells)} cells, {n_code} code")


(root / "notebooks").mkdir(exist_ok=True)
for src in sorted((root / "codelabs").glob("*.md")):
    convert(src)
