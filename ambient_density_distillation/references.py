"""Mirror the BibTeX source for browsers that block fetch on file:// pages."""
import json
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"


def offline_data():
    source = (WEB / "reference.bib").read_text(encoding="utf-8")
    return "// Generated from reference.bib by references.py\nconst offlineBib = " + json.dumps(source) + ";\n"


def export_references(target=WEB / "data"):
    path = target / "references.js"
    data = offline_data()
    if not path.exists() or path.read_text(encoding="utf-8") != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8")


if __name__ == "__main__":
    export_references()
