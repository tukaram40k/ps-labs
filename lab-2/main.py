"""Lab 2 entry point.

Two small utilities live here:

* `run` - run one of the lab tasks (default)
* `pdf-to-md` - convert `doc.pdf` into `document.md` (used once to prepare the lab text)
"""

from __future__ import annotations

import argparse
import importlib
import os
from typing import Any

def _run_task(task: str) -> None:
    # tasks live under lab-2/tasks as plain scripts.
    module_name = f"lab-2.tasks.{task}"  # not importable as-is (dash), use file import below
    raise RuntimeError(
        f"Cannot import '{module_name}' because folder contains a dash. "
        "Run the task script directly instead (e.g. lab-2/tasks/task-1-1.py)."
    )

def _pdf_to_md(pdf_path: str, output_md: str) -> None:
    import pdfplumber
    import pandas as pd

    def table_to_markdown(table: Any) -> str:
        df = pd.DataFrame(table)
        return df.to_markdown(index=False)

    with pdfplumber.open(pdf_path) as pdf:
        md: list[str] = []
        for page_num, page in enumerate(pdf.pages, start=1):
            md.append(f"# Page {page_num}\n")
            text = page.extract_text()
            if text:
                md.append(text)
                md.append("\n")

            for i, table in enumerate(page.extract_tables()):
                md.append(f"## Table {i+1}\n")
                md.append(table_to_markdown(table))
                md.append("\n")

    with open(output_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("Markdown file created:", output_md)

def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=False)

    p_run = sub.add_parser("run", help="Run a task")
    p_run.add_argument("--task", default="task-1-1", help="Task script name without .py")

    p_pdf = sub.add_parser("pdf-to-md", help="Convert doc.pdf to document.md")
    p_pdf.add_argument("--pdf", default="doc.pdf")
    p_pdf.add_argument("--out", default="document.md")

    args = parser.parse_args()

    cmd = args.cmd or "run"
    if cmd == "run":
        # Because `lab-2` contains a dash, Python package imports won't work without extra setup.
        # Keep this simple and just tell the user what to run.
        task_file = os.path.join(os.path.dirname(__file__), "tasks", f"{args.task}.py")
        print(f"Run: {task_file}")
        return

    if cmd == "pdf-to-md":
        _pdf_to_md(args.pdf, args.out)
        return

    raise SystemExit(2)

if __name__ == "__main__":
    main()
import pdfplumber
import pandas as pd

PDF_PATH = "doc.pdf"
OUTPUT_MD = "document.md"

def table_to_markdown(table):
    df = pd.DataFrame(table)
    return df.to_markdown(index=False)

with pdfplumber.open(PDF_PATH) as pdf:
    md = []

    for page_num, page in enumerate(pdf.pages, start=1):

        md.append(f"# Page {page_num}\n")

        text = page.extract_text()
        if text:
            md.append(text)
            md.append("\n")

        tables = page.extract_tables()

        for i, table in enumerate(tables):
            md.append(f"## Table {i+1}\n")
            md.append(table_to_markdown(table))
            md.append("\n")

with open(OUTPUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(md))

print("Markdown file created:", OUTPUT_MD)