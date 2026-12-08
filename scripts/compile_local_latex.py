#!/usr/bin/env python3
"""Compile main.tex and remove its auxiliary files."""

import subprocess
import sys
from pathlib import Path


ARTICLE_DIR = Path(__file__).resolve().parent.parent
AUXILIARY_SUFFIXES = (
  ".aux", ".bbl", ".bcf", ".blg", ".fdb_latexmk", ".fls", ".lof",
  ".log", ".lot", ".nav", ".out", ".run.xml", ".snm", ".sum",
  ".synctex.gz", ".toc", ".vrb", ".wcdetail", ".xwm",
  "-words.sum", "-chars.sum",
)


def main() -> int:
  latex_command = [
    "pdflatex", "-interaction=nonstopmode", "-halt-on-error",
    "-file-line-error", "main.tex",
  ]

  try:
    for command in (latex_command, ["bibtex", "main"], latex_command, latex_command):
      subprocess.run(command, cwd=ARTICLE_DIR, check=True)
  except (OSError, subprocess.CalledProcessError) as error:
    print(f"Compilation failed: {error}", file=sys.stderr)
    return 1
  finally:
    for suffix in AUXILIARY_SUFFIXES:
      (ARTICLE_DIR / f"main{suffix}").unlink(missing_ok=True)

  print(f"Compilation completed: {ARTICLE_DIR / 'main.pdf'}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
