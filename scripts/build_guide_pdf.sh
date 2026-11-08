#!/usr/bin/env bash
# Rebuild IMPLEMENTATION_GUIDE.pdf from IMPLEMENTATION_GUIDE.md.
#
#   scripts/build_guide_pdf.sh
#
# Markdown -> styled HTML (python-markdown, already in the dhav env) -> PDF via
# headless Google Chrome. No other tools needed.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-/home/robotics/miniconda3/envs/dhav/bin/python}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
"$PY" - IMPLEMENTATION_GUIDE.md "$TMP/guide.html" <<'PYEOF'
import markdown, sys, pathlib
body = markdown.markdown(pathlib.Path(sys.argv[1]).read_text(), extensions=["tables", "fenced_code", "sane_lists"])
css = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif; font-size: 10.5pt; line-height: 1.5; color: #1a1a1a; }
h1 { font-size: 22pt; color: #0b3d6b; border-bottom: 3px solid #0b3d6b; padding-bottom: 6px; margin-top: 0; }
h2 { font-size: 15pt; color: #0b3d6b; border-bottom: 1px solid #c9d6e3; padding-bottom: 3px; margin-top: 26px; page-break-before: always; }
h2:first-of-type { page-break-before: avoid; }
h3 { font-size: 12pt; color: #24527a; margin-top: 18px; }
table { border-collapse: collapse; width: 100%; margin: 10px 0 14px 0; font-size: 9.2pt; }
tr { page-break-inside: avoid; }
th { background: #e8eef5; color: #0b3d6b; text-align: left; }
th, td { border: 1px solid #c9d6e3; padding: 5px 7px; vertical-align: top; }
tr:nth-child(even) td { background: #f7f9fb; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.8pt; background: #f1f3f5; padding: 1px 3px; border-radius: 3px; }
pre { background: #f1f3f5; border-left: 3px solid #0b3d6b; padding: 8px 10px; white-space: pre-wrap; word-break: break-all; font-size: 8.5pt; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
hr { border: none; border-top: 1px solid #c9d6e3; margin: 18px 0; }
strong { color: #10263d; }
"""
pathlib.Path(sys.argv[2]).write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>DHAV-Hy Implementation Guide</title><style>{css}</style></head><body>{body}</body></html>")
PYEOF
google-chrome --headless=new --disable-gpu --no-sandbox --no-pdf-header-footer \
  --print-to-pdf="$REPO/IMPLEMENTATION_GUIDE.pdf" "$TMP/guide.html" 2>/dev/null
echo "[pdf] wrote IMPLEMENTATION_GUIDE.pdf ($(pdfinfo IMPLEMENTATION_GUIDE.pdf 2>/dev/null | awk '/Pages/{print $2}') pages)"
