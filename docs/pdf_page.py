import sys

from pypdf import PdfReader

path = sys.argv[1] if len(sys.argv) > 1 else "docs/PROJECT_MANUAL.pdf"
pages = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1]
r = PdfReader(path)
for n in pages:
    print("=" * 70)
    print("PAGE", n)
    print("=" * 70)
    print(r.pages[n - 1].extract_text())
