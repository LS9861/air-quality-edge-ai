import sys

try:
    from pypdf import PdfReader
except ImportError:
    print("pypdf not installed")
    raise SystemExit(1)

path = sys.argv[1] if len(sys.argv) > 1 else "docs/PROJECT_MANUAL.pdf"
r = PdfReader(path)
print("pages:", len(r.pages))
for i, pg in enumerate(r.pages, 1):
    txt = [l for l in (pg.extract_text() or "").splitlines() if l.strip()]
    # First lines are the running header/footer; find the first real content.
    body = [l for l in txt
            if "Project Manual" not in l and not l.startswith("Page ")]
    head = body[1][:78] if len(body) > 1 else (body[0][:78] if body else "(blank)")
    print(f"  p{i:>2}: {head}")
