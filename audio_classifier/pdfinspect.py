"""
PDF extraction inspector — shows exactly what text comes out of a PDF
and whether the word ORDER looks sane.
    python pdf_inspect.py
"""
import os, re
from pathlib import Path

GROUND_TRUTH_DIR = "D:/ECE228/Project/transcript_ground_truth"

def extract_pdfplumber(path):
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        # Default extraction
        default = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
        # Layout-aware extraction (better for multi-column)
        layout = "\n".join((pg.extract_text(layout=True) or "") for pg in pdf.pages)
        n_pages = len(pdf.pages)
    return default, layout, n_pages

def extract_pymupdf(path):
    try:
        import fitz
    except ImportError:
        return None
    doc = fitz.open(path)
    # 'text' mode = reading order; 'blocks' preserves layout
    text = "\n".join(page.get_text("text") for page in doc)
    return text

# Find Winston PDFs specifically
pdfs = []
for root, _, files in os.walk(GROUND_TRUTH_DIR):
    for f in files:
        if f.lower().endswith(".pdf"):
            pdfs.append(os.path.join(root, f))

print("=" * 70)
print("PDF EXTRACTION INSPECTOR")
print("=" * 70)

for pdf_path in pdfs:
    name = Path(pdf_path).name
    print(f"\n{'='*70}\nFILE: {name}\n{'='*70}")

    try:
        default, layout, n_pages = extract_pdfplumber(pdf_path)
        print(f"  Pages: {n_pages}")
        print(f"  pdfplumber default : {len(default.split())} words")
        print(f"  pdfplumber layout  : {len(layout.split())} words")

        print(f"\n  --- pdfplumber DEFAULT, first 60 words ---")
        print("  " + " ".join(default.split()[:60]))

        print(f"\n  --- pdfplumber DEFAULT, words 500-560 (mid-document) ---")
        words = default.split()
        if len(words) > 560:
            print("  " + " ".join(words[500:560]))
    except ImportError:
        print("  [!] pdfplumber not installed")
    except Exception as e:
        print(f"  [!] pdfplumber error: {e}")

    pm = extract_pymupdf(pdf_path)
    if pm is not None:
        print(f"\n  PyMuPDF: {len(pm.split())} words")
        print(f"  --- PyMuPDF, first 60 words ---")
        print("  " + " ".join(pm.split()[:60]))
    else:
        print(f"\n  PyMuPDF not installed (pip install pymupdf) — recommended to compare")

print("\n" + "=" * 70)
print("WHAT TO LOOK FOR:")
print("  - Does the first 60 words read as fluent, in-order English?")
print("  - Or does it jump around / repeat / look scrambled?")
print("  - If scrambled: the PDF has a multi-column or complex layout.")
print("  Paste this whole output back.")
print("=" * 70)