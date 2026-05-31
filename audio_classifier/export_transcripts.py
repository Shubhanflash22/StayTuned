"""
Transcript PDF Exporter
=======================

Standalone utility — run this on its own, separate from the main pipeline.
It reads the Whisper transcript JSON files produced by audioconverter.py
and turns each one into a clean, readable PDF (and a plain .txt file).

What it produces, per lecture:
  - a PDF with the full transcript, broken into readable timestamped segments
  - a plain-text .txt version (easier to search / copy from)

Output goes into:  audio_transcripts/_readable/<INITIALS>/

Setup (one time):
  pip install reportlab

Run:
  python export_transcripts.py
"""

import os
import json
import glob
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
)


# ─────────────────────────────────────────────────────────────────
# CONFIG  — must match audioconverter.py
# ─────────────────────────────────────────────────────────────────

TRANSCRIPT_DIR = "D:/ECE228/Project/audio_transcripts"
OUTPUT_DIR     = "D:/ECE228/Project/audio_transcripts/_readable"

# Group consecutive Whisper segments into a single readable paragraph
# until this many seconds of speech have accumulated. Larger = fewer,
# longer paragraphs. Smaller = more, shorter timestamped blocks.
PARAGRAPH_GROUP_SEC = 30

SUFFIX_GENERATED = "_Generated"


# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────

def fmt_timestamp(seconds: float) -> str:
    """Turn 1923.4 seconds into 'HH:MM:SS'."""
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def group_segments(segments, group_sec=PARAGRAPH_GROUP_SEC):
    """Merge Whisper's many short segments into fewer readable blocks.

    Returns a list of dicts: {start, end, text}.
    Each block accumulates segment text until ~group_sec of audio has passed.
    """
    blocks = []
    cur_text = []
    cur_start = None
    cur_end = None

    for seg in segments:
        seg_start = seg.get("start", 0.0)
        seg_end = seg.get("end", seg_start)
        seg_text = (seg.get("text") or "").strip()
        if not seg_text:
            continue

        if cur_start is None:
            cur_start = seg_start

        cur_text.append(seg_text)
        cur_end = seg_end

        if cur_end - cur_start >= group_sec:
            blocks.append({
                "start": cur_start,
                "end": cur_end,
                "text": " ".join(cur_text),
            })
            cur_text = []
            cur_start = None
            cur_end = None

    # Flush any remaining text
    if cur_text:
        blocks.append({
            "start": cur_start if cur_start is not None else 0.0,
            "end": cur_end if cur_end is not None else 0.0,
            "text": " ".join(cur_text),
        })

    return blocks


def escape_xml(text: str) -> str:
    """reportlab Paragraph interprets XML — escape special characters."""
    return (text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;"))


# ─────────────────────────────────────────────────────────────────
# PDF GENERATION
# ─────────────────────────────────────────────────────────────────

def build_pdf(lecture_stem, initials, transcript_data, out_pdf_path):
    """Render one transcript JSON into a clean, readable PDF."""
    doc = SimpleDocTemplate(
        out_pdf_path,
        pagesize=letter,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        leftMargin=1.0 * inch,
        rightMargin=1.0 * inch,
        title=f"{lecture_stem} — Transcript",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleStyle", parent=styles["Title"],
        fontName="Helvetica-Bold", fontSize=18,
        textColor=HexColor("#1A237E"), spaceAfter=4, alignment=TA_CENTER,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleStyle", parent=styles["Normal"],
        fontName="Helvetica", fontSize=10,
        textColor=HexColor("#666666"), spaceAfter=2, alignment=TA_CENTER,
    )
    timestamp_style = ParagraphStyle(
        "TimestampStyle", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=9,
        textColor=HexColor("#0288D1"), spaceBefore=12, spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "BodyStyle", parent=styles["Normal"],
        fontName="Helvetica", fontSize=11, leading=16,
        textColor=HexColor("#222222"), alignment=TA_LEFT, spaceAfter=4,
    )

    story = []

    # --- Title block ---
    story.append(Paragraph(f"Lecture Transcript", title_style))
    story.append(Paragraph(escape_xml(lecture_stem), subtitle_style))

    full_text = transcript_data.get("text", "").strip()
    word_count = len(full_text.split())
    segments = transcript_data.get("segments", [])
    duration = segments[-1].get("end", 0) if segments else 0

    story.append(Paragraph(
        f"Speaker code: {initials}  |  {word_count:,} words  |  "
        f"Duration: {fmt_timestamp(duration)}  |  Generated by OpenAI Whisper",
        subtitle_style
    ))

    # Divider line via a thin table
    divider = Table([[""]], colWidths=[6.5 * inch], rowHeights=[2])
    divider.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 1, HexColor("#0288D1")),
    ]))
    story.append(Spacer(1, 6))
    story.append(divider)
    story.append(Spacer(1, 6))

    # --- Body: grouped, timestamped paragraphs ---
    if segments:
        blocks = group_segments(segments)
        for blk in blocks:
            ts = f"[ {fmt_timestamp(blk['start'])} – {fmt_timestamp(blk['end'])} ]"
            story.append(Paragraph(ts, timestamp_style))
            story.append(Paragraph(escape_xml(blk["text"]), body_style))
    else:
        # No segments — just dump the full text
        story.append(Paragraph(escape_xml(full_text), body_style))

    doc.build(story)


def write_txt(lecture_stem, initials, transcript_data, out_txt_path):
    """Write a plain-text version of the transcript."""
    full_text = transcript_data.get("text", "").strip()
    segments = transcript_data.get("segments", [])
    duration = segments[-1].get("end", 0) if segments else 0
    word_count = len(full_text.split())

    lines = []
    lines.append("=" * 70)
    lines.append(f"LECTURE TRANSCRIPT: {lecture_stem}")
    lines.append(f"Speaker code: {initials}  |  {word_count} words  |  "
                 f"Duration: {fmt_timestamp(duration)}")
    lines.append("Generated by OpenAI Whisper")
    lines.append("=" * 70)
    lines.append("")

    if segments:
        for blk in group_segments(segments):
            ts = f"[{fmt_timestamp(blk['start'])} - {fmt_timestamp(blk['end'])}]"
            lines.append(ts)
            lines.append(blk["text"])
            lines.append("")
    else:
        lines.append(full_text)

    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 64)
    print("Transcript PDF Exporter")
    print("=" * 64)

    if not os.path.exists(TRANSCRIPT_DIR):
        print(f"[!] Transcript folder not found: {TRANSCRIPT_DIR}")
        print(f"    Run audioconverter.py first to generate transcripts.")
        return

    # Find all transcript JSON files in <INITIALS>_Generated subfolders
    jobs = []  # (json_path, initials)
    for entry in sorted(os.listdir(TRANSCRIPT_DIR)):
        full = os.path.join(TRANSCRIPT_DIR, entry)
        if not os.path.isdir(full):
            continue
        if entry == "_readable":          # don't recurse into our own output
            continue
        if entry.endswith(SUFFIX_GENERATED):
            initials = entry[:-len(SUFFIX_GENERATED)]
        else:
            initials = entry
        for jp in sorted(glob.glob(os.path.join(full, "*.json"))):
            jobs.append((jp, initials))

    if not jobs:
        print(f"[!] No transcript JSON files found under {TRANSCRIPT_DIR}/*_Generated/")
        return

    print(f"Found {len(jobs)} transcript(s) to export.\n")

    made = 0
    for json_path, initials in jobs:
        stem = Path(json_path).stem

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"  [!] Could not read {stem}.json: {e}")
            continue

        out_dir = os.path.join(OUTPUT_DIR, initials)
        os.makedirs(out_dir, exist_ok=True)

        out_pdf = os.path.join(out_dir, f"{stem}_transcript.pdf")
        out_txt = os.path.join(out_dir, f"{stem}_transcript.txt")

        try:
            build_pdf(stem, initials, data, out_pdf)
            write_txt(stem, initials, data, out_txt)
            wc = len(data.get("text", "").split())
            print(f"  [done] {initials}/{stem}  ({wc:,} words)")
            print(f"         PDF: {out_pdf}")
            print(f"         TXT: {out_txt}")
            made += 1
        except Exception as e:
            print(f"  [!] Failed to export {stem}: {e}")

    print(f"\n{'=' * 64}")
    print(f"Done — exported {made} transcript(s).")
    print(f"Output folder: {OUTPUT_DIR}/")
    print(f"{'=' * 64}")


if __name__ == "__main__":
    main()