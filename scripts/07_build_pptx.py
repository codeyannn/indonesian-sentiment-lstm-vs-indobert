"""Stage P7: Build modern academic PowerPoint presentation from reports/materi_presentasi.md."""

# Import standard libraries for path handling and image aspect-ratio inspection
from pathlib import Path
from PIL import Image

# Import python-pptx classes for 16:9 presentation, shapes, tables, and typography
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Resolve project directories relative to this script
TUGAS3_DIR = Path(__file__).resolve().parents[1]
FIGURES_DIR = TUGAS3_DIR / "results" / "figures"
OUTPUT_PPTX = TUGAS3_DIR / "reports" / "presentasi_tugas3_nlp.pptx"

# Define consistent modern academic color palette (Navy, White, Cyan, Teal, Royal Blue)
NAVY = RGBColor(15, 23, 42)        # #0F172A - primary dark background & headers
DARK_BLUE = RGBColor(30, 58, 138)  # #1E3A8A - section badges & secondary headers
CYAN = RGBColor(6, 182, 212)       # #06B6D4 - primary accent highlight
CYAN_LIGHT = RGBColor(224, 247, 250)  # Soft cyan tint for callout boxes
TEAL = RGBColor(15, 118, 110)      # #0F766E - LSTM accent (matches figures)
TEAL_LIGHT = RGBColor(240, 253, 250)  # Soft teal tint for LSTM cards
BLUE = RGBColor(29, 78, 216)       # #1D4ED8 - IndoBERT accent (matches figures)
BLUE_LIGHT = RGBColor(239, 246, 255)  # Soft blue tint for IndoBERT cards
AMBER = RGBColor(217, 119, 6)      # #D97706 - warning / limitation accent
AMBER_LIGHT = RGBColor(255, 251, 235) # Soft amber tint
WHITE = RGBColor(255, 255, 255)
BG_LIGHT = RGBColor(248, 250, 252) # #F8FAFC - clean slide background
TEXT_DARK = RGBColor(30, 41, 59)   # #1E293B - main body text
TEXT_MUTED = RGBColor(71, 85, 105) # #475569 - secondary / footer text
BORDER = RGBColor(203, 213, 225)   # #CBD5E1 - subtle card & table borders
ROW_ALT = RGBColor(241, 245, 249)  # #F1F5F9 - zebra row background

FONT_MAIN = "Calibri"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def set_slide_bg(slide, color: RGBColor) -> None:
    """Apply a solid background color to a slide."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
    rounded: bool = False,
):
    """Add a rectangle or rounded rectangle shape with optional border."""
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded:
        # Keep corner radius subtle and modern
        shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: int = 12,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = TEXT_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    """Add a word-wrapped textbox with consistent typography."""
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.name = FONT_MAIN
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_bullets(
    tf,
    items: list[tuple[str, str]],
    font_size: int = 12,
    space_after: int = 5,
    text_color: RGBColor = TEXT_DARK,
    lead_color: RGBColor = NAVY,
) -> None:
    """Populate a text frame with bold-lead bullet points."""
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if lead:
            r1 = p.add_run()
            r1.text = f"• {lead} "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        if body:
            r2 = p.add_run()
            r2.text = body if lead else f"• {body}"
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = text_color


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    items: list[tuple[str, str]],
    accent_color: RGBColor = DARK_BLUE,
    bg_color: RGBColor = WHITE,
    font_size: int = 11,
    title_size: int = 13,
    space_after: int = 4,
):
    """Create a bordered content card with a top accent bar and bullet list."""
    add_rect(slide, left, top, width, height, bg_color, line_color=BORDER, line_pt=1.0, rounded=True)
    add_rect(slide, left, top, width, 0.07, accent_color)
    tb = add_textbox(slide, left + 0.12, top + 0.12, width - 0.24, 0.34, title, font_size=title_size, bold=True, color=accent_color)
    body_tb = add_textbox(slide, left + 0.12, top + 0.44, width - 0.24, height - 0.52)
    add_bullets(body_tb.text_frame, items, font_size=font_size, space_after=space_after)
    return tb


def add_header_footer(
    slide,
    slide_num: int,
    section_tag: str,
    title: str,
    dark: bool = False,
) -> None:
    """Apply consistent header bar, title, and footer across content slides."""
    set_slide_bg(slide, NAVY if dark else BG_LIGHT)
    # Top cyan accent strip
    add_rect(slide, 0.0, 0.0, 13.333, 0.07, CYAN)
    # Section badge pill
    badge_bg = DARK_BLUE if not dark else RGBColor(30, 41, 59)
    badge = add_rect(slide, 0.55, 0.22, 2.35, 0.28, badge_bg, line_color=CYAN if dark else None, rounded=True)
    add_textbox(
        slide, 0.55, 0.22, 2.35, 0.28, section_tag.upper(),
        font_size=9, bold=True, color=CYAN if dark else WHITE,
        align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    # Main slide title
    add_textbox(
        slide, 3.05, 0.16, 9.75, 0.45, title,
        font_size=21, bold=True, color=WHITE if dark else NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    # Subtle divider line below header
    add_rect(slide, 0.55, 0.72, 12.23, 0.02, RGBColor(51, 65, 85) if dark else BORDER)
    # Consistent footer
    add_textbox(
        slide, 0.55, 7.12, 9.5, 0.28,
        "Tugas 3 NLP (Semester 5) — Eksplorasi & Perbandingan LSTM vs IndoBERT | Muhammad Maulana Adrian",
        font_size=9, color=RGBColor(148, 163, 184) if dark else TEXT_MUTED,
    )
    add_textbox(
        slide, 11.4, 7.12, 1.38, 0.28, f"Slide {slide_num} / 17",
        font_size=9, bold=True, color=CYAN if dark else DARK_BLUE, align=PP_ALIGN.RIGHT,
    )


def add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    font_size: int = 10,
    highlight_rows: dict[int, RGBColor] | None = None,
    right_align_cols: set[int] | None = None,
):
    """Add a cleanly styled academic table with navy header and optional highlighted rows."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = table_shape.table
    for c_idx, cw in enumerate(col_widths):
        table.columns[c_idx].width = Inches(cw)

    # Style header row
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if (right_align_cols and c_idx in right_align_cols) else PP_ALIGN.LEFT
        run = p.add_run()
        run.text = h_text
        run.font.name = FONT_MAIN
        run.font.size = Pt(font_size)
        run.font.bold = True
        run.font.color.rgb = WHITE

    # Style data rows
    for r_idx, row_vals in enumerate(rows):
        is_hl = highlight_rows is not None and r_idx in highlight_rows
        row_bg = highlight_rows[r_idx] if is_hl else (WHITE if r_idx % 2 == 0 else ROW_ALT)
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (right_align_cols and c_idx in right_align_cols) else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = val
            run.font.name = FONT_MAIN
            run.font.size = Pt(font_size)
            run.font.bold = is_hl or (c_idx == 0)
            run.font.color.rgb = NAVY if is_hl else TEXT_DARK
    return table_shape


def add_fitted_image(
    slide,
    img_filename: str,
    left: float,
    top: float,
    max_width: float,
    max_height: float,
    center_in_box: bool = True,
):
    """Embed an image preserving its exact aspect ratio inside a bounding box."""
    img_path = FIGURES_DIR / img_filename
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_width / max_height
    if ratio > box_ratio:
        draw_w = max_width
        draw_h = max_width / ratio
    else:
        draw_h = max_height
        draw_w = max_height * ratio

    draw_left = left + (max_width - draw_w) / 2 if center_in_box else left
    draw_top = top + (max_height - draw_h) / 2 if center_in_box else top

    # Add subtle white card frame behind figure for visual polish
    add_rect(slide, draw_left - 0.05, draw_top - 0.04, draw_w + 0.10, draw_h + 0.08, WHITE, line_color=BORDER, line_pt=0.75)
    return slide.shapes.add_picture(
        str(img_path), Inches(draw_left), Inches(draw_top), width=Inches(draw_w), height=Inches(draw_h)
    )


def set_notes(slide, text: str) -> None:
    """Attach speaker notes to a slide."""
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text


def build_presentation() -> None:
    """Construct all 17 slides and save to reports/presentasi_tugas3_nlp.pptx."""
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Judul dan Identitas Tugas
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, NAVY)
    add_rect(s1, 0.0, 0.0, 0.18, 7.5, CYAN)
    add_rect(s1, 0.85, 0.80, 3.2, 0.36, DARK_BLUE, line_color=CYAN, rounded=True)
    add_textbox(
        s1, 0.85, 0.80, 3.2, 0.36, "TUGAS 3 NATURAL LANGUAGE PROCESSING",
        font_size=10, bold=True, color=CYAN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        s1, 0.85, 1.32, 11.4, 1.78,
        "Eksplorasi dan Perbandingan LSTM vs IndoBERT (Transformer)\nuntuk Klasifikasi Sentimen Teks Bahasa Indonesia",
        font_size=28, bold=True, color=WHITE,
    )
    add_rect(s1, 0.85, 3.24, 2.4, 0.06, CYAN)
    add_textbox(
        s1, 0.85, 3.46, 10.8, 0.85,
        "Membedah perilaku konvergensi, sensitivitas hyperparameter, ketahanan low-resource (O1),\n"
        "dan trade-off biaya komputasi pada GPU RTX 2050 (4 GB VRAM, BF16).",
        font_size=15, color=RGBColor(203, 213, 225),
    )
    # Three highlight pills on cover
    pills = [
        ("Dataset Terisolasi", "11.324 Ulasan Indonesia\nZero Exact Leakage"),
        ("Eksperimen OFAT", "55 Run Terkontrol (P2–P4)\n3 Random Seed (42, 100, 2026)"),
        ("Evaluasi & Uji Statistik", "Paired Bootstrap CI & McNemar\nBenchmark Inferensi GPU vs CPU"),
    ]
    for idx, (ptitle, pbody) in enumerate(pills):
        px = 0.85 + idx * 3.95
        add_rect(s1, px, 4.55, 3.65, 1.15, RGBColor(30, 41, 59), line_color=CYAN, line_pt=1.0, rounded=True)
        add_textbox(s1, px + 0.15, 4.65, 3.35, 0.3, ptitle, font_size=12, bold=True, color=CYAN)
        add_textbox(s1, px + 0.15, 4.98, 3.35, 0.62, pbody, font_size=11, color=WHITE)

    add_textbox(
        s1, 0.85, 6.25, 11.4, 0.65,
        "Muhammad Maulana Adrian  |  Program Studi Ilmu Komputer — Semester 5",
        font_size=13, bold=True, color=WHITE,
    )
    set_notes(
        s1,
        "Buka presentasi dengan menegaskan bahwa eksperimen Tugas 3 ini tidak sekadar mengejar angka akurasi tertinggi. "
        "Fokus utamanya adalah membedah perilaku konvergensi, sensitivitas hyperparameter, efektivitas transfer learning "
        "pada data terbatas, serta trade-off biaya komputasi antara model sekuensial yang dilatih dari nol (LSTM) dan "
        "pretrained transformer (IndoBERT) di perangkat keras konsumen RTX 2050 4 GB VRAM."
    )

    # =========================================================================
    # SLIDE 2: Latar Belakang
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header_footer(s2, 2, "Latar Belakang", "Dari SimpleRNN (Tugas 2) Menuju Dua Paradigma Modern NLP")

    add_card(
        s2, 0.55, 0.92, 12.23, 1.38,
        "Konteks Masalah: Keterbatasan SimpleRNN pada Tugas 2",
        [
            ("Vanishing Gradient BPTT:", "SimpleRNN murni kesulitan mempertahankan informasi konteks jangka panjang karena gradien menyusut saat Backpropagation Through Time."),
            ("Kebutuhan Perbandingan Adil:", "Kita membandingkan dua arsitektur utama industri—LSTM yang ringan & dilatih dari awal vs IndoBERT yang kaya representasi pretrained."),
        ],
        accent_color=AMBER, bg_color=AMBER_LIGHT, font_size=12, space_after=4,
    )
    add_card(
        s2, 0.55, 2.52, 5.95, 3.45,
        "Paradigma 1: LSTM (Long Short-Term Memory)",
        [
            ("Jalur Memori Aditif:", "Menambah cell state (Ct) dengan Forget, Input, dan Output Gate untuk mengatasi short-term memory."),
            ("Pemrosesan Sekuensial O(T):", "Token tetap diproses satu per satu dari kiri ke kanan secara berurutan."),
            ("Belajar dari Nol (From Scratch):", "Seluruh bobot embedding kata dan gerbang hanya belajar dari 7.926 ulasan latih."),
            ("Kelebihan Praktis:", "Ukuran model sangat ringan (~831 ribu parameter) dan latensi CPU sangat cepat."),
        ],
        accent_color=TEAL, bg_color=WHITE, font_size=12, space_after=7,
    )
    add_card(
        s2, 6.83, 2.52, 5.95, 3.45,
        "Paradigma 2: IndoBERT (Transformer Encoder)",
        [
            ("Bidirectional Self-Attention O(L²):", "Setiap token langsung berinteraksi paralel dengan seluruh token kiri & kanan dalam satu langkah."),
            ("Pretrained Indo4B (~4 Miliar Kata):", "Sudah memahami tata bahasa, idiom, slang, dan relasi negasi bahasa Indonesia sebelum fine-tuning."),
            ("Tokenisasi Subword WordPiece:", "Memecah kata berimbuhan/slang menjadi subword bermakna sehingga meminimalkan out-of-vocabulary."),
            ("Trade-Off Utama:", "Membutuhkan 124,4 juta parameter, memori VRAM jauh lebih besar, dan komputasi lebih berat."),
        ],
        accent_color=BLUE, bg_color=WHITE, font_size=12, space_after=7,
    )
    add_rect(s2, 0.55, 6.18, 12.23, 0.72, CYAN_LIGHT, line_color=CYAN, rounded=True)
    add_textbox(
        s2, 0.72, 6.24, 11.9, 0.60,
        "Inti Perbandingan: Mengadu representasi lokal yang dipelajari dari nol (LSTM) melawan pengetahuan bahasa berskala korpus besar (IndoBERT).",
        font_size=12, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
    )
    set_notes(
        s2,
        "Hubungkan langsung dengan temuan Tugas 2 sebelumnya: SimpleRNN tidak mampu menjaga memori pada kalimat panjang. "
        "Di Tugas 3 kita naik tingkat membandingkan dua pendekatan yang paling sering dipertimbangkan di industri: LSTM yang "
        "memproses token secara sekuensial dan belajar dari nol, melawan IndoBERT yang sudah melalui pretraining pada korpus "
        "Indo4B sekitar 4 miliar kata dan memproses seluruh token secara paralel dengan self-attention."
    )

    # =========================================================================
    # SLIDE 3: Rumusan Masalah dan Tujuan Eksperimen
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header_footer(s3, 3, "Rumusan Masalah", "5 Pertanyaan Eksplorasi Utama & Protokol Pengujian")

    questions = [
        ("1. Epoch & Konvergensi", "Kapan LSTM dan IndoBERT mencapai konvergensi terbaik dan pada titik mana mulai mengalami overfitting?", DARK_BLUE),
        ("2. Strategi Learning Rate", "Mengapa learning rate optimal LSTM (1e-2) berbeda hingga 500× lipat dibanding fine-tuning IndoBERT (1e-5–2e-5)?", TEAL),
        ("3. Sensitivitas Hyperparameter", "Bagaimana pengaruh batch size, dropout, dimensi tersembunyi, weight decay, dan pemotongan sekuens (truncation)?", BLUE),
        ("4. Performa vs Biaya (O1 & O3)", "Sejauh mana IndoBERT unggul saat data minim (2.000 sampel) dan kapan LSTM tetap lebih rasional di deployment?", DARK_BLUE),
        ("5. Analisis Negasi & Kesalahan", "Bagaimana perilaku keduanya menangani kalimat negasi, di mana batas kemampuan IndoBERT, serta apakah ada label noise?", AMBER),
    ]
    coords = [
        (0.55, 0.95, 5.95, 1.55),
        (6.83, 0.95, 5.95, 1.55),
        (0.55, 2.70, 5.95, 1.55),
        (6.83, 2.70, 5.95, 1.55),
        (0.55, 4.45, 12.23, 1.35),
    ]
    for (qtitle, qbody, qcol), (qx, qy, qw, qh) in zip(questions, coords):
        add_rect(s3, qx, qy, qw, qh, WHITE, line_color=BORDER, rounded=True)
        add_rect(s3, qx, qy, 0.10, qh, qcol)
        add_textbox(s3, qx + 0.22, qy + 0.14, qw - 0.36, 0.35, qtitle, font_size=14, bold=True, color=qcol)
        add_textbox(s3, qx + 0.22, qy + 0.52, qw - 0.36, qh - 0.64, qbody, font_size=12, color=TEXT_DARK)

    add_rect(s3, 0.55, 6.02, 12.23, 0.88, NAVY, rounded=True)
    add_textbox(
        s3, 0.75, 6.10, 11.83, 0.72,
        "Metodologi Pengendalian: Eksperimen terkontrol One-Factor-at-a-Time (OFAT) pada 3 random seed (42, 100, 2026) "
        "dengan uji signifikansi berpasangan (Paired Bootstrap 95% CI & Uji McNemar) pada test set terisolasi.",
        font_size=12, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE,
    )
    set_notes(
        s3,
        "Sampaikan kepada audiens bahwa kelima pertanyaan ini dijawab melalui eksperimen terkontrol One-Factor-at-a-Time (OFAT). "
        "Setiap variasi hanya mengubah satu hyperparameter terhadap baseline agar penyebab perubahan performa dapat diisolasi secara jelas. "
        "Seluruh eksperimen inti direplikasi pada 3 random seed (42, 100, 2026) untuk mengukur stabilitas hasil."
    )

    # =========================================================================
    # SLIDE 4: Dataset dan Karakteristik Data
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header_footer(s4, 4, "Dataset & EDA", "Karakteristik Dataset Indonesian_sentiment & Pemilihan Metrik Utama")

    add_card(
        s4, 0.55, 0.90, 4.0, 2.05,
        "Split Resmi (11.324 Sampel)",
        [
            ("train.csv:", "7.926 sampel (64,71% Positif)."),
            ("dev.csv:", "1.132 sampel (63,87% Positif)."),
            ("test.csv:", "2.266 sampel (64,74% Positif)."),
            ("Kebersihan:", "0 missing, 0 exact overlap antar-split."),
        ],
        accent_color=DARK_BLUE, font_size=10, title_size=12, space_after=3,
    )
    add_card(
        s4, 4.70, 0.90, 4.0, 2.05,
        "Keputusan Terkait IndoSum",
        [
            ("Kondisi Lokal:", "Mirror dev.00.jsonl (750 baris) hanya memuat paragraph & summary."),
            ("Tanpa Label:", "Tidak memiliki kolom kategori/kelas."),
            ("Keputusan:", "Tidak dipaksakan membuat label buatan (tidak valid secara akademis)."),
        ],
        accent_color=AMBER, bg_color=AMBER_LIGHT, font_size=10, title_size=12, space_after=3,
    )
    add_card(
        s4, 8.85, 0.90, 3.93, 2.05,
        "Mengapa Macro F1 Utama?",
        [
            ("Imbalance ~65:35:", "Kelas positif mendominasi hampir dua pertiga data."),
            ("jebakan Accuracy:", "Majority baseline sudah meraih Acc 64,74%, namun Macro F1 hanya 39,30%."),
            ("Standar Evaluasi:", "Macro F1 menilai kedua kelas secara seimbang."),
        ],
        accent_color=TEAL, font_size=10, title_size=12, space_after=3,
    )
    add_fitted_image(s4, "01_dataset_and_truncation.png", 0.55, 3.08, 12.23, 3.85)
    set_notes(
        s4,
        "Jelaskan keputusan metodologis penting di awal proyek: dataset IndoSum dari Tugas 2 ternyata hanya memiliki teks "
        "paragraf dan ringkasan tanpa label kategori, sehingga membuat label buatan secara heuristik ditolak demi menjaga "
        "validitas ilmiah. Selain itu, karena Indonesian_sentiment memiliki ketimpangan kelas 65:35, prediktor naif kelas mayoritas "
        "sudah mendapat akurasi 64,74% di test set namun Macro F1-nya hanya 39,30%. Karena itu Macro F1 dijadikan metrik utama."
    )

    # =========================================================================
    # SLIDE 5: Tahapan Preprocessing dan Satuan Panjang Token
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header_footer(s5, 5, "Preprocessing", "Tiga Satuan Panjang Token & Dasar Pemilihan Batas max_len")

    add_table(
        s5, 0.55, 0.90, 12.23, 1.55,
        ["Satuan Panjang (train.csv)", "Mean", "Median", "P95", "Max", "Trunc. max_len=64", "Trunc. max_len=128"],
        [
            ["Kata Mentah (Whitespace)", "34,83", "31,0", "72", "110", "—", "—"],
            ["Token Regex LSTM ([^\\W_]+)", "30,95", "27,0", "64", "96", "4,05%", "0,00%"],
            ["Subword WordPiece IndoBERT", "39,73", "35,0", "80", "132", "18,50%", "0,01%"],
        ],
        col_widths=[3.63, 1.15, 1.15, 1.05, 1.05, 2.1, 2.1],
        font_size=10,
        right_align_cols={1, 2, 3, 4, 5, 6},
    )
    add_card(
        s5, 0.55, 2.58, 5.95, 1.48,
        "Pipeline Preprocessing LSTM",
        [
            ("Pelestarian Negasi:", "Stopwords tidak dihapus agar kata seperti 'tidak', 'kurang', 'belum' tetap utuh."),
            ("Vocab Train-Only:", "7.127 token (min_freq=2) dibangun murni dari train.csv untuk mencegah data leakage."),
        ],
        accent_color=TEAL, font_size=10, title_size=12, space_after=3,
    )
    add_card(
        s5, 6.83, 2.58, 5.95, 1.48,
        "Pipeline Preprocessing IndoBERT",
        [
            ("Subword & Token Khusus:", "WordPiece memecah kata slang/berimbuhan menjadi subword ## + [CLS] & [SEP]."),
            ("Dynamic Padding:", "Setiap batch di-padding dinamis mengikuti kalimat terpanjang di dalam batch."),
        ],
        accent_color=BLUE, font_size=10, title_size=12, space_after=3,
    )
    add_fitted_image(s5, "01_dataset_and_truncation.png", 1.25, 4.18, 10.8, 2.80)
    set_notes(
        s5,
        "Tekankan alasan metodologis di balik perbedaan batas max_len antara kedua baseline. Pada max_len=64, token regex LSTM "
        "hanya memotong 4,05% data latih (P95 = 64 token). Sebaliknya, IndoBERT WordPiece memecah kata berimbuhan dan slang "
        "sehingga panjang rata-ratanya melonjak menjadi 39,73 subword dan memotong 18,50% sampel pada max_len=64. Oleh karena itu, "
        "baseline LSTM memakai max_len=64 dan IndoBERT memakai max_len=128 (hanya 0,01% truncation)."
    )

    # =========================================================================
    # SLIDE 6: Arsitektur LSTM untuk Klasifikasi Teks
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header_footer(s6, 6, "Arsitektur LSTM", "LSTMClassifier (830.718 Parameter pada Baseline L0)")

    # Visual pipeline diagram
    stages_lstm = [
        ("Input Teks", "Regex Tokens\nmax_len = 64", RGBColor(51, 65, 85)),
        ("Embedding", "nn.Embedding\n(7.127 × 100)\npadding_idx=0", TEAL),
        ("Dropout #1", "Eksplisit\np = 0.3", DARK_BLUE),
        ("LSTM Layer", "1-Layer Unidir\nhidden = 128\npack_padded", TEAL),
        ("Dropout #2", "Eksplisit\np = 0.3", DARK_BLUE),
        ("Linear Head", "128 → 2 Kelas\nCrossEntropy", NAVY),
    ]
    for idx, (st_title, st_sub, st_col) in enumerate(stages_lstm):
        sx = 0.55 + idx * 2.08
        add_rect(s6, sx, 1.15, 1.82, 1.50, st_col, rounded=True)
        add_textbox(s6, sx + 0.06, 1.25, 1.70, 0.35, st_title, font_size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s6, sx + 0.06, 1.65, 1.70, 0.90, st_sub, font_size=10, color=RGBColor(226, 232, 240), align=PP_ALIGN.CENTER)
        if idx < len(stages_lstm) - 1:
            add_textbox(s6, sx + 1.82, 1.68, 0.26, 0.40, "→", font_size=16, bold=True, color=CYAN, align=PP_ALIGN.CENTER)

    add_card(
        s6, 0.55, 3.05, 3.88, 3.55,
        "1. Mengapa Dropout Eksplisit?",
        [
            ("Batasan PyTorch:", "Argumen dropout= bawaan nn.LSTM tidak aktif pada model 1-layer (hanya bekerja antar-layer jika num_layers >= 2)."),
            ("Solusi Valid:", "Menempatkan dua nn.Dropout eksplisit setelah Embedding dan sebelum Linear Head agar eksperimen L-DO1/L-DO2 valid."),
        ],
        accent_color=TEAL, font_size=11, space_after=6,
    )
    add_card(
        s6, 4.72, 3.05, 3.88, 3.55,
        "2. pack_padded_sequence",
        [
            ("Masalah Padding:", "Tanpa packing, token <pad> di akhir kalimat pendek tetap memproses gerbang LSTM dan mengotori hidden state terakhir."),
            ("Solusi Bersih:", "pack_padded_sequence menghentikan pembaruan Ct dan ht tepat pada panjang asli setiap kalimat."),
        ],
        accent_color=DARK_BLUE, font_size=11, space_after=6,
    )
    add_card(
        s6, 8.90, 3.05, 3.88, 3.55,
        "3. Stabilitas & Kapasitas",
        [
            ("Rincian 830.718 Param:", "712.700 di Embedding (85,8%), 117.760 di LSTM, dan hanya 258 di Linear Head."),
            ("Gradient Clipping:", "Seluruh run memakai clip_grad_norm_(max_norm=1.0) untuk mencegah exploding gradient pada LR tinggi (1e-2)."),
        ],
        accent_color=BLUE, font_size=11, space_after=6,
    )
    set_notes(
        s6,
        "Jelaskan tiga keputusan desain penting pada LSTMClassifier. Pertama, parameter dropout internal nn.LSTM PyTorch tidak "
        "berfungsi jika num_layers=1, sehingga kita menempatkan dua layer nn.Dropout eksplisit di luar sel LSTM. Kedua, "
        "pack_padded_sequence memastikan token <pad> tidak pernah memperbarui cell state maupun hidden state. Ketiga, 85,8% "
        "parameter LSTM berada di matriks Embedding yang harus belajar representasi kata dari nol."
    )

    # =========================================================================
    # SLIDE 7: Arsitektur IndoBERT (Transformer)
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header_footer(s7, 7, "Arsitektur IndoBERT", "indobenchmark/indobert-base-p1 (124.442.882 Parameter)")

    stages_bert = [
        ("WordPiece Input", "[CLS] + Subword + [SEP]\nmax_len = 128\nDynamic Padding", RGBColor(51, 65, 85)),
        ("12× Transformer Encoder", "12 Attention Heads | Hidden 768\nBidirectional Self-Attention O(L²)\nPretrained Indo4B (~4B Kata)", BLUE),
        ("[CLS] Vector", "Representasi Kontekstual\nKalimat (dim = 768)", DARK_BLUE),
        ("Classification Head", "Linear (768 → 2)\n1.538 Param Baru", NAVY),
    ]
    bert_widths = [2.65, 4.35, 2.45, 2.15]
    bx = 0.55
    for idx, ((bt, bs, bc), bw) in enumerate(zip(stages_bert, bert_widths)):
        add_rect(s7, bx, 1.15, bw, 1.55, bc, rounded=True)
        add_textbox(s7, bx + 0.08, 1.25, bw - 0.16, 0.35, bt, font_size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s7, bx + 0.08, 1.65, bw - 0.16, 0.95, bs, font_size=10.5, color=RGBColor(226, 232, 240), align=PP_ALIGN.CENTER)
        if idx < len(stages_bert) - 1:
            add_textbox(s7, bx + bw, 1.72, 0.21, 0.40, "→", font_size=15, bold=True, color=CYAN, align=PP_ALIGN.CENTER)
        bx += bw + 0.21

    add_card(
        s7, 0.55, 3.05, 5.95, 3.55,
        "Kontras Arsitektural vs LSTM",
        [
            ("Pemahaman Bahasa Bawaan:", "124,4 juta parameter telah belajar struktur bahasa Indonesia dari korpus Indo4B (berita, media sosial, web)."),
            ("Interaksi Paralel:", "Self-attention menghubungkan langsung kata 'tidak' atau 'tapi' dengan kata sifat jauh tanpa melalui rantai sekuensial."),
            ("Fine-Tuning Ringan:", "Hanya perlu menyelaraskan representasi selama beberapa epoch dengan learning rate sangat kecil (1e-5–2e-5)."),
        ],
        accent_color=BLUE, font_size=11.5, space_after=6,
    )
    add_card(
        s7, 6.83, 3.05, 5.95, 3.55,
        "Optimisasi Memori pada RTX 2050 (4 GB VRAM)",
        [
            ("Presisi Native bfloat16:", "Memanfaatkan arsitektur Ampere (CC 8.6) untuk memangkas VRAM tanpa perlu GradScaler seperti FP16."),
            ("Gradient Accumulation:", "physical_batch_size = 8 × grad_accum = 2 menghasilkan effective batch size = 16 secara aman (~2,54 GB peak allocated)."),
            ("AdamW Terkalibrasi:", "Weight decay (0.01 di B0) dikecualikan dari parameter bias dan LayerNorm sesuai standar fine-tuning BERT."),
        ],
        accent_color=DARK_BLUE, font_size=11.5, space_after=6,
    )
    set_notes(
        s7,
        "Soroti kontras arsitektural yang paling fundamental: pada LSTM seluruh parameter harus belajar bahasa Indonesia hanya dari "
        "7.926 ulasan, sedangkan IndoBERT membawa 124,4 juta parameter yang sudah fasih berbahasa Indonesia dari Indo4B. "
        "Secara teknis pada RTX 2050 4 GB VRAM, penggunaan presisi native bfloat16 dan gradient accumulation (8 x 2 = 16) "
        "menjaga pemakaian VRAM tetap stabil di ~2,54 GB allocated (~2,74 GB reserved) tanpa OOM."
    )

    # =========================================================================
    # SLIDE 8: Rancangan Eksperimen dan Protokol Seleksi Ketat
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_header_footer(s8, 8, "Desain Eksperimen", "Prinsip OFAT (55 Run) & Isolasi Mutlak Test Set")

    add_card(
        s8, 0.55, 0.95, 5.95, 3.65,
        "Tahap P2: Eksplorasi LSTM (13 Config × 3 Seed = 39 Run)",
        [
            ("Baseline L0:", "max_len=64, emb=100, hid=128, lr=1e-3, bs=32, do=0.3, 20 epoch."),
            ("Variasi Inti (Core):", "Learning Rate (1e-4, 1e-2), Batch Size (16, 128), Dropout (0.0, 0.5), Hidden Dim (64, 256), Max Len (16, 32)."),
            ("Variasi Sekunder:", "Embed Dim (50, 200) untuk menguji efisiensi parameter."),
            ("Replikasi:", "Seluruh 13 konfigurasi dijalankan penuh pada seed 42, 100, dan 2026."),
        ],
        accent_color=TEAL, font_size=11.5, space_after=6,
    )
    add_card(
        s8, 6.83, 0.95, 5.95, 3.65,
        "Tahap P3–P4: IndoBERT (8 Config = 16 Run + BS Bench)",
        [
            ("Baseline B0 (3 Seed):", "max_len=128, lr=2e-5, eff_bs=16, wd=0.01, 5 epoch."),
            ("Variasi P4 (7 Config):", "LR (1e-5, 5e-5, 1e-4), Max Len (32, 64), Weight Decay (0.0, 0.1)."),
            ("Aturan Konfirmasi +2 Seed:", "Setiap variasi di-screening pada seed=42; jika mengalahkan B0__seed42 (95,8826%), otomatis ditambah seed 100 & 2026."),
            ("Micro-Benchmark B-BS-bench:", "Menguji batch fisik 4, 8, 16 (eff=16) pada 800 sampel data latih asli."),
        ],
        accent_color=BLUE, font_size=11.5, space_after=6,
    )
    add_rect(s8, 0.55, 4.88, 12.23, 1.92, NAVY, rounded=True)
    add_rect(s8, 0.55, 4.88, 0.12, 1.92, CYAN)
    add_textbox(
        s8, 0.85, 5.02, 11.7, 0.36,
        "Protokol Anti-Data Leakage: Isolasi Mutlak test.csv",
        font_size=14, bold=True, color=CYAN,
    )
    tb_iso = add_textbox(s8, 0.85, 5.42, 11.7, 1.25)
    add_bullets(
        tb_iso.text_frame,
        [
            ("Seleksi Checkpoint & Model Terbaik:", "100% hanya menggunakan Validation Macro F1 pada dev.csv (bukan loss dan bukan test set)."),
            ("Evaluasi Satu Kali (Tahap P5):", "test.csv (2.266 sampel) baru disentuh satu kali setelah L-best dan B-best dikunci."),
        ],
        font_size=11.5, space_after=5, text_color=WHITE, lead_color=CYAN,
    )
    set_notes(
        s8,
        "Tegaskan integritas metodologis eksperimen kepada penguji: berkas test.csv sama sekali tidak disentuh selama 55 run "
        "pencarian hyperparameter P2 hingga P4. Pada IndoBERT P4, variasi yang mengalahkan B0__seed42 (95,8826%)—yakni B-LR1, "
        "B-WD1, dan B-WD2—secara otomatis mendapatkan dua seed konfirmasi tambahan (100 dan 2026) dalam sub-proses Python terisolasi."
    )

    # =========================================================================
    # SLIDE 9: Hasil Eksperimen LSTM (Tahap P2 — dev.csv)
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_header_footer(s9, 9, "Hasil Tahap P2", "Hasil Eksperimen LSTM (dev.csv — 39 Run, 3 Seed)")

    add_table(
        s9, 0.55, 0.86, 12.23, 2.75,
        ["Kategori", "ID (Perubahan vs L0)", "Val Macro F1 (3 Seed)", "Avg Best Ep", "Avg Gap Loss", "Avg Train Time"],
        [
            ["Baseline", "L0 (lr=1e-3, bs=32, do=0.3)", "91,80% ± 0,33%", "19,00", "0,4180", "86,94 s"],
            ["Terbaik (L-best)", "L-LR2 (lr = 1e-2)", "92,33% ± 0,30%", "7,67", "0,2786", "53,82 s"],
            ["LR Rendah", "L-LR1 (lr = 1e-4)", "87,76% ± 0,18%", "18,67", "0,1383", "60,36 s"],
            ["Batch Size", "L-BS1 (16) vs L-BS2 (128)", "92,10% vs 90,55%", "18,3 vs 16,3", "0,494 vs 0,291", "100,2 s vs 16,6 s"],
            ["Dropout", "L-DO1 (0.0) vs L-DO2 (0.5)", "90,80% vs 91,36%", "14,0 vs 16,3", "0,488 vs 0,227", "52,8 s vs 53,0 s"],
            ["Truncation", "L-SL1 (16) vs L-SL2 (32)", "87,99% vs 90,30%", "14,7 vs 17,7", "0,552 vs 0,448", "118,0 s* vs 38,6 s"],
            ["Kapasitas", "L-ED1 (emb=50, 449k param)", "91,89% ± 0,29%", "15,00", "0,2589", "52,49 s"],
        ],
        col_widths=[1.75, 3.25, 2.35, 1.55, 1.65, 1.68],
        font_size=9.5,
        highlight_rows={1: TEAL_LIGHT},
        right_align_cols={2, 3, 4, 5},
    )
    add_textbox(
        s9, 0.55, 3.64, 12.23, 0.28,
        "Catatan: 3 konfigurasi lain (L-HD1: 91,36%, L-HD2: 91,58%, L-ED2: 91,84%) tampil lengkap di grafik kanan & Bab 6 laporan teknis.",
        font_size=9, italic=True, color=TEXT_MUTED,
    )
    add_fitted_image(s9, "02_lstm_learning_curves.png", 0.55, 3.96, 6.70, 2.52)
    add_fitted_image(s9, "03_lstm_hyperparameter_comparison.png", 7.45, 3.96, 5.33, 2.52)
    add_rect(s9, 0.55, 6.56, 12.23, 0.46, TEAL_LIGHT, line_color=TEAL, rounded=True)
    add_textbox(
        s9, 0.70, 6.58, 11.95, 0.42,
        "Temuan Kunci: L-LR2 (lr=1e-2) konvergen paling cepat (epoch 7–8) dan unggul di ketiga seed. Tanpa dropout (L-DO1), train loss anjlok ke 0,0008 (overfitting terburuk).",
        font_size=10.5, bold=True, color=TEAL, valign=MSO_ANCHOR.MIDDLE,
    )
    set_notes(
        s9,
        "Jelaskan dua temuan paling menarik pada eksperimen LSTM. Pertama, LR=1e-2 (L-LR2) tetap stabil berkat gradient clipping "
        "max_norm=1.0 dan konvergen sangat cepat di epoch 7-8 sebelum mulai overfitting setelah epoch 10. Kedua, pada L-BS2 (bs=128), "
        "waktu latih memang 5x lebih cepat (16,62 detik), namun karena jumlah pembaruan bobot per 20 epoch menyusut dari 4.960 menjadi "
        "1.240 langkah, performanya turun menjadi 90,55%. Sebaliknya L-DO1 (tanpa dropout) memicu generalization gap terburuk."
    )

    # =========================================================================
    # SLIDE 10: Hasil Eksperimen IndoBERT (Tahap P3–P4 — dev.csv)
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_header_footer(s10, 10, "Hasil Tahap P3–P4", "Hasil Eksperimen IndoBERT & Status Statistical Tie (dev.csv)")

    add_table(
        s10, 0.55, 0.84, 12.23, 3.02,
        ["ID (Perubahan vs B0)", "n Seed", "Val Macro F1", "Avg Best Ep", "Avg Gap Loss", "Avg Train Time", "Peak Alloc / Resv VRAM"],
        [
            ["B-WD1 (wd = 0.0, B-best)", "3", "96,10% ± 0,22%", "3,67", "0,1566", "650,11 s", "2.543 / 2.742 MB"],
            ["B-LR1 (lr = 1e-5)", "3", "96,07% ± 0,26%", "3,33", "0,1449", "865,65 s", "2.543 / 2.742 MB"],
            ["B-WD2 (wd = 0.1)", "3", "96,05% ± 0,14%", "4,67", "0,2215", "701,32 s", "2.543 / 2.742 MB"],
            ["B0 (lr=2e-5, wd=0.01)", "3", "95,78% ± 0,11%", "4,00", "0,1858", "697,84 s", "2.543 / 2.742 MB"],
            ["B-LR2 (lr = 5e-5)", "1", "95,67%", "3,00", "0,1481", "712,01 s", "2.543 / 2.742 MB"],
            ["B-LR3 (lr = 1e-4)", "1", "94,17%", "2,00", "0,1240", "687,47 s", "2.543 / 2.742 MB"],
            ["B-ML2 (max_len=64, 18,5% trunc)", "1", "95,07%", "2,00", "0,1223", "621,57 s", "2.400 / 2.704 MB"],
            ["B-ML1 (max_len=32, 54,5% trunc)", "1", "94,24%", "1,00", "0,0440", "539,45 s", "2.394 / 2.652 MB"],
        ],
        col_widths=[3.35, 0.80, 2.00, 1.20, 1.35, 1.45, 2.08],
        font_size=9.8,
        highlight_rows={0: BLUE_LIGHT, 1: BLUE_LIGHT, 2: BLUE_LIGHT},
        right_align_cols={1, 2, 3, 4, 5, 6},
    )
    add_rect(s10, 0.55, 3.94, 12.23, 0.58, CYAN_LIGHT, line_color=CYAN, rounded=True)
    add_textbox(
        s10, 0.70, 3.97, 11.95, 0.52,
        "• Statistical Tie: B-WD1 (96,10%), B-LR1 (96,07%), & B-WD2 (96,05%) setara (95% CI mencakup 0); B-WD1 dipilih via aturan Val F1 tertinggi.\n"
        "• B-BS-bench (800 samp, eff=16): Throughput naik konsisten 41,5 (phys=4) → 57,9 (phys=8) → 65,5 samp/s (phys=16).",
        font_size=9.8, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fitted_image(s10, "04_indobert_learning_curves.png", 0.55, 4.60, 6.00, 2.40)
    add_fitted_image(s10, "05_indobert_variations_and_bs.png", 6.78, 4.60, 6.00, 2.40)
    set_notes(
        s10,
        "Tekankan dua poin ilmiah utama pada slide ini. Pertama, B-WD1, B-LR1, dan B-WD2 secara statistik setara (statistical tie) "
        "pada dev.csv karena interval kepercayaan selisih berpasangannya memuat nol, sehingga kita tidak mengklaim B-WD1 unggul secara "
        "statistik atas B-LR1/B-WD2. Kedua, tunjukkan grafik 04: saat LR dinaikkan ke 1e-4 (B-LR3), kurva validasi berosilasi liar "
        "(sempat jatuh ke 91,93% di Epoch 3) akibat destabilisasi bobot pretrained Indo4B."
    )

    # =========================================================================
    # SLIDE 11: Perbandingan Final pada Test Set (test.csv, N = 2.266)
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    add_header_footer(s11, 11, "Evaluasi Final P5", "Perbandingan Final pada Test Set (test.csv, N = 2.266)")

    add_table(
        s11, 0.55, 0.90, 12.23, 1.95,
        ["Model", "Train Samples", "Test Macro F1 (Mean ± Std)", "Test Accuracy (Mean ± Std)", "Ensemble 3-Seed F1", "Avg Train Time"],
        [
            ["Majority Class Baseline", "7.926", "39,30%", "64,74%", "—", "0,00 s"],
            ["TF-IDF (1-2 gram) + LogReg", "7.926", "90,31%", "91,22%", "—", "0,99 s"],
            ["LSTM L-best (L-LR2)", "7.926", "90,99% ± 0,62%", "91,92% ± 0,54%", "91,85%", "53,82 s"],
            ["IndoBERT B-best (B-WD1)", "7.926", "95,00% ± 0,22%", "95,45% ± 0,19%", "95,40%", "650,11 s"],
        ],
        col_widths=[3.25, 1.40, 2.35, 2.35, 1.55, 1.33],
        font_size=10.5,
        highlight_rows={2: TEAL_LIGHT, 3: BLUE_LIGHT},
        right_align_cols={1, 2, 3, 4, 5},
    )
    add_rect(s11, 0.55, 2.98, 12.23, 0.62, NAVY, rounded=True)
    add_textbox(
        s11, 0.72, 3.04, 11.9, 0.50,
        "Keunggulan Final: IndoBERT unggul +4,02 poin Macro F1 (rata-rata 3 seed: 95,0038% vs 90,9885%) atau +3,55 poin (ensemble), "
        "dengan varians antar-seed ~3× lebih stabil (0,22% vs 0,62%).",
        font_size=11.5, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fitted_image(s11, "06_final_test_tradeoff_and_o1.png", 1.15, 3.72, 11.0, 3.28)
    set_notes(
        s11,
        "Bandingkan keempat baris pada test.csv. Temuan yang menarik untuk didiskusikan adalah TF-IDF (1-2 gram) + Logistic Regression "
        "sudah mampu mencapai 90,31% hanya dalam 0,99 detik, sehingga LSTM (90,99%) hanya unggul tipis +0,68 poin atas metode klasik. "
        "Lompatan performa yang benar-benar signifikan baru terwujud melalui representasi kontekstual IndoBERT (95,00% rata-rata 3 seed "
        "dan 95,40% pada ensemble 3-seed), namun dengan waktu latih ~12x lebih lama dibanding LSTM."
    )

    # =========================================================================
    # SLIDE 12: Analisis Statistik: Paired Bootstrap CI & Uji McNemar
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    add_header_footer(s12, 12, "Uji Statistik", "Signifikansi Statistik: Paired Bootstrap 95% CI & Uji McNemar")

    # Left Card: Paired Bootstrap CI
    add_rect(s12, 0.55, 0.95, 5.95, 5.25, WHITE, line_color=BORDER, rounded=True)
    add_rect(s12, 0.55, 0.95, 5.95, 0.08, BLUE)
    add_textbox(
        s12, 0.75, 1.12, 5.55, 0.40,
        "1. Paired Bootstrap 95% CI (B = 2.000 Replikasi)",
        font_size=14, bold=True, color=BLUE,
    )
    add_textbox(
        s12, 0.75, 1.52, 5.55, 0.45,
        "Menguji selisih ΔMacro F1 = IndoBERT − LSTM secara berpasangan pada 2.266 sampel test set yang sama:",
        font_size=11, color=TEXT_DARK,
    )
    add_table(
        s12, 0.75, 2.08, 5.55, 2.15,
        ["Evaluasi", "Δ Macro F1", "95% Confidence Interval", "Signifikan?"],
        [
            ["Seed 42", "+4,22%", "[+2,99%, +5,38%]", "Ya (CI > 0)"],
            ["Seed 100", "+4,51%", "[+3,18%, +5,77%]", "Ya (CI > 0)"],
            ["Seed 2026", "+3,31%", "[+2,08%, +4,57%]", "Ya (CI > 0)"],
            ["Ensemble 3-Seed", "+3,55%", "[+2,41%, +4,67%]", "Ya (CI > 0)"],
        ],
        col_widths=[1.45, 1.10, 1.85, 1.15],
        font_size=10,
        highlight_rows={3: BLUE_LIGHT},
        right_align_cols={1},
    )
    add_rect(s12, 0.75, 4.48, 5.55, 1.48, BLUE_LIGHT, line_color=BLUE, rounded=True)
    add_textbox(
        s12, 0.90, 4.60, 5.25, 1.25,
        "Kesimpulan Bootstrap:\nSeluruh batas bawah 95% CI di setiap seed maupun ensemble berada jauh di atas 0 (+2,08% s.d. +3,18%). "
        "Keunggulan IndoBERT atas LSTM pada test set terbukti signifikan secara statistik.",
        font_size=11, color=NAVY,
    )

    # Right Card: McNemar Test
    add_rect(s12, 6.83, 0.95, 5.95, 5.25, WHITE, line_color=BORDER, rounded=True)
    add_rect(s12, 6.83, 0.95, 5.95, 0.08, TEAL)
    add_textbox(
        s12, 7.03, 1.12, 5.55, 0.40,
        "2. Uji McNemar (Ensemble 3-Seed, N = 2.266)",
        font_size=14, bold=True, color=TEAL,
    )
    add_textbox(
        s12, 7.03, 1.52, 5.55, 0.45,
        "Membedah matriks ketidaksepakatan prediksi biner antara IndoBERT dan LSTM pada sampel yang identik:",
        font_size=11, color=TEXT_DARK,
    )
    add_table(
        s12, 7.03, 2.08, 5.55, 1.75,
        ["Pola Prediksi", "Jumlah Sampel", "Makna"],
        [
            ["n11 (Keduanya Benar)", "2.063", "Kesepakatan benar (91,0%)"],
            ["n00 (Keduanya Salah)", "57", "Kasus sulit / label noise"],
            ["n10 (IndoBERT Benar, LSTM Salah)", "108", "Keunggulan IndoBERT"],
            ["n01 (LSTM Benar, IndoBERT Salah)", "38", "Kesalahan eksklusif BERT"],
        ],
        col_widths=[2.35, 1.15, 2.05],
        font_size=10,
        highlight_rows={2: TEAL_LIGHT},
        right_align_cols={1},
    )
    add_rect(s12, 7.03, 4.05, 5.55, 1.91, TEAL_LIGHT, line_color=TEAL, rounded=True)
    add_textbox(
        s12, 7.20, 4.18, 5.20, 1.65,
        "Statistik Uji McNemar:\n• χ² = 32,61\n• p-value = 1,13 × 10⁻⁸  (p ≪ 0,001)\n\n"
        "Makna: Rasio kemenangan hampir 3:1 (108 vs 38 sampel) membuktikan ketidaksepakatan kedua model sangat asimetris menguntungkan IndoBERT.",
        font_size=11, color=NAVY,
    )
    add_rect(s12, 0.55, 6.36, 12.23, 0.54, NAVY, rounded=True)
    add_textbox(
        s12, 0.72, 6.40, 11.9, 0.46,
        "Kedua uji saling melengkapi: Paired Bootstrap memvalidasi besar selisih Macro F1, sementara McNemar membuktikan asimetri kesalahan.",
        font_size=11, bold=True, color=CYAN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    set_notes(
        s12,
        "Jelaskan perbedaan peran kedua uji statistik ini jika ditanya oleh penguji. Paired Bootstrap menguji signifikansi selisih "
        "metrik Macro F1 dengan melakukan resampling 2.000 kali secara berpasangan pada prediksi kedua model. Sementara Uji McNemar "
        "berfokus hanya pada 146 sampel di mana kedua model tidak sepakat (108 kali IndoBERT benar saat LSTM salah, berbanding 38 kali "
        "sebaliknya), menghasilkan chi-square 32,61 dengan p-value 1,13 x 10^-8."
    )

    # =========================================================================
    # SLIDE 13: Eksperimen Low-Resource O1 (2.000 Sampel Train Stratified)
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    add_header_footer(s13, 13, "Low-Resource O1", "Ketahanan pada Data Terbatas O1 (2.000 Sampel Train Stratified)")

    add_table(
        s13, 0.55, 0.90, 12.23, 1.45,
        ["Model (3 Seed)", "Vocab / Pengetahuan Bahasa", "Test Macro F1 (7.926 Full)", "Test Macro F1 (2.000 O1)", "Penurunan (Δ)", "Avg Train Time O1"],
        [
            ["LSTM (L-LR2)", "7.127 → 3.254 token (train-only)", "90,99% ± 0,62%", "86,98% ± 0,26%", "−4,00 poin", "14,38 s"],
            ["IndoBERT (B-WD1)", "Pretrained Indo4B (~4B kata)", "95,00% ± 0,22%", "94,33% ± 0,33%", "−0,67 poin", "203,64 s"],
        ],
        col_widths=[2.05, 3.05, 2.05, 2.05, 1.45, 1.58],
        font_size=10,
        highlight_rows={1: BLUE_LIGHT},
        right_align_cols={2, 3, 4, 5},
    )
    add_rect(s13, 0.55, 2.48, 12.23, 0.92, CYAN_LIGHT, line_color=CYAN, rounded=True)
    add_textbox(
        s13, 0.72, 2.54, 11.9, 0.80,
        "Makna Eksperimen O1: Ketika data latih dipangkas 75% (menjadi 2.000 sampel), kosakata LSTM menyusut lebih dari separuh "
        "sehingga performanya anjlok di bawah TF-IDF (86,98% < 90,31%). Sebaliknya, IndoBERT tetap tangguh di 94,33% dan "
        "melebarkan jurang keunggulan menjadi +7,35 poin Macro F1.",
        font_size=11, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
    )
    add_fitted_image(s13, "06_final_test_tradeoff_and_o1.png", 1.15, 3.55, 11.0, 3.40)
    set_notes(
        s13,
        "Pastikan menjelaskan protokol anti-leakage pada eksperimen O1: kosakata LSTM tidak boleh meminjam vocab 7.127 token dari "
        "data penuh, melainkan dibangun ulang murni dari 2.000 sampel subset sehingga menyusut menjadi 3.254 token. Inilah bukti "
        "paling konkret mengapa transfer learning dari model pretrained sangat krusial di skenario industri dengan data berlabel minim."
    )

    # =========================================================================
    # SLIDE 14: Benchmark Inferensi GPU vs CPU (O3)
    # =========================================================================
    s14 = prs.slides.add_slide(blank_layout)
    add_header_footer(s14, 14, "Benchmark O3", "Benchmark Latensi & Throughput Inferensi GPU vs CPU (O3)")

    add_table(
        s14, 0.55, 0.86, 12.23, 2.38,
        ["Model", "Device", "Batch (N)", "Prep-Only (ms)", "Model-Only (ms)", "E2E (ms/samp)", "E2E Throughput"],
        [
            ["LSTM (L-LR2)", "CUDA", "64 (2.266)", "0,0134", "0,0463", "0,0668", "14.968,9 samp/s"],
            ["IndoBERT (B-WD1)", "CUDA", "64 (2.266)", "0,0800", "2,1676", "2,1811", "458,5 samp/s (32,7× lebih lambat)"],
            ["LSTM (L-LR2)", "CPU", "64 (2.266)", "0,0141", "0,1241", "0,1463", "6.837,0 samp/s"],
            ["IndoBERT (B-WD1)", "CPU", "64 (2.266)", "0,0849", "54,4607", "53,3891*", "18,7 samp/s (365× lebih lambat)"],
            ["LSTM (L-LR2)", "CPU", "1 (200)", "0,0203", "1,1215", "1,2173", "821,5 samp/s"],
            ["IndoBERT (B-WD1)", "CPU", "1 (200)", "0,1701", "42,3887", "43,0735", "23,2 samp/s (35,4× lebih lambat)"],
        ],
        col_widths=[2.00, 0.90, 1.25, 1.45, 1.55, 1.55, 3.53],
        font_size=9.5,
        highlight_rows={0: TEAL_LIGHT, 2: TEAL_LIGHT, 4: TEAL_LIGHT},
        right_align_cols={2, 3, 4, 5, 6},
    )
    add_textbox(
        s14, 0.55, 3.29, 12.23, 0.40,
        "*Catatan: Pada IndoBERT CPU bs=64, median E2E (53,39 ms) ~2% lebih rendah dari Model-Only (54,46 ms) akibat variasi termal/OS (~2 mnt/rep); Prep-Only 0,085 ms. Warmup: 30 samp (bs=1) & 4 batch (bs=64); CPU 8 thread.",
        font_size=9.6, italic=True, color=TEXT_MUTED,
    )
    add_fitted_image(s14, "08_inference_latency_gpu_cpu.png", 0.95, 3.75, 11.4, 3.24)
    set_notes(
        s14,
        "Slide ini menjawab pertanyaan kapan LSTM tetap masuk akal dipilih. Di GPU dengan batch 64, IndoBERT masih sangat layak "
        "(458 sampel/detik). Namun pada server tanpa GPU (CPU-only) dengan batch 64, throughput IndoBERT jatuh ke 18,7 sampel/detik "
        "sedangkan LSTM tetap mampu memproses 6.837 sampel/detik (~365x lebih cepat). Jelaskan juga catatan transparansi variasi ~2% "
        "pada IndoBERT CPU bs=64 serta mengapa CPU bs=64 lebih lambat per sampel daripada bs=1 (efek dynamic padding hingga ~80 token)."
    )

    # =========================================================================
    # SLIDE 15: Analisis Negasi dan Bedah Kesalahan Prediksi
    # =========================================================================
    s15 = prs.slides.add_slide(blank_layout)
    add_header_footer(s15, 15, "Error Analysis", "Analisis Subkelompok Negasi & Temuan Label Noise (test.csv)")

    # Top 2 summary pills
    add_rect(s15, 0.55, 0.88, 5.95, 0.68, BLUE_LIGHT, line_color=BLUE, rounded=True)
    add_textbox(
        s15, 0.70, 0.92, 5.65, 0.60,
        "Subkelompok Negasi (N = 965):  LSTM 90,71% vs IndoBERT 92,92% (+2,22 poin)",
        font_size=11.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_rect(s15, 6.83, 0.88, 5.95, 0.68, TEAL_LIGHT, line_color=TEAL, rounded=True)
    add_textbox(
        s15, 6.98, 0.92, 5.65, 0.60,
        "Subkelompok Non-Negasi (N = 1.301):  LSTM 92,55% vs IndoBERT 97,39% (+4,84 poin)",
        font_size=11.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    # 3 Qualitative case cards
    add_card(
        s15, 0.55, 1.68, 3.92, 2.15,
        "1. n10 (BERT Benar) — id=65",
        [
            ("Teks:", "\"...jelek sekali tapi aku tidak marah dan tetap memakai nya\" (Label: Positif)."),
            ("Perilaku:", "LSTM terjebak kata 'jelek' (p=0,29); IndoBERT menangkap klausa kontras (p=0,90)."),
        ],
        accent_color=BLUE, font_size=9.5, title_size=11, space_after=3,
    )
    add_card(
        s15, 4.70, 1.68, 3.92, 2.15,
        "2. Batas BERT (Negasi Ganda) — id=340",
        [
            ("Teks:", "\"...tidak pernah benci beliau jelas saja bingung...\" (Label: Positif)."),
            ("Perilaku:", "IndoBERT masih membuat 67 error pada negasi; terkecoh akumulasi kata negatif (p=0,31)."),
        ],
        accent_color=AMBER, bg_color=AMBER_LIGHT, font_size=9.5, title_size=11, space_after=3,
    )
    add_card(
        s15, 8.85, 1.68, 3.93, 2.15,
        "3. Label Noise — id=604 & id=380",
        [
            ("Teks:", "\"tidak direkomendasikan\" (id=604) & \"keras dan kering...\" (id=380)."),
            ("Anomali:", "Tercatat berlabel asli Positif di dataset, padahal bermakna jelas Negatif."),
        ],
        accent_color=DARK_BLUE, font_size=9.5, title_size=11, space_after=3,
    )
    add_fitted_image(s15, "07_confusion_matrices_and_negation.png", 0.55, 3.95, 12.23, 3.05)
    set_notes(
        s15,
        "Pastikan menyampaikan secara jujur bahwa IndoBERT tidak menyelesaikan seluruh masalah negasi secara sempurna. "
        "Performanya pada kalimat bernegasi (92,92%) tetap lebih rendah dibanding non-negasi (97,39%) dan masih menghasilkan "
        "67 kesalahan, termasuk pada negasi ganda seperti id=340. Selain itu, sebagian kecil error n01 ternyata berasal dari "
        "label noise pada ground truth dataset asli seperti id=604 dan id=380."
    )

    # =========================================================================
    # SLIDE 16: Keterbatasan Eksperimen
    # =========================================================================
    s16 = prs.slides.add_slide(blank_layout)
    add_header_footer(s16, 16, "Keterbatasan", "Keterbatasan Eksperimen & Ancaman Validitas")

    limits = [
        (
            "1. Satu Domain Teks Pendek",
            [
                ("Cakupan Data:", "Hanya menguji ulasan restoran/film/tempat pada Indonesian_sentiment (maks 96 token kata regex)."),
                ("Dampak:", "Perilaku model pada dokumen berita panjang (> 512 token) belum teruji karena IndoSum tidak berlabel."),
            ],
            DARK_BLUE,
        ),
        (
            "2. Screening 1 Seed pada Variasi P4",
            [
                ("Efisiensi GPU:", "Variasi B-LR2, B-LR3, B-ML1, dan B-ML2 hanya diuji pada seed=42 (~2,5 jam total komputasi P3–P4)."),
                ("Mitigasi:", "Seluruh kandidat unggulan (B-WD1, B-LR1, B-WD2) dan B0 tetap direplikasi penuh 3 seed."),
            ],
            BLUE,
        ),
        (
            "3. Indikasi Label Noise pada Data Uji",
            [
                ("Temuan Kualitatif:", "Ditemukan sejumlah ulasan keluhan eksplisit yang berlabel asli Positif pada test.csv (mis. id=380, id=604)."),
                ("Dampak:", "Membatasi batas atas skor Macro F1 yang dapat dicapai oleh model mana pun."),
            ],
            AMBER,
        ),
        (
            "4. Kontaminasi Pretraining & Termal Laptop",
            [
                ("Korpus Indo4B:", "Tidak dapat diverifikasi apakah teks ulasan publik serupa pernah masuk ke tahap pretraining IndoBERT."),
                ("Perangkat Konsumen:", "Pengukuran waktu CPU/GPU laptop dipengaruhi fluktuasi suhu dan penjadwalan OS."),
            ],
            TEAL,
        ),
    ]
    limit_pos = [
        (0.55, 1.05, 5.95, 2.75),
        (6.83, 1.05, 5.95, 2.75),
        (0.55, 4.05, 5.95, 2.75),
        (6.83, 4.05, 5.95, 2.75),
    ]
    for (ltitle, litems, lcol), (lx, ly, lw, lh) in zip(limits, limit_pos):
        add_card(s16, lx, ly, lw, lh, ltitle, litems, accent_color=lcol, font_size=11.5, title_size=13.5, space_after=6)

    set_notes(
        s16,
        "Menyampaikan keterbatasan penelitian secara terbuka menunjukkan kedewasaan metodologis serta mengantisipasi pertanyaan "
        "kritis dosen/penguji—mulai dari keterbatasan domain ulasan pendek, penggunaan 1 seed screening untuk variasi yang tidak "
        "mengalahkan B0__seed42, adanya label noise pada dataset publik, hingga sifat pengukuran termal pada GPU laptop."
    )

    # =========================================================================
    # SLIDE 17: Kesimpulan dan Saran Pengembangan
    # =========================================================================
    s17 = prs.slides.add_slide(blank_layout)
    add_header_footer(s17, 17, "Kesimpulan", "Kesimpulan Utama Berbasis Bukti & Saran Pengembangan", dark=True)

    pillars = [
        (
            "1. Performa & Low-Resource",
            [
                ("Test Macro F1:", "IndoBERT (95,00% ± 0,22%) unggul signifikan atas LSTM (90,99% ± 0,62%); McNemar p = 1,13×10⁻⁸."),
                ("Low-Resource O1:", "Pada 2.000 sampel, IndoBERT hanya turun −0,67 poin (94,33%) vs LSTM −4,00 poin (86,98%)."),
            ],
            CYAN,
        ),
        (
            "2. Dinamika Training",
            [
                ("IndoBERT:", "Konvergen instan di epoch 1–2 pada LR kecil (1e-5–2e-5), namun terdestabilisasi pada LR 1e-4."),
                ("LSTM:", "Butuh 7–19 epoch dan optimal pada LR tinggi 1e-2 dengan gradient clipping (1.0)."),
            ],
            TEAL,
        ),
        (
            "3. Efisiensi vs Akurasi",
            [
                ("Biaya IndoBERT:", "VRAM ~53× dan waktu latih ~12× lebih besar, serta inferensi CPU ~365× lebih lambat (bs=64)."),
                ("Panduan Praktis:", "Pilih IndoBERT untuk akurasi & data minim (dengan GPU); pilih LSTM/TF-IDF untuk CPU-only latensi milidetik."),
            ],
            BLUE,
        ),
    ]
    for idx, (ptitle, pitems, pcol) in enumerate(pillars):
        px = 0.55 + idx * 4.16
        add_rect(s17, px, 1.05, 3.92, 3.65, RGBColor(30, 41, 59), line_color=pcol, line_pt=1.5, rounded=True)
        add_rect(s17, px, 1.05, 3.92, 0.09, pcol)
        add_textbox(s17, px + 0.14, 1.22, 3.64, 0.36, ptitle, font_size=13.5, bold=True, color=CYAN if pcol == CYAN else WHITE)
        tb_p = add_textbox(s17, px + 0.14, 1.65, 3.64, 2.90)
        add_bullets(tb_p.text_frame, pitems, font_size=11, space_after=7, text_color=RGBColor(226, 232, 240), lead_color=CYAN)

    add_rect(s17, 0.55, 4.98, 12.23, 1.85, RGBColor(30, 41, 59), line_color=CYAN, line_pt=1.2, rounded=True)
    add_textbox(
        s17, 0.78, 5.10, 11.78, 0.36,
        "Saran Pengembangan Lanjutan",
        font_size=14, bold=True, color=CYAN,
    )
    tb_saran = add_textbox(s17, 0.78, 5.50, 11.78, 1.20)
    add_bullets(
        tb_saran.text_frame,
        [
            ("Kompresi & Percepatan CPU:", "Gunakan model Transformer ringkas/distilasi (seperti indobert-lite) atau kuantisasi INT8 (ONNX Runtime) untuk menjembatani gap kecepatan CPU."),
            ("Data-Centric AI:", "Lakukan audit dan pembersihan label noise pada sampel ambigu (seperti id=380 dan id=604) untuk meningkatkan keandalan evaluasi."),
        ],
        font_size=11.5, space_after=6, text_color=WHITE, lead_color=CYAN,
    )
    set_notes(
        s17,
        "Tutup presentasi dengan merangkum pesan utama berbasis bukti: tidak ada satu model yang mutlak terbaik di semua skenario. "
        "IndoBERT unggul telak dari sisi akurasi, stabilitas antar-seed, dan ketahanan data minim. Namun LSTM (maupun TF-IDF) tetap "
        "memiliki peran strategis ketika infrastruktur produksi hanya menyediakan CPU dengan tuntutan throughput ribuan teks per detik. "
        "Langkah lanjutan yang paling menjanjikan adalah distilasi/kuantisasi INT8 serta pembersihan label noise."
    )

    OUTPUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PPTX))
    print(f"Saved presentation to: {OUTPUT_PPTX}")


if __name__ == "__main__":
    build_presentation()
