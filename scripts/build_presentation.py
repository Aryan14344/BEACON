"""
Generate a clean, spacious, ML & Data-Science focused PowerPoint deck
for PhishBP (presentation/PhishBP_Presentation.pptx).
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# Palette: Clean Academic / Tech (Navy + Teal + Soft Slate)
BG_LIGHT = RGBColor(248, 250, 252)
NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
TEAL = RGBColor(13, 148, 136)
BLUE = RGBColor(37, 99, 235)
CORAL = RGBColor(225, 29, 72)
AMBER = RGBColor(217, 119, 6)
WHITE = RGBColor(255, 255, 255)
CARD_BORDER = RGBColor(226, 232, 240)
SOFT_TEAL = RGBColor(240, 253, 250)
SOFT_BLUE = RGBColor(239, 246, 255)
SOFT_CORAL = RGBColor(255, 241, 242)

FONT_MAIN = "Calibri"
TOTAL_SLIDES = 10


def set_bg(slide, color=BG_LIGHT):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, page_num: int):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.7), Inches(0.30), Inches(11.8), Inches(0.52))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_MAIN
    p.font.size = Pt(27)
    p.font.bold = True
    p.font.color.rgb = NAVY

    sb = slide.shapes.add_textbox(Inches(0.7), Inches(0.85), Inches(11.8), Inches(0.36))
    stf = sb.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = FONT_MAIN
    sp.font.size = Pt(14)
    sp.font.color.rgb = MUTED

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(1.28), Inches(11.93), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = CARD_BORDER
    line.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.7), Inches(7.05), Inches(10.0), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "PhishBP  |  GNN × Differentiable Belief Propagation for Phishing Detection"
    fp.font.name = FONT_MAIN
    fp.font.size = Pt(10)
    fp.font.color.rgb = MUTED

    pg = slide.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(0.83), Inches(0.3))
    pp = pg.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"{page_num} / {TOTAL_SLIDES}"
    pp.font.name = FONT_MAIN
    pp.font.size = Pt(10)
    pp.font.bold = True
    pp.font.color.rgb = MUTED


def add_card(
    slide,
    left,
    top,
    width,
    height,
    title: str,
    bullets: list[tuple[str, str]],
    accent=TEAL,
    bg_color=WHITE,
    font_size: float = 13.5,
    space_after: int = 10,
):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.07))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_MAIN
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = NAVY

    btb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.60), Inches(width - 0.44), Inches(height - 0.72))
    btf = btb.text_frame
    btf.word_wrap = True
    for idx, (lead, body) in enumerate(bullets):
        bp = btf.paragraphs[0] if idx == 0 else btf.add_paragraph()
        bp.space_after = Pt(space_after)
        bp.line_spacing = 1.2
        r0 = bp.add_run()
        r0.text = "•  "
        r0.font.name = FONT_MAIN
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = accent

        if lead:
            r1 = bp.add_run()
            r1.text = f"{lead}: "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY

        r2 = bp.add_run()
        r2.text = body
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = SLATE


def build_deck(output_path: Path):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ── SLIDE 1: Title ────────────────────────────────────────────────────────
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)

    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(1.85), Inches(1.1), Inches(0.08))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = TEAL
    accent_bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(2.15), Inches(11.4), Inches(1.7))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "PhishBP"
    p.font.name = FONT_MAIN
    p.font.size = Pt(54)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Real-Time Phishing Detection via Graph Neural Networks & Differentiable Belief Propagation"
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(23)
    p2.font.color.rgb = RGBColor(148, 163, 184)
    p2.space_before = Pt(10)

    pills = [
        ("Dataset & Hygiene", "120,000 Real URLs (PhiUSIIL)"),
        ("ML Core (H3)", "Char-CNN + GraphSAGE + Learnable BP"),
        ("Deployment", "FastAPI GPU Server + Chrome Extension"),
    ]
    for i, (k, v) in enumerate(pills):
        x = 0.9 + i * 3.9
        box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.85), Inches(3.6), Inches(1.05))
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(30, 41, 59)
        box.line.color.rgb = TEAL
        box.line.width = Pt(1)
        ptb = s1.shapes.add_textbox(Inches(x + 0.2), Inches(4.98), Inches(3.2), Inches(0.85))
        ptf = ptb.text_frame
        ptf.word_wrap = True
        pp1 = ptf.paragraphs[0]
        pp1.text = k.upper()
        pp1.font.name = FONT_MAIN
        pp1.font.size = Pt(10)
        pp1.font.bold = True
        pp1.font.color.rgb = TEAL
        pp2 = ptf.add_paragraph()
        pp2.text = v
        pp2.font.name = FONT_MAIN
        pp2.font.size = Pt(14)
        pp2.font.color.rgb = WHITE
        pp2.space_before = Pt(4)

    # ── SLIDE 2: Problem & Motivation ─────────────────────────────────────────
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "1. Why Existing Phishing Detectors Struggle",
               "Understanding the gap between text-only models and graph-only models in simple terms", 2)

    add_card(s2, 0.7, 1.65, 3.75, 4.95, "Text / Feature-Only ML", [
        ("How it works", "Reads only the URL string (length, hyphens, keywords)."),
        ("Examples", "Random Forest, LightGBM, standalone Char-CNN."),
        ("Strength", "Fast and accurate on obvious lookalike URLs."),
        ("Blind Spot", "Fooled by 'URL-padding' where attackers craft clean-looking links."),
    ], accent=BLUE)

    add_card(s2, 4.78, 1.65, 3.75, 4.95, "Pure Graph / Standard GNN", [
        ("How it works", "Looks at shared hosting (same domain, TLD, IP, nameserver)."),
        ("Examples", "Loopy Belief Propagation, GraphSAGE, HeteroHGT."),
        ("Strength", "Catches coordinated phishing campaigns sharing servers."),
        ("Blind Spot", "Fooled by 'MimicIP' attacks when attackers rent shared cloud CDNs."),
    ], accent=AMBER)

    add_card(s2, 8.86, 1.65, 3.77, 4.95, "Our Hybrid: PhishBP (H3)", [
        ("Best of Both", "Combines URL text + tabular signals + graph structure."),
        ("Smart Trust", "Learns a 2×2 trust matrix (Ψ_r) for each edge type."),
        ("Attack Defense", "Automatically down-weights noisy or spoofed relations."),
        ("Calibrated", "Outputs smooth, realistic risk scores instead of 0% / 100%."),
    ], accent=TEAL, bg_color=SOFT_TEAL)

    # ── SLIDE 3: Dataset & Cleaning ───────────────────────────────────────────
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "2. Dataset & Data Cleaning Pipeline",
               "How we ingest 120,000 real-world URLs and prevent train/test data leakage", 3)

    add_card(s3, 0.7, 1.65, 5.8, 4.95, "Real-World Data Ingestion (PhiUSIIL)", [
        ("Source", "UCI ML Repository — PhiUSIIL Phishing Dataset (235,795 real URLs)."),
        ("Sample Size", "120,000 deduplicated URLs: 51,186 phishing (42.7%) and 68,814 benign (57.3%)."),
        ("Label Alignment", "UCI marks 1 = legitimate, 0 = phishing. We invert to security standard: 1 = phishing, 0 = benign."),
        ("Zero Popularity Bias", "No Alexa/Tranco rank features used, so small legitimate sites are treated fairly."),
    ], accent=BLUE)

    add_card(s3, 6.83, 1.65, 5.8, 4.95, "Domain-Disjoint Splitting (Zero Leakage)", [
        ("The Risk", "Randomly splitting URLs puts pages from the same site in both train and test."),
        ("Our Fix", "Group all 120,000 URLs by registered domain (82,268 unique domains)."),
        ("Split Ratio", "70% Train (83,381)  |  15% Val (15,907)  |  15% Test (20,712)."),
        ("Guarantee", "Every test domain is 100% unseen during training — measuring true generalization."),
    ], accent=TEAL)

    # ── SLIDE 4: Key Preprocessing Fix (Shortcut Bias) ────────────────────────
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "3. Key Preprocessing: Defeating Dataset Shortcut Bias",
               "How data inspection uncovered a hidden dataset flaw and how we fixed it", 4)

    add_card(s4, 0.7, 1.60, 5.8, 2.95, "The Hidden Trap We Discovered", [
        ("Dataset Flaw", "100% of benign URLs in PhiUSIIL (5,000 / 5,000) were bare homepages like https://www.domain.com."),
        ("False Shortcut", "The neural net learned: 'No www. or has a /path = 100% Phishing'."),
        ("Real-World Impact", "Safe sites like arxiv.org/abs/... and chatgpt.com were flagged as 100% phishing."),
    ], accent=CORAL, bg_color=SOFT_CORAL, font_size=13, space_after=8)

    add_card(s4, 6.83, 1.60, 5.8, 2.95, "Procedural Benign Augmentation (Our Fix)", [
        ("Host Variation", "Strip 'www.' on 45% of benign URLs; swap for docs., blog., api., etc. on 20%."),
        ("Procedural Paths", "Generate 1–3 random path segments & query params on 60% of benign URLs."),
        ("Outcome", "Forces the model to learn real phishing cues (bad TLDs, HTTP, brand spoofing)."),
    ], accent=TEAL, bg_color=SOFT_TEAL, font_size=13, space_after=8)

    add_card(s4, 0.7, 4.78, 5.8, 1.92, "Before Preprocessing Fix", [
        ("arxiv.org/abs/2301.00001", "100.0%  PHISHING (False Positive)"),
        ("chatgpt.com  &  codeforces.com", "100.0%  PHISHING (False Positive)"),
    ], accent=CORAL, bg_color=WHITE, font_size=13, space_after=8)

    add_card(s4, 6.83, 4.78, 5.8, 1.92, "After Preprocessing Fix (Live Server)", [
        ("arxiv.org/abs/2301.00001  |  chatgpt.com/c/12345", "2.5%  |  2.6%  BENIGN"),
        ("secure-paypal-login-verify.tk/account/update", "97.1%  PHISHING (True Positive)"),
    ], accent=TEAL, bg_color=SOFT_BLUE, font_size=13, space_after=8)

    # ── SLIDE 5: Feature Engineering ──────────────────────────────────────────
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "4. Feature Engineering: Dual-Modal Inputs",
               "Combining 21 engineered numerical signals with raw character sequences", 5)

    add_card(s5, 0.7, 1.65, 3.85, 4.95, "16 Lexical URL Features", [
        ("Structure", "URL length, domain length, subdomain count, path length, query params."),
        ("Obfuscation", "Digit ratio, hyphen count, dot count, '@' symbol, '//' redirect."),
        ("Entropy", "Shannon character entropy (catches random DGA domains)."),
        ("Security Cues", "HTTPS flag, raw IP in URL, brand keyword in subdomain (e.g., paypal)."),
    ], accent=BLUE)

    add_card(s5, 4.74, 1.65, 3.85, 4.95, "5 Live DNS Features", [
        ("A Records", "Number of IPv4 addresses the domain resolves to."),
        ("NS Records", "Count of authoritative nameservers."),
        ("MX Records", "Presence of mail exchange servers."),
        ("SPF & CNAME", "TXT SPF email-auth flag + CNAME alias chain detection."),
    ], accent=TEAL)

    add_card(s5, 8.78, 1.65, 3.85, 4.95, "Raw Character Sequence", [
        ("Tokenization", "Every URL mapped to integer IDs (VOCAB = 97 printable ASCII chars)."),
        ("Fixed Window", "Padded / truncated to MAX_URL_LEN = 128 characters."),
        ("Why Both?", "Tabular features capture domain rules; Char-CNN catches typosquatting."),
        ("NaN Safety", "All missing values safely imputed (0.0 or -1.0) before scaling."),
    ], accent=AMBER)

    # ── SLIDE 6: Graph Construction ───────────────────────────────────────────
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "5. Multi-Relational Graph Construction",
               "Turning 120,000 independent URLs into a structured network of 105,512 edges", 6)

    add_card(s6, 0.7, 1.65, 7.3, 4.95, "Three Edge (Relation) Types", [
        ("Relation 0 — Same Registered Domain", "Connects URLs hosted under the same domain (strongest homophily signal)."),
        ("Relation 1 — Same TLD / Hosting Bucket", "Connects domains sharing the same TLD/registrar bucket (e.g., .tk, .xyz)."),
        ("Relation 2 — Same Path-Kit Signature", "Connects URLs sharing identical first path tokens (catches reused phishing kits)."),
        ("Scalability Guard", "Uses bounded k-ring connections (max bucket = 40, window = 3) to prevent O(N²) dense cliques."),
    ], accent=TEAL)

    add_card(s6, 8.3, 1.65, 4.33, 4.95, "Graph Summary Stats", [
        ("Total Nodes", "120,000 URL nodes"),
        ("Total Edges", "105,512 typed edges"),
        ("Node Features", "21-dim tabular + 128-char tokens"),
        ("Subgraph Sampling", "2-hop ego-subgraphs (fanout 10, 5) for fast GPU mini-batching."),
    ], accent=BLUE, bg_color=SOFT_BLUE)

    # ── SLIDE 7: ML Architecture ──────────────────────────────────────────────
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(s7, "6. Machine Learning Architecture (DeepPhishBPHybrid)",
               "Four stages working end-to-end — 634,066 trainable parameters", 7)

    stages = [
        ("Stage 1: URL Reader", "Multi-Scale Char-CNN\n• Kernels 3, 5, 7, 9\n• 64-dim char embed\n• 256-dim output", BLUE),
        ("Stage 2: Tabular Stream", "Normalized MLP\n• 21 lexical + DNS inputs\n• Linear + LayerNorm\n• GELU + Dropout(0.25)", TEAL),
        ("Stage 3: Graph Encoder", "Residual GraphSAGE\n• 2-layer SAGEConv\n• Aggregates 2-hop neighbors\n• Skip connections", AMBER),
        ("Stage 4: Novel Core", "Differentiable BP Layer\n• 5 log-domain iterations\n• Learnable Ψ_r & damping α_r\n• Calibrated risk score", CORAL),
    ]
    for i, (st_title, st_body, col) in enumerate(stages):
        x = 0.65 + i * 3.08
        box = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.85), Inches(2.75), Inches(3.2))
        box.adjustments[0] = 0.05
        box.fill.solid()
        box.fill.fore_color.rgb = WHITE
        box.line.color.rgb = col
        box.line.width = Pt(2)

        hdr = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.85), Inches(2.75), Inches(0.55))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = col
        hdr.line.fill.background()
        htf = hdr.text_frame
        hp = htf.paragraphs[0]
        hp.alignment = PP_ALIGN.CENTER
        hp.text = st_title
        hp.font.name = FONT_MAIN
        hp.font.size = Pt(14)
        hp.font.bold = True
        hp.font.color.rgb = WHITE

        btb = s7.shapes.add_textbox(Inches(x + 0.15), Inches(2.55), Inches(2.45), Inches(2.35))
        btf = btb.text_frame
        btf.word_wrap = True
        for j, line in enumerate(st_body.split("\n")):
            lp = btf.paragraphs[0] if j == 0 else btf.add_paragraph()
            lp.text = line
            lp.space_after = Pt(6)
            lp.font.name = FONT_MAIN
            lp.font.size = Pt(13) if j > 0 else Pt(14.5)
            lp.font.bold = (j == 0)
            lp.font.color.rgb = NAVY if j == 0 else SLATE

        if i < 3:
            arr = s7.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.80), Inches(3.25), Inches(0.23), Inches(0.30))
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()

    add_card(s7, 0.7, 5.35, 11.93, 1.35, "Why Differentiable Belief Propagation (BP) Matters", [
        ("Learnable Compatibility Ψ_r", "Instead of assuming all neighbors are alike, BP learns a 2×2 trust matrix per relation and passes damped probabilistic messages end-to-end."),
    ], accent=TEAL, bg_color=SOFT_TEAL)

    # ── SLIDE 8: Training & Calibration ───────────────────────────────────────
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(s8, "7. Training Strategy & Probability Calibration",
               "Solving overconfidence (0% / 100% predictions) and training reliably on a 4 GB laptop GPU", 8)

    add_card(s8, 0.7, 1.65, 5.8, 4.95, "GPU Training & Storepoints", [
        ("Hardware", "Trained on local NVIDIA GeForce RTX 2050 (4 GB VRAM) using PyTorch + CUDA."),
        ("Mini-Batching", "2-hop EgoSubgraphSampler (batch size 256) keeps VRAM under 3.6 GB."),
        ("Optimizer", "AdamW (lr = 1e-3) + CosineAnnealingLR + gradient clipping (norm 1.5)."),
        ("Storepoints", "Atomic mid-epoch & Ctrl+C checkpointing allows instant --resume without losing progress."),
    ], accent=BLUE)

    add_card(s8, 6.83, 1.65, 5.8, 4.95, "Fixing 0% / 100% Overconfidence", [
        ("Why It Happened", "Hard [0, 1] targets push logits to ±20, making softmax collapse to 0.000 or 1.000."),
        ("Label Smoothing (0.08)", "Softens targets from [1.0, 0.0] to [0.96, 0.04] during training."),
        ("Temperature Scaling", "Post-training L-BFGS optimizes scalar T = 1.038 on the validation set."),
        ("Result", "Expected Calibration Error (ECE) = 0.0194 — probabilities match true risk."),
    ], accent=TEAL, bg_color=SOFT_TEAL)

    # ── SLIDE 9: Results & Benchmarks ─────────────────────────────────────────
    s9 = prs.slides.add_slide(blank)
    set_bg(s9)
    add_header(s9, "8. Experimental Results & Benchmarks",
               "Evaluated on both the 120k real-URL graph and the 7-method multi-relational DNS benchmark", 9)

    add_card(s9, 0.7, 1.65, 5.75, 4.95, "Key Quantitative Results", [
        ("120k PhiUSIIL Test (20,712 Unseen Domains)", "ROC-AUC: 0.9725  |  PR-AUC: 0.9754  |  ECE: 0.0194."),
        ("7-Method DNS Benchmark (ROC-AUC)", "H3 Hybrid: 0.9999  |  HeteroHGT: 0.9994  |  H2 (C&S): 0.9993  |  GraphSAGE: 0.9986  |  Loopy BP: 0.9371."),
        ("Adversarial Robustness (Exp B)", "Under 30% MimicIP DNS spoofing, H3 retains 0.9987 ROC-AUC."),
        ("Automated Verification", "All 25 pytest unit tests pass (BP math, GNN baselines, gradient flow)."),
    ], accent=TEAL, font_size=13)

    curve_img = Path("results/training_curves.png")
    if curve_img.exists():
        frame = s9.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.7), Inches(1.65), Inches(5.93), Inches(4.95))
        frame.adjustments[0] = 0.03
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = CARD_BORDER
        s9.shapes.add_picture(str(curve_img), Inches(6.85), Inches(2.35), width=Inches(5.63))
        cap = s9.shapes.add_textbox(Inches(6.85), Inches(1.82), Inches(5.63), Inches(0.4))
        cp = cap.text_frame.paragraphs[0]
        cp.text = "120k GPU Training: Loss, Val AUC & BP Gradient Norm |∇Ψ_r|"
        cp.font.name = FONT_MAIN
        cp.font.size = Pt(13)
        cp.font.bold = True
        cp.font.color.rgb = NAVY

    # ── SLIDE 10: Live Deployment & Conclusion ────────────────────────────────
    s10 = prs.slides.add_slide(blank)
    set_bg(s10)
    add_header(s10, "9. Live Deployment & Key Takeaways",
               "From research model to real-time browser protection", 10)

    add_card(s10, 0.7, 1.65, 5.8, 4.95, "Live Chrome Extension + FastAPI", [
        ("Chrome Extension (MV3)", "Sends active tab URL to local/hosted FastAPI /predict endpoint."),
        ("Live DNS Star Subgraph", "Resolves A, NS, MX, TXT, CNAME records in real time for local BP."),
        ("Explainable Output", "Returns calibrated score, BENIGN/SUSPICIOUS/PHISHING badge, and risk factors."),
        ("Fast Inference", "Runs on CUDA GPU in milliseconds with zero artificial score inflation."),
    ], accent=BLUE)

    add_card(s10, 6.83, 1.65, 5.8, 4.95, "Summary of Contributions", [
        ("Data Hygiene First", "Domain-disjoint splits + procedural benign augmentation eliminated shortcut bias."),
        ("Novel Hybrid (H3)", "End-to-end Residual GraphSAGE + Learnable Differentiable BP layer."),
        ("Well-Calibrated", "Label smoothing + temperature scaling eliminated 0% / 100% collapse."),
        ("End-to-End Tested", "25 passing tests, full benchmark suite, and working browser extension."),
    ], accent=TEAL, bg_color=SOFT_TEAL)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    print(f"Saved presentation -> {output_path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck(Path("presentation/PhishBP_Presentation.pptx"))
