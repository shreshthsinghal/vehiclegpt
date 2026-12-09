"""VehicleGPT Round 2 deck, draft v0.2, built on the official Telipoort S4 template (python-pptx, native shapes)."""
import copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION

import os
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.environ.get("TELIPORT_TEMPLATE", os.path.join(HERE, "Teliport S4_Submission Template.pptx"))  # official template, not committed
OUT = os.path.join(HERE, "VehicleGPT_TeamNexus_Round2_draft_v0.2.pptx")
IMG = os.path.join(HERE, "img") + "/"

NAVY = RGBColor(0x0E, 0x1B, 0x2C)
TEAL = RGBColor(0x0B, 0x8C, 0x88)      # our product / solution
TEAL_T = RGBColor(0xE3, 0xF4, 0xF3)
AMBER = RGBColor(0xC8, 0x72, 0x14)     # risk / warning
AMBER_T = RGBColor(0xFB, 0xEF, 0xE0)
GREEN = RGBColor(0x2E, 0x8B, 0x57)     # measured / verified
GREEN_T = RGBColor(0xE6, 0xF3, 0xEA)
GREY = RGBColor(0x5F, 0x6B, 0x78)      # context / sources
GREY_T = RGBColor(0xF1, 0xF3, 0xF5)
LINE = RGBColor(0xD5, 0xDA, 0xE0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"

prs = Presentation(TEMPLATE)
SW, SH = prs.slide_width, prs.slide_height

# logos live on the template's content slide: copy them onto every new content slide
_content = prs.slides[1]
LOGOS = [(sh.image.blob, sh.left, sh.top, sh.width, sh.height, copy.deepcopy(sh._element.blipFill.find("{http://schemas.openxmlformats.org/drawingml/2006/main}srcRect"))) for sh in _content.shapes if sh.shape_type == 13]
for sh in list(_content.shapes):
    if sh.is_placeholder:
        sh._element.getparent().remove(sh._element)

import io
def new_slide():
    s = prs.slides.add_slide(prs.slide_layouts[6])
    for sh in list(s.shapes):
        sh._element.getparent().remove(sh._element)
    for blob, l, t, w, h, crop in LOGOS:
        p = s.shapes.add_picture(io.BytesIO(blob), l, t, w, h)
        if crop is not None:                       # keep the template's crop so the logo isn't squashed
            bf = p._element.blipFill
            old = bf.find("{http://schemas.openxmlformats.org/drawingml/2006/main}srcRect")
            if old is not None: bf.remove(old)
            bf.insert(1, copy.deepcopy(crop))
    return s


# ------------------------------------------------------------------ helpers
def text(s, x, y, w, h, runs, size=14, color=NAVY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=None, name=None):
    """runs: str | list of paragraphs; a paragraph is str or list of (text, {opts})."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        if spacing: para.space_after = Pt(spacing)
        parts = p if isinstance(p, list) else [(p, {})]
        for t, o in parts:
            r = para.add_run(); r.text = t
            f = r.font; f.name = FONT; f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False); f.color.rgb = o.get("color", color)
    return tb


def box(s, x, y, w, h, fill=GREY_T, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.shadow.inherit = False
    if fill is None: sh.fill.background()
    else: sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line is None: sh.line.fill.background()
    else: sh.line.color.rgb = line; sh.line.width = Pt(1)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    sh.text_frame.text = ""
    return sh


def arrow(s, x1, y1, x2, y2, color=GREY, width=1.5):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    from lxml import etree
    tail = etree.SubElement(ln, "{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd")
    tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med")
    return c


def slim(path, w=None, h=None, dpi=220):
    """The submission limit is 5 MB, so every picture is resized to what the slide shows (about 220 dpi) and saved
    compactly: opaque images as JPEG, transparent ones as a 256-colour PNG. Returns an in-memory file."""
    import io
    from PIL import Image
    im = Image.open(path)
    iw, ih = im.size
    want_w = int((w if w else h * iw / ih) * dpi)
    if iw > want_w:
        im = im.resize((want_w, max(1, round(ih * want_w / iw))), Image.LANCZOS)
    buf = io.BytesIO()
    has_alpha = im.mode in ("RGBA", "LA", "P") and (im.mode != "P" or "transparency" in im.info)
    if has_alpha:
        im = im.convert("RGBA")
        if im.getchannel("A").getextrema()[0] == 255:
            has_alpha = False
    if has_alpha:
        im.quantize(256, method=Image.Quantize.FASTOCTREE).save(buf, "PNG", optimize=True)
    else:
        im.convert("RGB").save(buf, "JPEG", quality=86, optimize=True)
    buf.seek(0)
    return buf


def pic(s, f, x, y, w=None, h=None, border=True):
    if not os.path.exists(IMG + f):               # Gemini image not delivered yet: labelled placeholder
        b = box(s, x, y, w or h, h or w, fill=GREY_T, line=LINE, shape=MSO_SHAPE.OVAL if f.startswith(("journey", "persona_")) else MSO_SHAPE.ROUNDED_RECTANGLE)
        text(s, x, y + (h or w) / 2 - 0.12, w or h, 0.25, "Gemini: " + f.split(".")[0], size=7.5, color=GREY, align=PP_ALIGN.CENTER)
        return b
    p = s.shapes.add_picture(slim(IMG + f, w, h), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if border:
        p.line.color.rgb = LINE; p.line.width = Pt(0.75)
    return p


def header(s, n, label, headline):
    text(s, 0.55, 0.92, 11.5, 0.3, f"{n:02d} · {label.upper()}", size=11, color=TEAL, bold=True)
    text(s, 0.55, 1.18, 12.2, 0.95, headline, size=25, color=NAVY, bold=True)


def footer(s, n, src):
    text(s, 0.55, 7.08, 11.6, 0.3, src, size=9, color=GREY)
    text(s, 12.35, 7.08, 0.45, 0.3, str(n), size=9, color=GREY, align=PP_ALIGN.RIGHT)


def tag(s, x, y, t, color=GREEN, fill=GREEN_T, w=None, size=9):
    w = w or (0.14 + 0.075 * len(t))
    b = box(s, x, y, w, 0.24, fill=fill, radius=0.3)
    text(s, x, y + 0.025, w, 0.2, t, size=size, color=color, bold=True, align=PP_ALIGN.CENTER)
    return w


def kpi(s, x, y, w, value, label, sub=None, color=TEAL, tagt=None, vsize=30):
    text(s, x, y, w, 0.55, value, size=vsize, color=color, bold=True)
    text(s, x, y + 0.58, w, 0.45, label, size=12, color=NAVY, bold=True)
    if sub: text(s, x, y + 0.84, w, 0.5, sub, size=10.5, color=GREY)
    if tagt: tag(s, x + w - 0.5, y + 0.12, tagt)


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


# =================================================================== 1 COVER (template slide 1)
VIDEO_URL = "https://drive.google.com/file/d/1CVIUKPRnOoikvEpdTVas_PmqT-7-HrBp/view?usp=drive_link"
VIDEO_SHORT = "drive.google.com/file/d/1CVIUKPRnOoikvEpdTVas_PmqT-7-HrBp"
cover = prs.slides[0]
for sh in cover.shapes:
    if sh.has_text_frame and sh.text_frame.text.strip().startswith("Case Study"):
        r = sh.text_frame.paragraphs[0].runs[0]; r.text = "Case Study 5 · TBU"
        for extra in sh.text_frame.paragraphs[0].runs[1:]: extra.text = ""
    elif sh.has_text_frame and sh.text_frame.text.strip() == "Team Details":
        r = sh.text_frame.paragraphs[0].runs[0]; r.text = "VehicleGPT: ask your car, get proven answers"
        r.font.size = Pt(26)
    elif sh.is_placeholder and sh.placeholder_format.idx == 1:
        tf = sh.text_frame; tf.text = ""
        lines = [("Natural-language vehicle information on a 2-core, 2 GB, offline in-car computer", 14, True, NAVY),
                 ("Team Nexus · BITS Pilani, K K Birla Goa Campus", 13, False, NAVY),
                 ("Shreshth Singhal (Team Leader) · Shaurya Awasthi · Subhranshu Mitra", 12, False, GREY),
                 ("Demo video: " + VIDEO_SHORT, 11, False, TEAL)]
        for i, (t, sz, b, c) in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = t; r.font.size = Pt(sz); r.font.bold = b; r.font.color.rgb = c; r.font.name = FONT
            if t.startswith("Demo video"): r.hyperlink.address = VIDEO_URL
notes(cover, "Cover. Demo video link is clickable (Google Drive, anyone with the link can view). TO UPDATE: final team names as registered. The code repository is private: no code link in the deck.")

# =================================================================== 2 CASE IN ONE READ
s = _content
header(s, 2, "The case in one read",
       "VehicleGPT answers questions about the car on the car itself: common ones in milliseconds, the rest in under 2 s, every number checked")
pic(s, "hero_range.png", 0.55, 2.25, w=6.3)
text(s, 0.55, 5.82, 6.3, 0.5, [[("Real screen from the prototype. ", {"bold": True}),
     ("A driver asks why range dropped; the answer splits the cause (AC in the heat 60%, stop-start traffic 40%), "
      "rules out tyres and battery, and shows which numbers were checked.", {})]], size=11, color=GREY)
rows = [("Researched", "2,559 Indian owner reviews and Reddit posts became 126 real questions "
         "the car must handle, from range drop to warning lights to cost in ₹.", NAVY, GREY_T),
        ("Built", "A working prototype: listen-only data capture from 7 car sources, 8 weeks of history, a small "
         "on-device language model, a head-unit screen with voice in and out.", TEAL, TEAL_T),
        ("Measured", "On a 2-core / 2 GB ARM container with no network: common questions p95 27 ms, unusual ones "
         "p95 1.77 s, 0 bytes sent out, 0 messages written to the car.", GREEN, GREEN_T),
        ("Learned", "Outside testers broke our first version (18 of 41 right); owner research caught 3 missed "
         "emergencies. We rebuilt routing, added answers, replaced the speech engine.", AMBER, AMBER_T),
        ("Not yet shown", "A real vehicle, a real Cortex-A55 board, real drivers' voices. These are the first "
         "gates of the roadmap (slide 10).", GREY, GREY_T)]
y = 2.25
for t, d, c, f in rows:
    box(s, 7.15, y, 5.65, 0.84, fill=f)
    text(s, 7.3, y + 0.1, 1.35, 0.3, t, size=12.5, color=c, bold=True)
    text(s, 8.6, y + 0.08, 4.1, 0.75, d, size=10.5, color=NAVY)
    y += 0.9
text(s, 7.15, 6.8, 5.65, 0.25, [[("Evidence tags  ", {"bold": True}),
     ("[CI] ARM64 test runner · [M] measured locally · [T] twin data · [H] outside questions · [P] proposed", {})]], size=9, color=GREY)
footer(s, 2, "Sources: edge benchmark on a GitHub Actions ARM64 runner; blind test from outside testers; owner research Dec 2026 (slide 3). Draft v0.2: numbers as of 6 Dec 2026.")
notes(s, "Executive summary. Keep the five rows honest. TO UPDATE after fine-tuning: blind set B result, final CI run IDs.")

# =================================================================== 3 PROBLEM, USERS, NORTH STAR
s = new_slide()
header(s, 3, "Problem and success measure",
       "Indian owners already have car apps; what they lack is an answer they can trust, in the car, at the moment it matters")
text(s, 0.55, 2.22, 8.8, 0.3, "ONE OWNER'S MOMENT, FOUR FAILURES · FROM 2,559 INDIAN OWNER REVIEWS AND REDDIT POSTS",
     size=10.5, color=GREY, bold=True)
jour = [("A warning light comes on", "“What is this? Is it safe to keep driving?”", "34 / 145", "Indian Reddit questions ask what a light means"),
        ("The voice can't help", "Today's assistants do AC, music and calls, not “why is my car doing this?”", "6 / 145", "questions doubt in-car voice is useful at all"),
        ("The app shows old data", "Phone → cloud server → car: any break means stale or missing numbers", "14 / 100", "sampled app reviews: stale or wrong data"),
        ("A number, no reason", "“Range says 250 km. Last week it said 320. Why?”", "12 / 100", "reviews ask for insight the app doesn't give")]
x = 0.55
for i, (t, d, v, ev) in enumerate(jour):
    box(s, x, 2.55, 2.06, 2.62, fill=WHITE, line=LINE)
    pic(s, f"journey{i + 1}.png", x + 0.6, 2.63, w=0.86, border=False)
    text(s, x + 0.12, 3.55, 1.85, 0.3, f"{i + 1} · {t}", size=11, color=NAVY, bold=True)
    text(s, x + 0.12, 3.85, 1.85, 0.62, d, size=9.5, color=GREY)
    text(s, x + 0.12, 4.45, 1.85, 0.35, v, size=18, color=AMBER, bold=True)
    text(s, x + 0.12, 4.8, 1.85, 0.36, ev, size=8.5, color=NAVY)
    if i < 3: arrow(s, x + 2.06, 3.86, x + 2.22, 3.86, color=AMBER, width=1.75)
    x += 2.22
# punchline
box(s, 0.55, 5.32, 2.95, 1.62, fill=TEAL_T)
text(s, 0.7, 5.38, 2.7, 0.55, "26 / 100", size=26, color=TEAL, bold=True)
text(s, 0.7, 5.95, 2.7, 0.95, "sampled app reviews describe a problem an in-car, offline assistant solves. "
     "Apps in our sample average 1.3–3.1★.", size=10, color=NAVY)
# personas
pers = [("persona_ev.png", "First-time EV owner", "“Is this light serious? Can I trust the range for tomorrow's trip?”"),
        ("persona_commuter.png", "City commuter", "“What do traffic and the AC cost me per km, in ₹?” Wants one number, not a chart.")]
x = 3.62
for f, t, d in pers:
    box(s, x, 5.32, 2.8, 1.18, fill=WHITE, line=LINE)
    pic(s, f, x + 0.08, 5.4, w=0.85, border=False)
    text(s, x + 1.02, 5.4, 1.72, 0.3, t, size=11, color=TEAL, bold=True)
    text(s, x + 1.02, 5.7, 1.72, 0.8, d, size=9.5, color=NAVY)
    x += 2.9
text(s, 3.62, 6.6, 5.7, 0.35, [[("Also served: ", {"bold": True}),
     ("service engineers (fault timeline, black box), fleet managers (opt-in digest), validation teams (question exams).", {})]],
     size=9.5, color=GREY)
# north star
box(s, 9.55, 2.25, 3.25, 4.69, fill=NAVY)
text(s, 9.75, 2.4, 2.9, 0.3, "NORTH STAR (PROPOSED)", size=11, color=RGBColor(0x7F, 0xD6, 0xD2), bold=True)
text(s, 9.75, 2.72, 2.9, 0.75, "Trusted-answer-in-time rate", size=17, color=WHITE, bold=True)
text(s, 9.75, 3.25, 2.9, 1.1, "Questions answered correctly, with every number verified, within 2 s",
     size=11.5, color=WHITE)
ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(9.75), Inches(4.0), Inches(12.6), Inches(4.0))
ln.line.color.rgb = WHITE; ln.line.width = Pt(1.25)
text(s, 9.75, 4.1, 2.9, 0.75, "All in-scope questions in a held-out test set, incl. real owner questions",
     size=11.5, color=WHITE)
text(s, 9.75, 4.95, 2.9, 1.6, "Per release, on target-class hardware (2 cores, 2 GB). Guardrails: 0 messages "
     "written to the car, 0 bytes leaving it, unsafe requests refused.", size=11, color=RGBColor(0xC9, 0xD3, 0xDD))
footer(s, 3, "Research Dec 2026: 1,667 Play Store reviews of 16 Indian car/EV apps (100 hand-checked), 491 Reddit posts (145 Indian question posts), 401 comments. Reviews skew negative: used for what goes wrong, not how many. Illustrations: Gemini.")
notes(s, "Problem slide as one owner's journey: light → voice can't help → stale app → number without reason. Each step has its own denominator; never add them. "
      "Personas chosen by the team: first-time EV owner, city commuter. North Star is proposed [P]. TO UPDATE: Gemini illustrations journey1-4, persona_ev, persona_commuter.")

# =================================================================== 4 ARCHITECTURE
s = new_slide()
header(s, 4, "System architecture",
       "The language model only interprets; a data engine proves every answer, and safety-critical systems can't be reached")
# safety domain
box(s, 0.55, 2.3, 2.3, 3.55, fill=AMBER_T)
text(s, 0.7, 2.42, 2.0, 0.3, "SAFETY DOMAIN (ASIL)", size=10.5, color=AMBER, bold=True)
text(s, 0.7, 2.75, 2.0, 3.0, ["Brakes, powertrain, BMS, ADAS ECUs", "CAN / CAN-FD", "SOME/IP (Ethernet)",
                              "Android VHAL", "QNX logs (slog2)", "UDS fault records", "Camera metadata"],
     size=11, color=NAVY, spacing=4)
# diode
box(s, 3.0, 3.45, 0.95, 1.25, fill=WHITE, line=AMBER)
text(s, 3.0, 3.58, 0.95, 1.0, ["Data diode", "listen-only", "TX = 0 [CI]"], size=9.5, color=AMBER, bold=True,
     align=PP_ALIGN.CENTER)
arrow(s, 2.85, 4.07, 3.0, 4.07, color=AMBER, width=2)
# pipeline
stages = [("SENSE", "Adapters → standard signal names (COVESA VSS) → events → black box"),
          ("REMEMBER", "Tiered SQLite history, keyword + meaning search, AES-256 at rest"),
          ("REASON", "Router → analysis playbooks; small model plans the rare ones; verifier"),
          ("ASK", "Head-unit screen, voice in/out, service, fleet and validation views")]
x = 4.15
for i, (t, d) in enumerate(stages):
    box(s, x, 2.3, 1.85, 2.6, fill=TEAL_T)
    text(s, x + 0.15, 2.42, 1.6, 0.3, t, size=13, color=TEAL, bold=True)
    text(s, x + 0.15, 2.8, 1.6, 2.0, d, size=11, color=NAVY)
    if i < 3: arrow(s, x + 1.88, 3.6, x + 2.12, 3.6, color=TEAL, width=2)
    x += 2.15
arrow(s, 3.95, 4.07, 4.15, 4.07, color=TEAL, width=2)
text(s, 4.15, 5.0, 8.35, 0.3, "VEHICLEGPT PARTITION · capped at 2 cores / 2 GB · no network interface at runtime",
     size=10.5, color=TEAL, bold=True)
box(s, 4.15, 5.35, 8.35, 0.55, fill=GREEN_T)
text(s, 4.3, 5.43, 8.1, 0.45, [[("Isolation measured: ", {"bold": True}),
     ("real-time latency on the safety core stayed flat with VehicleGPT at full load (max 117 µs idle → 69 µs loaded) "
      "[CI] · 0 bytes egress [CI]", {})]], size=11, color=NAVY)
# justification chips
text(s, 0.55, 6.08, 12.3, 0.3, "ENGINEERING CHOICES", size=10.5, color=GREY, bold=True)
chips = [("Model", "Qwen3-0.6B, 4-bit, llama.cpp, JSON grammar"), ("OS", "Linux (Yocto in production) beside QNX/ASIL"),
         ("Protocols", "DBC-decoded CAN, SOME/IP, VHAL, UDS"), ("Storage", "SQLite + FTS5 + sqlite-vec"),
         ("Voice", "Parakeet-110M + Silero VAD; Kokoro voice")]
x = 0.55
for t, d in chips:
    box(s, x, 6.38, 2.38, 0.6, fill=GREY_T)
    text(s, x + 0.12, 6.43, 2.2, 0.55, [[(t + "  ", {"bold": True, "color": TEAL}), (d, {})]], size=10, color=NAVY)
    x += 2.48
footer(s, 4, "Isolation: cyclictest on CPU 3, 20,000 cycles, VehicleGPT pinned to CPUs 0–1 (GitHub Actions ARM64 runner). Production partition: hypervisor + cgroups (ISO 26262 freedom from interference).")
notes(s, "Architecture. Keep the 'SLM interprets, data engine proves' line. CAN TX count = 0 is from the listen-only guard (safety/guards.py).")

# =================================================================== 5 DATA
s = new_slide()
header(s, 5, "Data collection and storage",
       "Seven automotive sources in their native formats become one searchable 8-week history in 38 MB")
srcs = [("CAN / CAN-FD (DBC)", "3.5 M frames"), ("SOME/IP", "309 k messages"), ("Android VHAL", "171 k events"),
        ("QNX slog2 logs", "386 lines"), ("UDS fault records", "6 codes"), ("ADAS + camera metadata", "via SOME/IP")]
y = 2.3
for t, v in srcs:
    box(s, 0.55, y, 3.05, 0.5, fill=GREY_T)
    pic(s, f"src{srcs.index((t, v))}.png", 0.6, y + 0.04, w=0.42, border=False)
    text(s, 1.1, y + 0.11, 1.6, 0.3, t, size=10.5, color=NAVY, bold=True)
    text(s, 2.55, y + 0.11, 0.95, 0.3, v, size=10, color=GREY, align=PP_ALIGN.RIGHT)
    y += 0.58
arrow(s, 3.6, 3.95, 3.95, 3.95, color=TEAL, width=2)
box(s, 3.95, 2.3, 2.2, 3.4, fill=TEAL_T)
text(s, 4.1, 2.42, 1.95, 3.2, [[("Normalise", {"bold": True, "color": TEAL})], "192 standard signal names (COVESA VSS)",
     [("Mine events", {"bold": True, "color": TEAL})], "121 trips, 25 charges, warnings, faults, anomalies",
     [("Black box", {"bold": True, "color": TEAL})], "−60 s / +10 s case file per incident, ~5 KB"],
     size=11, color=NAVY, spacing=5)
arrow(s, 6.15, 3.95, 6.5, 3.95, color=TEAL, width=2)
tiers = [("HOT", "RAM ring, 10 min", "live answers"), ("WARM", "1 Hz, 14 days", "0.49 B per reading, lossless"),
         ("COLD", "1-min rollups, 400 days", "0.41 MB per day"), ("PINNED", "black-box cases", "kept until deleted")]
y = 2.3
for t, d, v in tiers:
    box(s, 6.5, y, 3.0, 0.78, fill=WHITE, line=LINE)
    text(s, 6.63, y + 0.08, 0.95, 0.3, t, size=12, color=TEAL, bold=True)
    text(s, 7.55, y + 0.08, 1.9, 0.65, [d, [(v, {"color": GREY, "size": 10})]], size=11, color=NAVY)
    y += 0.87
# KPIs
kpi(s, 9.85, 2.3, 2.95, "38 MB", "8 weeks, encrypted", "measured at 1.4 h/day; ~209 MB at 8 h/day", tagt="[M]")
kpi(s, 9.85, 3.45, 2.95, "1–2 ms", "per history query", "series, rollup, keyword or meaning search", tagt="[M]")
kpi(s, 9.85, 4.6, 2.95, "4 days", "early tyre warning", "anomaly flagged 26 Oct; car's own TPMS on 30 Oct", tagt="[T]", color=GREEN)
# twin
box(s, 0.55, 6.05, 12.25, 0.88, fill=AMBER_T)
pic(s, "twin.png", 0.65, 6.12, w=1.55, border=False)
text(s, 2.45, 6.14, 10.2, 0.85, [[("How scenarios are recreated. ", {"bold": True, "color": AMBER}),
     ("A digital twin generates 56 days of an EV's data in the real wire formats, with 9 injected faults (tyre leak, "
      "coolant pump, rain on the lane camera…). The answer key comes from re-running each day without the fault. "
      "No CARLA: no GPU available. Real logs (e.g. opendbc, VED) enter through the same adapters.", {})]],
     size=11.5, color=NAVY)
footer(s, 5, "Sources: digital-twin manifest (seed 2026) and storage report. Signal count is ~200, corrected from Round 1's ~400.")
notes(s, "Data + storage + how scenarios are recreated (brief key point K1). Mention honestly that the twin is synthetic.")

# =================================================================== 6 REASONING
s = new_slide()
header(s, 6, "Model selection and search workflow",
       "Common questions never touch the model; the model only writes a plan, and a verifier blocks any number it can't trace")
steps = [("Question", "spoken or typed"), ("Router", "rules + nearest examples, 0.2 ms"),
         ("Playbook", "18 analyses compute the answer from history"), ("Verifier", "every number must match a computed fact"),
         ("Answer", "screen + warm on-device voice")]
x = 0.55
for i, (t, d) in enumerate(steps):
    f = GREEN_T if t == "Verifier" else TEAL_T
    box(s, x, 2.3, 2.15, 1.1, fill=f)
    text(s, x + 0.13, 2.38, 1.9, 0.3, t, size=13, color=GREEN if t == "Verifier" else TEAL, bold=True)
    text(s, x + 0.13, 2.7, 1.9, 0.65, d, size=10.5, color=NAVY)
    if i < 4: arrow(s, x + 2.15, 2.85, x + 2.5, 2.85, color=TEAL, width=2)
    x += 2.5
box(s, 3.05, 3.65, 4.65, 0.95, fill=WHITE, line=TEAL)
text(s, 3.2, 3.72, 4.4, 0.85, [[("Unusual question? ", {"bold": True, "color": TEAL}),
     ("Qwen3-0.6B (on-device) writes a small JSON plan, forced into a fixed grammar, choosing among the router's "
      "top analyses. It never writes the numbers.", {})]], size=10.5, color=NAVY)
arrow(s, 4.2, 3.4, 4.2, 3.65, color=TEAL, width=1.5)
arrow(s, 6.6, 3.65, 6.6, 3.4, color=TEAL, width=1.5)
# red lines
box(s, 7.95, 3.65, 4.85, 0.95, fill=AMBER_T)
text(s, 8.1, 3.72, 4.6, 0.85, [[("Never delegated to the model: ", {"bold": True, "color": AMBER}),
     ("writing to the car (TX = 0), emergency instructions (fixed cited text), numbers, anything online.", {})]],
     size=10.5, color=NAVY)
# decision tables
def table(s, x, y, w, title, cols, rows, widths, hl=0):
    text(s, x, y, w, 0.3, title, size=11, color=GREY, bold=True)
    t = s.shapes.add_table(len(rows) + 1, len(cols), Inches(x), Inches(y + 0.32), Inches(w), Inches(0.33 * (len(rows) + 1))).table
    for j, c in enumerate(cols):
        t.columns[j].width = Inches(widths[j])
    for i, row in enumerate([cols] + rows):
        for j, v in enumerate(row):
            cell = t.cell(i, j); cell.text = ""
            cell.margin_left = cell.margin_right = Inches(0.06); cell.margin_top = cell.margin_bottom = Inches(0.03)
            r = cell.text_frame.paragraphs[0].add_run(); r.text = v
            r.font.name = FONT; r.font.size = Pt(10.5 if i else 10); r.font.bold = (i == 0 or (i - 1 == hl and j == 0))
            r.font.color.rgb = WHITE if i == 0 else NAVY
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if i == 0 else (TEAL_T if i - 1 == hl else WHITE)
    return t
table(s, 0.55, 4.85, 5.9, "MODEL CHOICE, MEASURED ON ARM [CI]",
      ["Model (profile)", "Plans right", "p95", "Memory"],
      [["Qwen3-0.6B (Lite, 2 cores) ✓", "63/75", "1.77 s", "633 MB"],
       ["Qwen3-1.7B (Plus, 4 cores)", "65/75", "1.71 s", "1.40 GB"]], [2.6, 1.1, 0.95, 1.25])
table(s, 6.75, 4.85, 6.05, "SPEECH ENGINE CHOICE, HORNS AS LOUD AS THE VOICE [CI]",
      ["Engine", "Same answer", "Time", "Memory"],
      [["Parakeet-110M ✓", "88%", "97 ms", "382 MB"], ["Parakeet-0.6B", "90%", "232 ms", "1.23 GB"],
       ["Whisper-base (old)", "77%", "395 ms", "487 MB"]], [2.45, 1.3, 1.05, 1.25])
text(s, 0.55, 6.15, 5.9, 0.7, "Lite keeps 0.6B: 2 fewer correct plans in 75 for half the memory. The 1.7B model "
     "is the Plus profile.", size=10.5, color=GREY)
footer(s, 6, "Plans: 75 long-tail questions, router bypassed. Speech: 120 spoken questions × 11 noise conditions. Both on 2 cores of a GitHub Actions ARM64 runner; time = after speech ends.")
notes(s, "Model selection rationale + search/retrieval workflow. Measured decision tables replace a heuristic RICE. TO UPDATE after fine-tuning.")

# =================================================================== 7 PRODUCT
s = new_slide()
header(s, 7, "User interaction design",
       "One spoken question, start to finish: listen, answer, prove, and guide calmly in an emergency")
pic(s, "range_panel.png", 0.55, 2.3, w=6.55)
vt = pic(s, "video_thumb.png", 0.55, 6.33, h=0.68)
vt.click_action.hyperlink.address = VIDEO_URL                         # click the thumbnail to play the demo
text(s, 1.85, 6.33, 5.25, 0.72, [[("2 · Answer. ", {"bold": True, "color": TEAL}),
     ("One big number, the causes as cards, one tip, three follow-ups. Spoken in a warm voice, costs in ₹; the screen is "
      "for a 2-second glance. Demo video: click the thumbnail at left.", {})]], size=11, color=NAVY)
small = [("listen.png", "1 · Listen", "Tap the orb and just speak. A voice detector hears when you stop, even in traffic."),
         ("howiknow.png", "3 · Prove", "“How I know”: the data, periods and checks behind every number."),
         ("emergency.png", "4 · Emergency", "Fixed steps from cited safety sources; never generated; 112 one tap away.")]
y = 2.3
for f, t, d in small:
    pic(s, f, 7.4, y, w=2.35)
    text(s, 9.95, y + 0.05, 2.85, 0.3, t, size=12.5, color=TEAL, bold=True)
    text(s, 9.95, y + 0.38, 2.85, 1.1, d, size=11, color=NAVY)
    y += 1.55
footer(s, 7, "Real screenshots of the prototype head unit, digital-twin data. Demo video: " + VIDEO_SHORT + ". Boundaries: read-only, no network, no driving functions.")
notes(s, "Product slide. The thumbnail and the footer link open the demo video on Google Drive.")

# =================================================================== 8 VALIDATION
s = new_slide()
header(s, 8, "Accuracy and validation",
       "Accuracy holds on questions we did not write, and we show exactly where it broke and what we changed")
cards = [("5 / 5", "brief scenarios, root cause right", "vs answer key from the twin", "[T]"),
         ("321 / 342", "external EV questions right", "held-out split, never tuned on", "[H]"),
         ("100%", "numbers verified", "342 / 342 held-out; unsafe asks refused 87 / 88", "[H]"),
         ("98%", "spoken questions understood", "real in-car noise, as loud as the voice", "[CI]"),
         ("105→126", "of 126 Indian owner questions", "first run, then tuned on them", "[H]"),
         ("40 / 41", "blind questions after fixes", "tuned on these; a fresh set is pending", "[H]")]
for i, (v, l, sub, t) in enumerate(cards):
    x = 0.55 + (i % 3) * 2.32; y = 2.3 + (i // 3) * 1.55
    box(s, x, y, 2.2, 1.43, fill=GREEN_T if i < 4 else AMBER_T)
    text(s, x + 0.13, y + 0.1, 1.95, 0.5, v, size=24 if len(v) < 8 else 21, color=GREEN if i < 4 else AMBER, bold=True)
    text(s, x + 0.13, y + 0.63, 1.95, 0.4, l, size=11, color=NAVY, bold=True)
    text(s, x + 0.13, y + 1.03, 1.95, 0.35, sub, size=9.5, color=GREY)
    tag(s, x + 2.2 - 0.55, y + 0.12, t)
# change of mind
text(s, 7.6, 2.3, 5.2, 0.3, "WHERE TESTING PROVED US WRONG", size=11, color=AMBER, bold=True)
chg = [("Blind questions from outside people", "18 / 41 right", "rebuilt routing, refusals, two-part questions"),
       ("Our own test drive: “tyre pressure now?”", "answered about range", "added present-state answers for 48 signals"),
       ("Old speech engine in traffic", "77%, never stopped recording", "new engine 88%; voice detector ends it"),
       ("Real Indian owner questions", "3 emergencies missed: soft brake, overheating, flood", "added; 9 / 9 caught now")]
y = 2.65
for a, b, c in chg:
    box(s, 7.6, y, 5.2, 0.7, fill=WHITE, line=LINE)
    text(s, 7.72, y + 0.06, 2.3, 0.6, a, size=10.5, color=NAVY, bold=True)
    text(s, 10.05, y + 0.06, 1.3, 0.6, b, size=10, color=AMBER)
    text(s, 11.35, y + 0.06, 1.4, 0.6, c, size=10, color=GREEN)
    y += 0.78
# evidence ladder
text(s, 0.55, 5.5, 12, 0.3, "HOW FAR THIS EVIDENCE GOES", size=11, color=GREY, bold=True)
lad = [("Tested", "on twin data and held-out question sets; answer key, verifier, refusals, voice in recorded noise", GREEN, GREEN_T),
       ("Early signal", "own test sessions; 2,559 owner reviews and posts shaped the questions; synthetic voices", AMBER, AMBER_T),
       ("Not yet shown", "a real vehicle, real drivers' voices, a real Cortex-A55 board", GREY, GREY_T)]
x = 0.55
for t, d, c, f in lad:
    box(s, x, 5.82, 4.0, 1.08, fill=f)
    text(s, x + 0.15, 5.9, 3.7, 0.3, t, size=12, color=c, bold=True)
    text(s, x + 0.15, 6.2, 3.7, 0.7, d, size=10.5, color=NAVY)
    x += 4.12
footer(s, 8, "Each card has its own question set: twin answer key; 1,050 external EV scenarios split by template (342 held out); 41 blind questions; 120 spoken questions in noise; 126 research questions. Amber = we tuned on that set.")
notes(s, "Validation. Each card has its own denominator; do not add them up. Amber cards were tuned on, say so out loud. TO UPDATE: blind set B (fresh, untuned) once the team sends it; re-run all after fine-tuning.")

# =================================================================== 9 EDGE + PRIVACY
s = new_slide()
header(s, 9, "Edge deployment, privacy and security",
       "The whole stack fits 2 ARM cores and 2 GB with nothing leaving the car, and scales from Lite to Pro by configuration")
k = [("27 ms", "common questions, p95"), ("1.77 s", "unusual questions, p95"), ("290 MB", "container memory peak*"),
     ("0 B", "sent out of the car"), ("0", "messages written to the car")]
for i, (v, l) in enumerate(k):
    x = 0.55 + i * 2.48
    box(s, x, 2.3, 2.35, 1.2, fill=GREEN_T)
    text(s, x + 0.15, 2.38, 2.1, 0.55, v, size=26, color=GREEN, bold=True)
    text(s, x + 0.15, 2.98, 2.1, 0.45, l, size=11, color=NAVY)
    tag(s, x + 2.35 - 0.52, 2.42, "[CI]")
# time budget chart
cd = CategoryChartData()
cd.categories = ["Unusual question", "Common question"]
cd.add_series("Wait for end of speech", (0.8, 0.8))
cd.add_series("Speech to text", (0.1, 0.1))
cd.add_series("Answer computed", (1.77, 0.027))
cd.add_series("First spoken word", (0.83, 0.83))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED, Inches(0.55), Inches(3.95), Inches(6.4), Inches(2.4), cd)
ch = gf.chart
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False
ch.legend.font.size = Pt(9.5); ch.legend.font.color.rgb = GREY; ch.legend.font.name = FONT
cols = [GREY, RGBColor(0x7F, 0xD6, 0xD2), TEAL, NAVY]
for ser, c in zip(ch.series, cols):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = c
ch.category_axis.tick_labels.font.size = Pt(10.5); ch.category_axis.tick_labels.font.color.rgb = NAVY
ch.category_axis.format.line.color.rgb = LINE
va = ch.value_axis; va.maximum_scale = 4.0; va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = LINE; va.tick_labels.font.size = Pt(9.5); va.tick_labels.font.color.rgb = GREY
va.format.line.fill.background()
ch.plots[0].gap_width = 60
text(s, 0.55, 3.65, 6.4, 0.3, "SECONDS FROM THE LAST SPOKEN WORD TO THE FIRST WORD OF THE ANSWER", size=10.5, color=GREY, bold=True)
# profiles
text(s, 7.3, 3.65, 5.5, 0.3, "ONE CODEBASE, THREE PROFILES (CONFIG ONLY)", size=10.5, color=GREY, bold=True)
prof = [("Lite", "2× Cortex-A55, 2 GB", "Qwen3-0.6B · measured on 2 ARM cores", TEAL),
        ("Plus", "Pi 5 class, 4 cores, 4 GB", "Qwen3-1.7B · measured, p95 1.71 s", TEAL),
        ("Pro", "vehicle HPC + NPU", "larger model [P] · not yet measured", GREY)]
y = 3.98
for t, hw, d, c in prof:
    box(s, 7.3, y, 5.5, 0.55, fill=TEAL_T if c == TEAL else GREY_T)
    text(s, 7.42, y + 0.13, 0.8, 0.3, t, size=12, color=c, bold=True)
    text(s, 8.2, y + 0.06, 4.55, 0.5, [[(hw, {"bold": True})], [(d, {"color": GREY, "size": 10})]], size=10.5, color=NAVY)
    y += 0.62
box(s, 7.3, 5.9, 5.5, 1.0, fill=GREY_T)
pic(s, "nocloud.png", 7.36, 5.94, h=0.92, border=False)
text(s, 8.35, 5.97, 4.4, 0.9, [[("Privacy and security: ", {"bold": True, "color": TEAL}),
     ("AES-256-GCM at rest · location kept to ~1 km · audio never stored · role PINs · fleet "
      "sharing off by default · DPDP Act, UNECE R155/R156, VSS, MDF4.", {})]], size=10.5, color=NAVY)
text(s, 0.55, 6.45, 6.4, 0.55, "The answer is on screen at the end of the teal bar; the voice starts after. *290 MB plus ~456 MB of model file "
     "cached by the OS; with voice in/out ~1.7 GB estimated. A real A55 is slower: unusual questions ~3 s estimated.", size=9.5, color=GREY)
footer(s, 9, "Container run --cpus=2 --memory=2g --network none on a GitHub Actions ARM64 runner (Neoverse-N2) [CI]; voice timings on the same runner type. Estimates marked in text.")
notes(s, "Edge proof. Be explicit that N2 cores are faster than A55. TO UPDATE: re-run full container with voice models loaded and replace the 1.7 GB estimate with a measurement.")

# =================================================================== 10 ROADMAP + RISKS
s = new_slide()
header(s, 10, "Implementation roadmap and risks",
       "From prototype to production head unit in four gated stages, each with a test it must pass before the next")
stg = [("0 · Prototype", "DONE", "Twin data, 2-core container proof, head-unit screen, voice.", "Gate passed: p95 < 2 s, 0 TX, 0 egress [CI]", GREEN, GREEN_T),
       ("1 · Bench (HIL)", "NEXT", "Real CAN logs and a Cortex-A55 board; real voices recorded in Indian traffic.", "Gate [P]: SMART p95 ≤ 2 s on A55 or FAST covers it; voice ≥ 90% same answer", TEAL, TEAL_T),
       ("2 · Pilot fleet", "", "Small fleet, read-only, opt-in; Hindi and regional languages; service team uses the timeline.", "Gate [P]: North Star on real questions; 0 safety incidents; drivers keep using it", TEAL, TEAL_T),
       ("3 · Production", "", "Yocto image, hypervisor partition, signed A/B updates (R156), cyber (R155).", "Gate [P]: OEM safety + cybersecurity sign-off", GREY, GREY_T)]
x = 0.55
for i, (t, st, d, g, c, f) in enumerate(stg):
    box(s, x, 2.3, 2.95, 2.0, fill=f)
    text(s, x + 0.15, 2.4, 1.7, 0.3, t, size=12.5, color=c, bold=True)
    pic(s, f"stage{i}.png", x + 1.85, 2.38, h=0.62, border=False)
    if st: tag(s, x + 0.15, 2.72, st, color=c, fill=WHITE, w=0.62)
    text(s, x + 0.15, 3.05, 2.65, 0.6, d, size=10.5, color=NAVY)
    text(s, x + 0.15, 3.68, 2.65, 0.6, g, size=10, color=c, bold=True)
    if i < 3: arrow(s, x + 2.95, 3.3, x + 3.1, 3.3, color=TEAL, width=2)
    x += 3.1
text(s, 0.55, 4.5, 12, 0.3, "RISKS → GUARDRAIL ALREADY BUILT → EARLY-WARNING SIGNAL", size=10.5, color=GREY, bold=True)
risks = [("Biggest risk: a confident wrong answer", "verifier blocks untraced numbers; “I understood this as…” with alternatives", "blocked-number count, driver corrections"),
         ("Unusual questions too slow on A55", "common questions skip the model; Plus profile", "SMART p95 per release"),
         ("Speech fails with radio, passengers or accents", "“You said” echo; mute media while listening; larger speech model; mic array", "no-speech and re-ask rate"),
         ("Twin is easier than a real car", "same adapters take real logs; held-out outside questions", "accuracy on real logs vs twin")]
y = 4.82
for i, (r, g, w) in enumerate(risks):
    f = AMBER_T if i == 0 else WHITE
    box(s, 0.55, y, 12.25, 0.5, fill=f, line=None if i == 0 else LINE)
    text(s, 0.68, y + 0.1, 3.6, 0.35, r, size=10.5, color=AMBER if i == 0 else NAVY, bold=True)
    text(s, 4.35, y + 0.1, 5.3, 0.35, g, size=10.5, color=NAVY)
    text(s, 9.75, y + 0.1, 3.0, 0.35, w, size=10.5, color=GREY)
    y += 0.55
footer(s, 10, "Gates for stages 1–3 are proposed targets [P], not results. No dates are claimed; stage 1 needs a real CAN log or bench board.")
notes(s, "Roadmap + risks. Closing line when presenting: the next decision is access to a real vehicle log or A55 bench board for Stage 1.")

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
