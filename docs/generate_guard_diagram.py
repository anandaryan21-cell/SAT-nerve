"""Generate the SAT-nerve Guard architecture and decision-gate PDF.

Run with: python work/sat_nerve_guard_diagram.py
Requires reportlab. The output path is next to this script.
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


OUT = Path(__file__).with_name("SAT-nerve_Guard_Paper_Architecture_and_Proposed_Chip.pdf")
W, H = landscape(A4)
NAVY = colors.HexColor("#12243B")
BLUE = colors.HexColor("#225B94")
PALE_BLUE = colors.HexColor("#EAF3FC")
TEAL = colors.HexColor("#087E79")
PALE_TEAL = colors.HexColor("#E9F6F4")
ORANGE = colors.HexColor("#B56515")
PALE_ORANGE = colors.HexColor("#FFF3E6")
GRAY = colors.HexColor("#5A6878")
PALE = colors.HexColor("#F4F6F8")
RED = colors.HexColor("#A33D42")
WHITE = colors.white


def txt(c, x, y, text, size=9, color=NAVY, font="Helvetica"):
    c.setFillColor(color)
    c.setFont(font, size)
    c.drawString(x, y, text)


def right(c, x, y, text, size=8, color=GRAY):
    c.setFillColor(color)
    c.setFont("Helvetica", size)
    c.drawRightString(x, y, text)


def wrap(c, x, top, text, maxw, size=9, leading=12, color=NAVY, font="Helvetica"):
    c.setFillColor(color)
    c.setFont(font, size)
    for line in simpleSplit(text, font, size, maxw):
        c.drawString(x, top, line)
        top -= leading
    return top


def box(c, x, y, w, h, title, body="", fill=PALE_BLUE, border=BLUE, tsize=10, bsize=8):
    c.setFillColor(fill)
    c.setStrokeColor(border)
    c.setLineWidth(1.05)
    c.roundRect(x, y, w, h, 7, fill=1, stroke=1)
    wrap(c, x + 9, y + h - 17, title, w - 18, tsize, 12, border, "Helvetica-Bold")
    if body:
        wrap(c, x + 9, y + h - 38, body, w - 18, bsize, 10.5, NAVY)


def arrow(c, x1, y1, x2, y2, color=GRAY, width=1.5):
    import math

    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)
    a = math.atan2(y2 - y1, x2 - x1)
    p1 = (x2 - 7 * math.cos(a - 0.45), y2 - 7 * math.sin(a - 0.45))
    p2 = (x2 - 7 * math.cos(a + 0.45), y2 - 7 * math.sin(a + 0.45))
    path = c.beginPath()
    path.moveTo(x2, y2)
    path.lineTo(*p1)
    path.lineTo(*p2)
    path.close()
    c.drawPath(path, stroke=0, fill=1)


def badge(c, x, y, label, fill, text_color=WHITE):
    w = stringWidth(label, "Helvetica-Bold", 8) + 15
    c.setFillColor(fill)
    c.roundRect(x, y, w, 16, 8, fill=1, stroke=0)
    txt(c, x + 7.5, y + 5, label, 8, text_color, "Helvetica-Bold")
    return w


def header(c, title, subtitle, page):
    c.setFillColor(NAVY)
    c.rect(0, H - 72, W, 72, fill=1, stroke=0)
    txt(c, 33, H - 33, title, 19, WHITE, "Helvetica-Bold")
    txt(c, 34, H - 52, subtitle, 9.2, colors.HexColor("#CBD8E6"))
    c.setStrokeColor(colors.HexColor("#D8E0E8"))
    c.line(32, 33, W - 32, 33)
    txt(c, 34, 19, "SAT-nerve Guard | architecture decision document | 30 Dec 2026", 7.6, GRAY)
    right(c, W - 34, 19, f"{page} / 4", 7.6)


def section(c, x, y, text, color=BLUE):
    txt(c, x, y, text, 11.5, color, "Helvetica-Bold")


def bullet(c, x, top, text, width, size=9, color=NAVY):
    c.setFillColor(TEAL)
    c.circle(x + 3, top + 3, 2.4, fill=1, stroke=0)
    return wrap(c, x + 13, top, text, width - 13, size, 12, color) - 5


def page_one(c):
    header(c, "1  Published OpsSatNet: complete inference path", "Blue = described in Peng et al. (2026); details marked 'assumed' are from our independent reproduction.", 1)
    badge(c, 34, 486, "PAPER MODEL - SOFTWARE", BLUE)
    txt(c, 248, 491, "One telemetry segment is classified; the paper does not build a chip.", 9, GRAY)

    nodes = [
        (34, 153, "Segment + type ID", "Variable length; one channel; type is magnetometer or photodiode."),
        (200, 143, "Resample", "Linear interpolation by sample index to 256 values. Time spacing is not used."),
        (356, 143, "Normalize", "Per-segment mean and standard deviation; one input channel."),
        (512, 153, "Residual backbone", "Four dilated Conv1D + FiLM blocks; widths 16/32/64/128."),
        (678, 129, "Attention + head", "Time attention, weighted sum, two-layer MLP, sigmoid p."),
    ]
    y, h = 366, 103
    for x, w, title, body in nodes:
        box(c, x, y, w, h, title, body)
    for (x, w, *_), (nx, *_rest) in zip(nodes, nodes[1:]):
        arrow(c, x + w + 3, y + h / 2, nx - 5, y + h / 2)

    box(c, 44, 284, 185, 52, "Type embedding", "Type 0/1 supplies FiLM scale and shift to each block.", PALE_TEAL, TEAL, 9.5, 7.6)
    arrow(c, 145, 338, 145, 361, TEAL)
    c.setStrokeColor(TEAL)
    c.setLineWidth(1.2)
    c.line(229, 310, 590, 310)
    arrow(c, 590, 310, 590, 361, TEAL)
    txt(c, 276, 317, "FiLM conditioning to all 4 backbone blocks", 8, TEAL)

    section(c, 35, 251, "Backbone details")
    xs = [35, 235, 435, 635]
    widths = [16, 32, 64, 128]
    ds = [1, 2, 4, 8]
    for i, x in enumerate(xs):
        box(c, x, 157, 172, 79, f"Block {i+1}  |  {widths[i]} ch", f"Two kernel-7 Conv1D; dilation {ds[i]}; BN, ReLU, FiLM, residual add.", PALE, BLUE, 9.4, 8)
        if i < 3:
            arrow(c, x + 176, 196, xs[i+1] - 5, 196)

    c.setFillColor(PALE_ORANGE)
    c.roundRect(34, 56, W - 68, 82, 7, fill=1, stroke=0)
    section(c, 46, 117, "Training and evaluation (outside inference circuit)", ORANGE)
    wrap(c, 47, 100, "Weighted binary cross-entropy (positive weight about 4), AdamW, cosine learning-rate schedule, batch 64, 60 epochs, five seeds. Final test uses sigmoid probability p >= 0.5; 1 = anomaly, 0 = normal.", W - 95, 8.7, 12)
    wrap(c, 47, 72, "Paper base: 257,746 trainable parameters. Published mean F1 0.960; our audited independent five-seed run F1 0.9495. That is a close baseline, not exact author-code reproduction.", W - 95, 8.5, 11)
    c.showPage()


def page_two(c):
    header(c, "2  Published blocks: what happens inside", "This page expands the residual, FiLM, attention and classifier stages. Dimensions are for OpsSatNet-base.", 2)
    section(c, 35, 492, "A. One residual + FiLM block (repeated four times)")
    box(c, 36, 381, 106, 82, "Input H", "Shape: C_in x 256", PALE_BLUE, BLUE)
    box(c, 185, 381, 136, 82, "Main path 1", "Conv1D k=7, dilation d; BN; ReLU", PALE_BLUE, BLUE)
    box(c, 368, 381, 136, 82, "Main path 2", "Conv1D k=7, dilation d; BN", PALE_BLUE, BLUE)
    box(c, 549, 381, 123, 82, "Type FiLM", "(1+gamma)H + beta", PALE_TEAL, TEAL)
    box(c, 712, 381, 93, 82, "Add + ReLU", "Output", PALE_BLUE, BLUE)
    arrow(c, 145, 422, 179, 422)
    arrow(c, 324, 422, 362, 422)
    arrow(c, 507, 422, 543, 422)
    arrow(c, 676, 422, 706, 422)
    box(c, 186, 293, 180, 54, "Shortcut", "1x1 Conv1D projects C_in to C_out", PALE, BLUE, 9.5, 8)
    c.setStrokeColor(BLUE)
    c.line(142, 403, 155, 403)
    c.line(155, 403, 155, 320)
    arrow(c, 155, 320, 180, 320)
    c.line(369, 320, 758, 320)
    arrow(c, 758, 320, 758, 375)
    box(c, 548, 292, 138, 55, "Type 0 or 1", "Learned gamma, beta per output channel; zero initialized", PALE_TEAL, TEAL, 9.2, 7.5)
    arrow(c, 618, 352, 618, 375, TEAL)

    section(c, 35, 255, "B. Additive time attention and classification")
    nodes = [
        (35, 133, "Feature map", "128 x 256"),
        (210, 134, "Score", "1x1 Conv 128->64; tanh; 1x1 Conv 64->1"),
        (386, 129, "Time softmax", "256 weights sum to 1"),
        (558, 129, "Weighted sum", "128-value vector z"),
        (730, 77, "MLP", "one logit"),
    ]
    for x, w, title, body in nodes:
        box(c, x, 146, w, 81, title, body, PALE_BLUE, BLUE, 9.5, 8)
    for x1, x2 in [(171, 205), (348, 381), (519, 553), (691, 725)]:
        arrow(c, x1, 186, x2, 186)
    box(c, 730, 81, 77, 49, "Sigmoid", "p; threshold 0.5", PALE_BLUE, BLUE, 9, 7.2)
    arrow(c, 769, 141, 769, 135)
    wrap(c, 37, 110, "Our exact classifier hidden width and activation/dropout order are inferred from the parameter count; the paper does not specify them. Attention weights are pooling weights, not proof of why an anomaly occurred.", 665, 8.5, 11, GRAY)
    txt(c, 37, 63, "Inputs lost by published preprocessing: original duration, uneven sampling, and absolute offset/scale.", 8.5, RED)
    c.showPage()


def page_three(c):
    header(c, "3  SAT-nerve Guard: proposed chip architecture", "Teal = new research blocks. Orange = on-chip reliability blocks. Nothing on this page has been validated in silicon.", 3)
    badge(c, 34, 488, "PROPOSAL - TO BUILD AND TEST", TEAL)
    section(c, 35, 457, "Satellite signal path")
    nodes = [
        (34, 135, "Telemetry input", "ADC/digital samples + type; interface to define"),
        (209, 136, "Input check", "Length, type, missing and invalid values; separate status"),
        (385, 139, "Preprocess", "256 positions + normalization; fixed-point candidate"),
        (564, 148, "Detector", "Quantized base/tiny candidate; score p"),
    ]
    for i, (x, w, title, body) in enumerate(nodes):
        box(c, x, 346, w, 86, title, body, PALE_TEAL if i == 1 else PALE_BLUE, TEAL if i == 1 else BLUE, 9.3, 7.6)
    for x1, x2 in [(172, 204), (348, 380), (706, 738)]:
        if x2 < 730:
            arrow(c, x1, 389, x2, 389)
    arrow(c, 527, 389, 558, 389)
    box(c, 746, 346, 62, 86, "Score", "p", PALE_BLUE, BLUE, 9.3, 8)
    arrow(c, 715, 389, 740, 389)

    box(c, 35, 226, 235, 84, "Compact evidence branch - NEW", "A few fixed-point shape/quality statistics from the input. Choose features only on a train-derived validation set.", PALE_TEAL, TEAL, 10, 8.1)
    arrow(c, 102, 343, 102, 316, TEAL)
    box(c, 324, 226, 279, 84, "Alarm verification + calibration - NEW", "Combine p, sensor type, and compact evidence. Set policy on validation data; compare false alarms at matched recall.", PALE_TEAL, TEAL, 10, 8.1)
    arrow(c, 274, 268, 318, 268, TEAL)
    c.setStrokeColor(TEAL)
    c.line(776, 343, 776, 320)
    c.line(776, 320, 464, 320)
    arrow(c, 464, 320, 464, 315, TEAL)
    box(c, 660, 226, 148, 84, "External decision", "Confirmed anomaly / normal / uncertain / invalid input", PALE_TEAL, TEAL, 9.7, 8)
    arrow(c, 609, 268, 654, 268, TEAL)

    section(c, 35, 190, "Chip integrity path: a different failure question")
    box(c, 35, 93, 199, 79, "Critical-state protection - NEW", "Protect detector and verifier weights/state with selective ECC/parity or targeted duplication.", PALE_ORANGE, ORANGE, 9.4, 7.6)
    box(c, 270, 93, 209, 79, "Self-check + watchdog - NEW", "Monitor detector/verifier arithmetic and control progress; add fault-injection test hooks.", PALE_ORANGE, ORANGE, 9.4, 7.6)
    box(c, 515, 93, 290, 79, "Independent health output", "Report internal_fault / degraded mode separately from a satellite anomaly. Avoid trusting a suspect alarm blindly.", PALE_ORANGE, ORANGE, 9.4, 7.6)
    arrow(c, 238, 132, 264, 132, ORANGE)
    arrow(c, 483, 132, 509, 132, ORANGE)
    arrow(c, 418, 220, 418, 178, ORANGE)
    txt(c, 36, 67, "Research claim to test: fewer false alarms at a fixed recall, with measurable chip area, energy and fault coverage.", 8.6, NAVY)
    c.showPage()


def page_four(c):
    header(c, "4  Next steps and proof required", "The author's reply resolves reproduction uncertainty; the improvement and chip work can be planned either way.", 4)
    section(c, 35, 492, "Decision gate 1: settle the software reference")
    box(c, 35, 375, 371, 98, "If the authors reply", "Inspect their code, weights, exact preprocessing, architecture, training schedule and usage license. Diff against our implementation. Rerun the unchanged published protocol and log any remaining mismatch.", PALE_BLUE, BLUE, 10.2, 8.5)
    box(c, 435, 375, 371, 98, "If they do not reply", "Freeze our audited independent five-seed reproduction and its explicit assumptions. Cite it as an independent baseline, not an exact reproduction. Continue using training-only validation for all new choices.", PALE_BLUE, BLUE, 10.2, 8.5)

    section(c, 35, 346, "Common experimental path")
    steps = [
        ("1  Baseline audit", "Paper F1 0.960 vs ours 0.9495; inspect errors by sensor and channel. Do not use the official test split to select a new model."),
        ("2  Alarm study", "Create validation from training data; define false-alarm and recall target. Ablate calibration, evidence branch, and the combination."),
        ("3  Compact inference", "Quantize/choose a feasible detector; measure accuracy, model memory, buffers, operations and latency before RTL."),
        ("4  RTL and protection", "Implement detector + verification; compare no protection, full TMR reference, selective protection and selective+self-check."),
        ("5  Physical evidence", "Use open tools and PDK for synthesis, place/route, DRC/LVS. Report area including padframe, timing, energy and fault-injection coverage."),
    ]
    y = 317
    for i, (title, body) in enumerate(steps):
        fill = PALE_TEAL if i == 1 else PALE_ORANGE if i >= 3 else PALE
        border = TEAL if i == 1 else ORANGE if i >= 3 else BLUE
        box(c, 35, y - 43, 770, 49, title, body, fill, border, 9.5, 7.9)
        y -= 51

    txt(c, 36, 57, "Proof: lower false alarms at matched recall; feasible open-source layout; detected injected faults.", 8.5, TEAL, "Helvetica-Bold")
    txt(c, 36, 42, "Sources: Peng et al., Sensors 26(19), 6126 (2026) | SMACD Open-Source Design Challenge", 7.4, GRAY)
    c.linkURL("https://www.mdpi.com/1424-8220/26/19/6126", (36, 39, 440, 53), relative=0)
    c.linkURL("https://smacd-conference.org/authors/open-source-design-challenge", (440, 39, 806, 53), relative=0)
    c.showPage()


def main():
    c = canvas.Canvas(str(OUT), pagesize=(W, H), pageCompression=1)
    c.setTitle("SAT-nerve Guard: Paper Architecture and Proposed Chip")
    c.setAuthor("SAT-nerve project")
    c.setSubject("OpsSatNet block diagrams, SAT-nerve Guard proposal, and next steps")
    for page in (page_one, page_two, page_three, page_four):
        page(c)
    c.save()
    print(OUT)


if __name__ == "__main__":
    main()
