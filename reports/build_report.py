"""Build aicic_capstone_report.pdf (max 8 pages).   Run from the repo root:  python reports/build_report.py

Real project charts in charts/ and dashboard screenshots in reports/screenshots/ are used when present.
Otherwise figures are drawn from the numbers quoted in the Phase 1-6 documentation (never invented).
Every number below comes from the phase summaries; edit the NUM block if your JSON summaries differ.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (BaseDocTemplate, Frame, Image, PageBreak, PageTemplate, Paragraph, Preformatted,
                                Spacer, Table, TableStyle)

ROOT = Path(os.environ.get("REPORT_ROOT", Path(__file__).resolve().parents[1]))
CHARTS, SHOTS = ROOT / "charts", ROOT / "reports" / "screenshots"
FIG = ROOT / "reports" / "_report_figs"
OUT = ROOT / "aicic_capstone_report.pdf"
FIG.mkdir(parents=True, exist_ok=True)

NAVY, TEAL, GREY, LIGHT, RED, AMBER = "#1F3A5F", "#2A7F8E", "#6B7280", "#EEF3F8", "#B03A2E", "#C98A1B"

# ----------------------------------------------------------------------------- numbers (from the phase summaries)
NUM = dict(
    n_tx=3000, n_inv=600, n_stu=350, n_cohort=234, n_outside=116, op_days=120,
    oracle_all=0.8090, oracle_cohort=0.6332, auc=0.6352, auc_sd=0.0714, pr_auc=0.6257, lift=1.35,
    p_hour=0.5817, p_weekday=0.3805, p_course=0.6692, p_deposit=0.6136, p_cash=0.274,
    rev_mean=55229, rev_sd=12205,
    loss_total=180800, loss_spike=85360, loss_routine=95440,
    mae_mean=11067, mae_prophet=11883, mae_snaive=17966,
    k=3, ari=0.6822, sil=0.2079, p_cluster=0.3760,
    coef_prev=0.4722, coef_bal=0.2250,
)


# ----------------------------------------------------------------------------- live numbers from the repo's JSON files
import json  # noqa: E402

# NUM key -> (JSON key to look for, text its path must contain or None). Only unambiguous matches override NUM.
JSON_SOURCES = {"oracle_all": ("oracle_auc_all_350", None), "oracle_cohort": ("oracle_auc_due_30d", None),
                "auc": ("roc_auc_cv_mean", "overdue"), "mae_mean": ("mae_ngn", "sales_forecaster"),
                "sil": ("silhouette", "student_kmeans")}


def _leaves(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, path + (str(k),))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, path + (str(i),))
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, float(o)


def load_numbers() -> None:
    found = []
    for d in (ROOT / "reports" / "phase4", ROOT / "reports" / "phase5", ROOT / "models"):
        for f in (sorted(d.rglob("*.json")) if d.exists() else []):
            try:
                found += [(f, p, v) for p, v in _leaves(json.loads(f.read_text(encoding="utf-8")))]
            except (OSError, ValueError):
                print("  skipped unreadable", f)
    for key, (jk, ctx) in JSON_SOURCES.items():
        hits = {round(v, 6) for f, p, v in found if p and p[-1] == jk and (ctx is None or ctx in "/".join(p) + f.name)}
        if len(hits) == 1:
            val = hits.pop()
            flag = "  <-- differs >2% from built-in value, check" if abs(val - NUM[key]) > 0.02 * abs(NUM[key]) else ""
            print(f"  {key}: {NUM[key]} -> {val} (from JSON){flag}")
            NUM[key] = round(val) if key.startswith("mae") else val
        else:
            print(f"  {key}: {'ambiguous (' + str(len(hits)) + ' values)' if hits else 'not found'}; using built-in {NUM[key]}")


# ============================================================================= figures
def _save(fig, name):
    p = FIG / name
    fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def _box(ax, x, y, w, h, title, lines=(), fc="#FFFFFF", ec=NAVY, hc=NAVY, fs=7.4, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2,
                                ls="--" if dashed else "-"))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.42), w, 0.42, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=hc, ec=hc))
    ax.text(x + w / 2, y + h - 0.21, title, ha="center", va="center", color="white", fontsize=fs - 0.3,
            fontweight="bold")
    for i, ln in enumerate(lines):
        ax.text(x + 0.12, y + h - 0.68 - i * 0.30, ln, ha="left", va="center", fontsize=fs, color="#222")


def fig_erd():
    fig, ax = plt.subplots(figsize=(7.4, 2.55))
    ax.set_xlim(0, 13.4); ax.set_ylim(0, 4.3); ax.axis("off")
    _box(ax, 0.1, 0.3, 4.0, 3.7, "transactions.csv  (3,000 rows)",
         ["PK  TransactionID", "      Date  (join key)", "      Time", "      ServiceType", "      Quantity",
          "      UnitPrice", "      TotalAmount", "      PaymentMethod"])
    _box(ax, 4.9, 0.3, 4.0, 3.7, "inventory_logs.csv  (600 rows)",
         ["PK  Date + ItemID", "      Date  (join key)", "      ItemName", "      StartingStock", "      UsedQuantity",
          "      RemainingStock", "      UnitCost"], hc=TEAL, ec=TEAL)
    _box(ax, 9.6, 0.3, 3.7, 3.7, "student_finance.csv  (350 rows)",
         ["PK  StudentID", "      Course, TotalFee", "      DepositPaid, Balance", "      DueDate",
          "      LastPaymentDate", "      InstallmentsPaid", "      PreviousOverdueCount"],
         hc=GREY, ec=GREY, dashed=True)
    ax.annotate("", xy=(4.9, 2.2), xytext=(4.1, 2.2), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.6))
    ax.text(4.5, 2.55, "Date", ha="center", fontsize=7.4, color=NAVY, fontweight="bold")
    ax.text(4.5, 1.8, "1 day ->\n5 rows", ha="center", va="top", fontsize=5.6, color=NAVY)
    ax.text(9.25, 2.2, "no shared key", ha="center", fontsize=6.4, color=GREY, rotation=90, va="center")
    return _save(fig, "erd.png")


def fig_arch():
    fig, ax = plt.subplots(figsize=(7.4, 2.6))
    ax.set_xlim(0, 16.2); ax.set_ylim(0, 5.1); ax.axis("off")
    _box(ax, 0.1, 1.4, 2.8, 2.2, "Streamlit", ["app/dashboard.py", "3 tabs, login", "token in session"], fs=6.6)
    _box(ax, 4.8, 0.3, 3.8, 4.5, "FastAPI  api/main.py",
         ["Pydantic schemas (422)", "OAuth2 + JWT (auth.py)", "BackgroundTasks", "audit + reminders", "reads secrets from .env"],
         hc=TEAL, ec=TEAL, fs=6.6)
    _box(ax, 9.6, 2.9, 3.2, 1.9, "inference.py", ["cached model loading", "raw fields -> features"], fs=6.6)
    _box(ax, 13.4, 2.9, 2.7, 1.9, "models/*.joblib", ["student risk", "isolation forest", "forecaster, k-means"],
         hc=GREY, ec=GREY, fs=6.2)
    _box(ax, 9.6, 0.3, 6.5, 1.9, "SQLite  (api/db.py, parameterised SQL)",
         ["users | transactions | inventory_logs | students", "payments | predictions | audit_log"], hc=NAVY, fs=6.6)
    for (x0, y0, x1, y1) in [(2.9, 2.5, 4.8, 2.5), (8.6, 3.8, 9.6, 3.8), (12.8, 3.8, 13.4, 3.8), (8.6, 1.3, 9.6, 1.3)]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4))
    ax.text(3.85, 2.75, "HTTP REST\n+ Bearer JWT", ha="center", va="bottom", fontsize=5.8, color=NAVY)
    return _save(fig, "architecture.png")


def fig_eda():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.3), gridspec_kw={"width_ratios": [1.5, 1]})
    names = ["Hourly volume", "Weekday revenue", "Course default", "Deposit band", "Cash share vs gap"]
    vals = [NUM["p_hour"], NUM["p_weekday"], NUM["p_course"], NUM["p_deposit"], NUM["p_cash"]]
    a.barh(names[::-1], vals[::-1], color=TEAL)
    a.axvline(0.05, color=RED, ls="--", lw=1.2); a.text(0.06, 4.35, "p = 0.05", color=RED, fontsize=7)
    for i, v in enumerate(vals[::-1]):
        a.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=7)
    a.set_xlim(0, 0.85); a.set_xlabel("p-value (all above 0.05: no significant pattern)", fontsize=7.5)
    a.set_title("Hypothesis tests on the synthetic data", fontsize=8.5, color=NAVY); a.tick_params(labelsize=7.5)
    b.bar(["All 350\nstudents", "234 due within\n30 days"], [NUM["oracle_all"], NUM["oracle_cohort"]],
          color=[GREY, NAVY], width=0.55)
    for i, v in enumerate([NUM["oracle_all"], NUM["oracle_cohort"]]):
        b.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
    b.set_ylim(0.4, 0.95); b.set_ylabel("Oracle ROC-AUC", fontsize=7.5); b.tick_params(labelsize=7.2)
    b.set_title("Accuracy ceiling by population", fontsize=8.5, color=NAVY)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, "eda_stats.png")


def fig_classifier():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.15), gridspec_kw={"width_ratios": [1.5, 1]})
    lab = ["Dummy (prior)", "Shuffled labels", "Logistic reg. (2 features)\n[deployed]", "Oracle ceiling\n(true formula)"]
    v = [0.5, 0.5, NUM["auc"], NUM["oracle_cohort"]]
    a.barh(lab[::-1], v[::-1], color=[NAVY, TEAL, GREY, GREY])
    a.errorbar([NUM["auc"]], [1], xerr=[NUM["auc_sd"]], color="black", capsize=3, lw=1.2)
    for i, x in enumerate(v[::-1]):
        a.text(x + 0.012 + (0.075 if i == 1 else 0), i, f"{x:.3f}", va="center", fontsize=7.5)
    a.axvline(0.5, color=GREY, ls=":", lw=1); a.set_xlim(0.4, 0.85)
    a.set_xlabel("ROC-AUC, 234-student cohort (bar = +/-1 SD across CV folds)", fontsize=7.2)
    a.set_title("Discrimination vs the data's ceiling", fontsize=8.5, color=NAVY); a.tick_params(labelsize=7.2)
    b.barh(["BalanceRatio", "PreviousOverdueCount"], [NUM["coef_bal"], NUM["coef_prev"]], color=[TEAL, NAVY])
    for i, x in enumerate([NUM["coef_bal"], NUM["coef_prev"]]):
        b.text(x + 0.01, i, f"+{x:.3f}", va="center", fontsize=7.5)
    b.set_xlim(0, 0.62); b.set_xlabel("Standardised log-odds coefficient", fontsize=7.2); b.tick_params(labelsize=7.2)
    b.set_title("What drives overdue risk", fontsize=8.5, color=NAVY)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, "classifier.png")


def fig_forecast_loss():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.0))
    lab = ["Global mean\n[served]", "Prophet", "Seasonal naive"]
    v = [NUM["mae_mean"], NUM["mae_prophet"], NUM["mae_snaive"]]
    a.bar(lab, v, color=[NAVY, TEAL, GREY], width=0.55)
    for i, x in enumerate(v):
        a.text(i, x + 300, f"{x:,}", ha="center", fontsize=7.5, fontweight="bold")
    a.set_ylim(0, 21000); a.set_ylabel("MAE (NGN/day)", fontsize=7.5); a.tick_params(labelsize=7.2)
    a.set_title("Forecast error, 4 expanding-window folds x 14 days", fontsize=8, color=NAVY)
    b.bar(["12 flagged\nspike item-days", "Routine\nbackground"], [NUM["loss_spike"], NUM["loss_routine"]],
          color=[RED, GREY], width=0.5)
    for i, x in enumerate([NUM["loss_spike"], NUM["loss_routine"]]):
        b.text(i, x + 1800, f"NGN {x:,}\n({x / NUM['loss_total']:.0%})", ha="center", fontsize=7.3, fontweight="bold")
    b.set_ylim(0, 125000); b.set_ylabel("Estimated unaccounted cost (NGN)", fontsize=7.5); b.tick_params(labelsize=7.2)
    b.set_title(f"NGN {NUM['loss_total']:,} estimated unaccounted cost", fontsize=8, color=NAVY)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, "forecast_loss.png")


# ============================================================================= PDF setup
import matplotlib.font_manager as fm  # noqa: E402

_fd = Path(fm.findfont("DejaVu Sans")).parent
for nm, f in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"),
              ("DV-M", "DejaVuSansMono.ttf")):
    pdfmetrics.registerFont(TTFont(nm, str(_fd / f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")

C_NAVY, C_TEAL, C_LIGHT, C_GREY = map(colors.HexColor, (NAVY, TEAL, LIGHT, GREY))
BODY = ParagraphStyle("body", fontName="DV", fontSize=8.4, leading=11.0, alignment=TA_JUSTIFY, spaceAfter=3)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.4, leading=9.5, textColor=colors.HexColor("#333333"))
CAP = ParagraphStyle("cap", parent=BODY, fontName="DV-I", fontSize=6.8, leading=8.4, textColor=C_GREY, spaceAfter=4)
H1 = ParagraphStyle("h1", fontName="DV-B", fontSize=11, leading=13, textColor=C_NAVY, spaceBefore=4, spaceAfter=3)
H2 = ParagraphStyle("h2", fontName="DV-B", fontSize=8.6, leading=10.5, textColor=C_TEAL, spaceBefore=4, spaceAfter=2)
TITLE = ParagraphStyle("title", fontName="DV-B", fontSize=16.5, leading=19.5, textColor=C_NAVY, spaceAfter=2)
SUB = ParagraphStyle("sub", fontName="DV", fontSize=8.6, leading=11, textColor=C_GREY, spaceAfter=1)
CELL = ParagraphStyle("cell", fontName="DV", fontSize=7.3, leading=9.2)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="DV-B", textColor=colors.white)
CODE = ParagraphStyle("code", fontName="DV-M", fontSize=6.0, leading=7.4, backColor=colors.HexColor("#F4F4F4"),
                      borderPadding=3, leftIndent=3, rightIndent=3, spaceAfter=4)
PW = A4[0] - 3.2 * cm


def P(t, s=BODY):
    return Paragraph(t, s)


def bullets(items, style=BODY):
    return [Paragraph(f"<bullet>&bull;</bullet>{t}", ParagraphStyle("b", parent=style, leftIndent=9, bulletIndent=1,
                                                                   spaceAfter=1.5)) for t in items]


def table(rows, widths, hdr=True, zebra=True, bold_rows=()):
    data = [[Paragraph(str(c), CELLB if (hdr and r == 0) else CELL) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if hdr else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C9D3DF")),
          ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if hdr:
        st.append(("BACKGROUND", (0, 0), (-1, 0), C_NAVY))
    if zebra:
        st += [("BACKGROUND", (0, r), (-1, r), C_LIGHT) for r in range(2 if hdr else 1, len(rows), 2)]
    for r in bold_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#DCEBEF")))
    t.setStyle(TableStyle(st))
    return t


def fit(path, maxw, maxh):
    w, h = PILImage.open(path).size
    s = min(maxw / w, maxh / h)
    return Image(str(path), width=w * s, height=h * s)


def pic(path, width):
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def slot(real_name, fallback, maxw, maxh):
    """Real project chart if it exists, otherwise the drawn fallback (or nothing)."""
    real = CHARTS / real_name
    path = real if real.exists() else fallback
    return fit(path, maxw, maxh) if path else None


class Numbered(rl_canvas.Canvas):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._saved = []

    def showPage(self):
        self._saved.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        n = len(self._saved)
        for state in self._saved:
            self.__dict__.update(state)
            self.setFont("DV", 6.8); self.setFillColor(C_GREY)
            self.drawString(1.6 * cm, 0.85 * cm, "AICIC Integrated Operations: Business Centre & Student Finance Intelligence System")
            self.drawRightString(A4[0] - 1.6 * cm, 0.85 * cm, f"Page {self._pageNumber} of {n}")
            self.setStrokeColor(C_TEAL); self.setLineWidth(0.8); self.line(1.6 * cm, 1.15 * cm, A4[0] - 1.6 * cm, 1.15 * cm)
            super().showPage()
        super().save()


def hr():
    t = Table([[""]], colWidths=[PW], rowHeights=[1.5])
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1.2, C_TEAL)]))
    return t


# ============================================================================= content
def build():
    erd, arch, eda, clf, fl = fig_erd(), fig_arch(), fig_eda(), fig_classifier(), fig_forecast_loss()
    s = []

    # ---------------------------------------------------------------- page 1
    s += [P("AICIC Integrated Operations: Business Centre &amp; Student Finance Intelligence System", TITLE),
          P("Capstone Technical Report: 8-Week Machine Learning &amp; AI Engineering Programme", SUB),
          P("Ikebuaku Emmanuel Somtochukwu | Department of Electronics and Computer Engineering, "
            "Nnamdi Azikiwe University (UNIZIK)", SUB), hr(), Spacer(1, 3)]
    s.append(P("1. Executive summary", H1))
    s.append(P(
        "AICIC management had two recurring problems: Business Centre receipts were never reconciled against physical "
        "consumable stock, and the Student Finance Office could not tell which students were likely to default before a "
        "due date arrived. This project delivers an end-to-end decision-support system: three datasets, a reproducible "
        "cleaning and feature pipeline, four machine-learning models, a JWT-secured FastAPI service backed by SQLite, and "
        "a three-tab Streamlit console for daily staff use. "
        "<b>All data are synthetic</b> (Faker, NumPy and Pandas, seed 42), so every finding describes the simulation, not "
        "real AICIC students, stock or sales."))
    s += bullets([
        f"<b>Reconciliation.</b> Merging POS receipts with stock logs gives an estimated NGN {NUM['loss_total']:,} of "
        f"unaccounted consumables. Twelve spike item-days hold NGN {NUM['loss_spike']:,} "
        f"({NUM['loss_spike'] / NUM['loss_total']:.0%}); the rest is routine variation.",
        f"<b>Payment risk.</b> The deployed two-feature logistic regression reaches a cross-validated ROC-AUC of "
        f"{NUM['auc']:.3f}, which equals the {NUM['oracle_cohort']:.3f} ceiling set by the data-generating formula. "
        "Prior overdue history is the strongest signal.",
        f"<b>Forecasting.</b> Daily revenue is flat (mean NGN {NUM['rev_mean']:,}) with no significant weekday pattern, so a "
        f"simple mean (MAE NGN {NUM['mae_mean']:,}) beat Prophet (NGN {NUM['mae_prophet']:,}).",
        "<b>System.</b> Authenticated REST endpoints serve the models, validate every request, log audit trails and "
        "queue simulated fee reminders; the dashboard consumes only the API."])
    s.append(P("2. Problem statement and datasets", H1))
    s.append(P(
        "The Business Centre sells printing, photocopying, spiral binding and lamination for cash or transfer, but staff "
        "see unexplained wastage of paper and toner. Student Finance tracks tuition instalments and lab access manually. "
        "Management asked for a system that reconciles sales against stock, flags suspicious usage, predicts defaults early, "
        "forecasts demand and gives staff a clean interface. Because no public dataset matches this scenario, three linked "
        "datasets were simulated; 24 automated validation checks passed on the raw files."))
    rows = [["Dataset", "Rows", "Grain and key columns", "Role in the system"],
            ["transactions.csv", f"{NUM['n_tx']:,}", "One POS receipt: TransactionID, Date, Time, ServiceType, Quantity, "
             "UnitPrice, TotalAmount, PaymentMethod. Mon-Sat, from 2026-01-05.", "Revenue trends, daily service volumes, forecasting"],
            ["inventory_logs.csv", f"{NUM['n_inv']}", "One item per operating day (120 days x 5 items): A4 paper, black and colour "
             "toner, binding sets, lamination pouches.", "Merged on Date to find unaccounted usage"],
            ["student_finance.csv", f"{NUM['n_stu']}", "One student account: fees, deposit, balance, due date, instalments, "
             "previous overdue count, lab access.", "Default-risk classification and clustering"]]
    s.append(table(rows, [3.0 * cm, 1.2 * cm, 8.2 * cm, PW - 12.4 * cm]))
    s += [Spacer(1, 4), pic(erd, PW * 0.97),
          P("Figure 1. Entity-relationship diagram. Transactions are aggregated to one row per Date and joined to the five "
            "item rows for that day. The student ledger has no key in common with the other two datasets, which is an honest "
            "limit of the simulation: student payments cannot be tied to Business Centre revenue.", CAP)]
    s.append(PageBreak())

    # ---------------------------------------------------------------- pages 2-3
    s.append(P("3. Data cleaning, merging and feature engineering", H1))
    s.append(P(
        "Each dataset is cleaned by a reusable function in <font name='DV-M'>src/data/clean_datasets.py</font> that returns "
        "<font name='DV-M'>(cleaned, report)</font>, so every dropped row and correction is auditable. Raw files are never "
        "overwritten; cleaned copies go to <font name='DV-M'>data/processed/</font>."))
    rows = [["Issue", "Decision and reason"],
            ["Inconsistent text (\"cash\", \" Printing b&amp;w \")", "Trim, collapse whitespace, map variants to one canonical label, so "
             "<font name='DV-M'>groupby</font> does not split one service into several."],
            ["Bad dates and numbers", "<font name='DV-M'>errors=\"coerce\"</font> turns invalid values into missing values instead of crashing; "
             "they are then counted in the report."],
            ["Negative or zero quantities, negative prices", "Rows removed (Quantity &gt; 0, UnitPrice &gt;= 0) and counted."],
            ["Duplicate rows and repeated TransactionIDs", "Exact duplicates dropped, then first occurrence kept per TransactionID."],
            ["TotalAmount != Quantity x UnitPrice; stock arithmetic errors", "Gap stored in <font name='DV-M'>TotalAmountMismatch</font> / "
             "<font name='DV-M'>RemainingStockMismatch</font> before correcting, so the evidence is preserved."]]
    s.append(table(rows, [5.3 * cm, PW - 5.3 * cm]))
    s.append(P("Merging POS receipts with stock logs", H2))
    s.append(P(
        "Transactions are grouped by <font name='DV-M'>Date</font> into daily service volumes and cash versus transfer revenue. "
        "Conversion factors turn services sold into expected consumable use (for example one B&amp;W page = one A4 sheet). "
        "A <b>left</b> merge on Date keeps every inventory row. Two features carry the reconciliation: "
        "<b>UnaccountedUsage</b> = UsedQuantity - RecordedServiceQuantity and <b>DiscrepancyRatio</b> = UsedQuantity / "
        "RecordedServiceQuantity. When expected usage is zero the ratio is 1 if actual usage is also zero, otherwise it is left "
        "missing and a <font name='DV-M'>ZeroRecordedUsageFlag</font> is set. Toner expectations are truncated exactly as the "
        "generator does, which removes an artificial offset of NGN 16,460.40."))
    s.append(Preformatted("merged = inv.merge(daily_tx, on=\"Date\", how=\"left\")      # keep all 600 item-day rows\n"
                          "merged[\"UnaccountedUsage\"] = merged[\"UsedQuantity\"] - merged[\"RecordedServiceQuantity\"]", CODE))
    s.append(P("Student features, target and leakage control", H2))
    s.append(P(
        "Features include DepositRatio, BalanceRatio, DaysUntilDue, AvgInstallmentAmount, DaysSinceLastPayment, "
        "HasPriorOverdue and HasMadePayment. The target is <b>WillDefaultWithin30Days</b>; the separate "
        "<font name='DV-M'>IsCurrentlyOverdue</font> status, <font name='DV-M'>AccessEligible</font>, "
        "<font name='DV-M'>TotalPaid</font> and <font name='DV-M'>SyntheticAnomaly</font> sit on a forbidden-predictor list that "
        "is asserted in code. Preprocessing is a scikit-learn <font name='DV-M'>Pipeline</font> and "
        "<font name='DV-M'>ColumnTransformer</font> (median imputation with missing-value indicators, "
        "<font name='DV-M'>StandardScaler</font>, <font name='DV-M'>OneHotEncoder</font>). Because the whole pipeline is fitted "
        "inside every cross-validation fold, test-fold statistics never reach training. The reference date is always passed "
        "explicitly, with no hidden <font name='DV-M'>today()</font>."))
    s.append(P("4. Exploratory analysis: what the data does and does not show", H1))
    s.append(P(
        f"Nine operational questions were answered with <font name='DV-M'>groupby</font>, <font name='DV-M'>pivot_table</font> and "
        f"hypothesis tests. Revenue is stable at a mean of NGN {NUM['rev_mean']:,} per day (SD NGN {NUM['rev_sd']:,}). "
        "No test found a significant pattern in hourly volume, weekday revenue, course-level default rates or deposit "
        "band (Figure 2, left). Reporting these null results is deliberate: with synthetic data, random variation, not "
        "business structure, explains most differences. One structural effect matters a great deal: "
        f"only {NUM['n_cohort']} of {NUM['n_stu']} students are due within 30 days, and the other {NUM['n_outside']} receive a "
        "default label of zero by construction. Evaluating on all 350 would inflate the oracle ROC-AUC from "
        f"{NUM['oracle_cohort']:.3f} to {NUM['oracle_all']:.3f} (Figure 2, right), so the 234-student cohort is the primary "
        "evaluation population."))
    s.append(pic(eda, PW))
    s.append(P("Figure 2. Left: every hypothesis test is above the 0.05 line. Right: the 30-day cliff that makes the "
               "full-cohort score misleading.", CAP))
    ch = [slot("daily_revenue_trends.png", None, PW * 0.49, 5.0 * cm),
          slot("inventory_discrepancy_anomalies.png", None, PW * 0.49, 5.0 * cm)]
    if all(ch):
        s.append(Table([ch], colWidths=[PW * 0.5, PW * 0.5]))
        s.append(P("Figure 3. Daily revenue trend (left) and item-days with the largest gap between POS sales and stock use "
                   "(right), from the Phase 3 charts.", CAP))
    s.append(PageBreak())

    # ---------------------------------------------------------------- pages 4-5
    s.append(P("5. Machine-learning results", H1))
    s.append(P("5.1 Student payment risk (supervised classification)", H2))
    s.append(P(
        "A dummy prior, a two-feature logistic regression (PreviousOverdueCount, BalanceRatio), an L1 logistic regression, full "
        "logistic regression, Random Forest and XGBoost were all scored with the same 5-fold x 10-repeat stratified "
        "cross-validation, with and without DaysUntilDue to expose the 30-day cliff. The deployed model is chosen by a "
        "one-standard-error rule: the simplest model within one SE of the best mean ROC-AUC. That rule selected the "
        "two-feature logistic regression, and the L1 model independently kept the same two features."))
    rows = [["Model / check", "ROC-AUC (234 cohort)", "Other metrics", "Reading"],
            ["Dummy (prior)", "0.500", "-", "Constant score: no discrimination by construction"],
            ["Shuffled-label check", "about 0.50", "-", "Confirms the pipeline has no leakage"],
            ["<b>Logistic regression, 2 features (deployed)</b>", f"<b>{NUM['auc']:.4f}</b> (SD {NUM['auc_sd']:.4f})",
             f"PR-AUC {NUM['pr_auc']:.4f}; lift {NUM['lift']:.2f}x in top 20%", "Selected by the 1-SE rule"],
            ["Oracle (generator's true formula)", f"{NUM['oracle_cohort']:.4f}", "Ceiling for any model", "Selected model sits at the ceiling"]]
    s.append(table(rows, [4.4 * cm, 3.5 * cm, 4.7 * cm, PW - 12.6 * cm], bold_rows=(3,)))
    s.append(Spacer(1, 3))
    s.append(pic(clf, PW))
    s.append(P("Figure 4a. Left: the selected model sits at the oracle ceiling; the bar shows its spread across CV folds. "
               "Right: standardised coefficients of the deployed model.", CAP))
    real_imp = slot("overdue_feature_importance.png", None, PW, 6.0 * cm)
    if real_imp:
        s.append(real_imp)
        s.append(P("Figure 4b. Phase 5 explainability chart (four panels). Panel C is in-sample impurity importance, which is "
                   "biased toward continuous features; Panel D is the held-out grouped permutation drop in AUC, the more "
                   "trustworthy ranking.", CAP))
    s.append(P(
        "<b>Which metric matters most?</b> For overdue prediction, recall on the overdue class matters most, because a missed "
        "defaulter is costlier than one unnecessary reminder; precision is monitored so staff are not flooded with false alarms. "
        "Probabilities are shown beside every label so a human can decide. Because the ceiling is near 0.63, the honest "
        "conclusion is that the available signal supports prioritising reminders, not confident individual verdicts."))
    s.append(P("5.2 Inventory anomaly detection (unsupervised)", H2))
    s.append(P(
        "Anomaly detection works at item-day level (600 rows) on scale-free features: a per-item robust z-score of the "
        "unaccounted gap and a signed log of its naira cost, so sheets, grams and sets are never added together. "
        "<b>Isolation Forest</b> (300 trees, contamination 0.02) needs no fraud labels: unusual points are separated from the rest "
        "by fewer random splits, so a short average path means a high anomaly score. The synthetic anomaly label was used only "
        "afterwards, to evaluate."))
    rows = [["Detector", "Result on 600 item-days", "Comment"],
            ["Rule: UnaccountedUsage &gt; 3", "12 true positives, 0 false positives", "Strong, transparent baseline"],
            ["Rule: discrepancy &gt; 35%", "11 true positives, 65 false positives", "Small denominators inflate the ratio"],
            ["Isolation Forest (contamination 0.02)", f"12 item-days flagged = NGN {NUM['loss_spike']:,}",
             "Also tested at 0.01 and 0.05, over 10 seeds"],
            ["Local Outlier Factor (k = 20)", "Compared as an alternative", "Not deployed"]]
    s.append(table(rows, [5.2 * cm, 6.2 * cm, PW - 11.4 * cm]))
    s.append(Spacer(1, 3))
    s.append(P(
        "A flag is a prompt for a human check, not proof of theft: the explanation for each flagged day lists the date, POS "
        "quantity, stock used, unaccounted units, naira cost and possible causes such as unrecorded sales, test prints or a "
        "miscounted log."))
    s.append(PageBreak())

    s.append(P("5.3 Demand forecasting", H2))
    s.append(P(
        "The target is daily revenue over Monday to Saturday operating days. Models were compared with four expanding-window "
        "folds (origins at days 64, 78, 92 and 106), each forecasting 14 days, with lag features forced to be at least as old as "
        "the horizon so no forecast-window value leaks in. Candidates: global mean, last value, moving average, seasonal naive, "
        "calendar linear regression, Random Forest with and without lags, and Prophet with weekly seasonality."))
    rows = [["Method", "MAE (NGN per day)", "Comment"],
            ["<b>Global mean (served by default)</b>", f"<b>{NUM['mae_mean']:,}</b>", "Best: revenue has no usable weekly pattern"],
            ["Prophet (weekly seasonality on)", f"{NUM['mae_prophet']:,}", "Slightly worse: seasonality has nothing to learn"],
            ["Seasonal naive", f"{NUM['mae_snaive']:,}", "Copies noise from one week earlier"]]
    s.append(table(rows, [6.0 * cm, 3.6 * cm, PW - 9.6 * cm], bold_rows=(1,)))
    s.append(Spacer(1, 3))
    s.append(P(
        "Prophet models weekly seasonality as a smooth Fourier series fitted to the day-of-week pattern. Phase 3 found no "
        "significant weekday effect (Kruskal-Wallis p = 0.38), so that component is weak and the extra flexibility only adds "
        "variance. The API therefore serves the global mean and returns the method used with every forecast."))
    s.append(pic(fl, PW))
    s.append(P("Figure 5. Left: forecast error by method. Right: unaccounted-cost split between spikes and routine variation "
               "(used again in Section 7).", CAP))
    pr = slot("prophet_sales_forecast.png", None, PW * 0.8, 5.0 * cm)
    if pr:
        s += [pr, P("Figure 5b. Prophet forecast chart (Phase 4).", CAP)]
    s.append(P("5.4 Student segmentation (K-Means)", H2))
    s.append(P(
        "DepositRatio was dropped because it is exactly 1 - BalanceRatio and would be counted twice; the remaining six behavioural "
        "features were median-imputed and standardised. Cluster counts k = 2 to 8 were compared by inertia (elbow), silhouette "
        "(0.21 to 0.24 across k), Davies-Bouldin, Calinski-Harabasz and a 30-resample stability check "
        f"(Adjusted Rand Index). The chosen k = {NUM['k']} has the highest stability within tolerance of the best silhouette "
        f"(ARI {NUM['ari']:.3f}, silhouette {NUM['sil']:.3f}). The structure is reported as <b>weak</b>, and a chi-square test finds "
        f"no difference in default rate between clusters (p = {NUM['p_cluster']:.3f}). Segments are therefore useful for describing "
        "payment habits, not for predicting default."))
    sc = slot("student_clusters.png", None, PW * 0.62, 5.6 * cm)
    if sc:
        s += [sc, P("Figure 6. Student clusters (Phase 4 chart).", CAP)]
    s.append(P("5.5 Explainability", H2))
    s.append(P(
        "Held-out grouped permutation importance (columns such as TotalFee and DepositPaid are shuffled together so "
        "BalanceRatio cannot hide behind its twin) avoids the bias of impurity importance toward continuous features. All four "
        "checks against the generator formula passed: overdue count first, then balance ratio, with Course and InstallmentsPaid "
        "near zero. The deployed model also returns additive log-odds contributions for a single student."))
    s.append(PageBreak())

    # ---------------------------------------------------------------- page 6
    s.append(P("6. System engineering", H1))
    s.append(P(
        "Trained models are served by a FastAPI application; a Streamlit dashboard talks to it over HTTP. Model loading and feature "
        "building live in one module (<font name='DV-M'>api/inference.py</font>) that the API and the tests both import, so "
        "training and serving cannot drift apart."))
    s.append(pic(arch, PW * 0.97))
    s.append(P("Figure 7. Request path: dashboard, bearer token, validated endpoint, shared inference code, models and database.", CAP))
    rows = [["Endpoint", "Auth", "What it does"],
            ["POST /token", "No", "Username and password in, signed JWT out"],
            ["POST /predict_overdue", "JWT", "Raw student fields plus explicit reference date in; probability, risk label, "
             "lab-access recommendation out. Due date beyond 30 days returns \"outside the horizon\", not a probability"],
            ["POST /detect_anomaly", "JWT", "Item usage and POS-implied units in; flag, anomaly score, gap, naira loss, plain-language explanation out"],
            ["GET /forecast_sales?days=N", "JWT", "Revenue forecast for the next N operating days (N limited to 1-30)"],
            ["Transactions, inventory, students, payments", "JWT", "Create and read routes with server-side pricing, duplicate stock-log guard "
             "(409) and atomic payment updates"],
            ["GET /audit_log", "Admin", "Audit trail; other roles receive 403"]]
    s.append(table(rows, [4.6 * cm, 1.3 * cm, PW - 5.9 * cm]))
    s.append(Spacer(1, 3))
    s.append(P("<b>Validation.</b> Pydantic request models reject unknown fields and enforce rules such as non-negative amounts, "
               "deposit &lt;= fee, last payment not after the reference date, and used stock &lt;= available stock. Responses are "
               "typed too, so malformed output cannot leave the service."))
    s.append(P("<b>Security.</b> Passwords are hashed with PBKDF2-HMAC-SHA256 (260,000 iterations, random salt, constant-time "
               "compare). The JWT secret must be at least 32 characters and, like all credentials, lives in <font name='DV-M'>.env</font>, "
               "which is git-ignored; <font name='DV-M'>.env.example</font> holds placeholders. Tokens expire, decoding pins the "
               "algorithm list, and the user is re-checked on every request. All SQL is parameterised."))
    s.append(Preformatted("payload = jwt.decode(token, config.jwt_secret(), algorithms=[config.jwt_algorithm()],\n"
                          "                     options={\"require\": [\"exp\", \"sub\"]})   # signature + expiry checked", CODE))
    s.append(P("<b>Background tasks.</b> Every prediction writes an audit entry after the response is sent; a High-risk student "
               "also triggers a <i>simulated</i> fee reminder recorded in the audit log (no message is actually sent)."))
    s.append(P("<b>Dashboard.</b> After login the token is kept in session state. Tab 1: record transactions and stock counts, "
               "live stock levels, anomaly alerts. Tab 2: searchable student ledger, payment form, lab-access indicator and risk "
               "predictor. Tab 3: revenue trend, forecast slider and model charts, all fetched through the API."))
    shots = [SHOTS / f for f in ("tab1_business.png", "tab2_students.png", "tab3_analytics.png")]
    if all(p.exists() for p in shots):
        s.append(Table([[fit(p, PW * 0.325, 4.6 * cm) for p in shots]], colWidths=[PW / 3] * 3))
        s.append(P("Figure 8. Dashboard tabs: Business Centre, Student Finance, Executive Analytics.", CAP))
    s.append(P("<b>Verification.</b> 80 automated tests pass across Phases 2 to 6, including 24 API tests covering missing, "
               "tampered and expired tokens, validation errors, SQL-injection strings, chart path traversal and the background task."))
    s.append(PageBreak())

    # ---------------------------------------------------------------- page 7
    s.append(P("7. Business insights, recommendations, limitations and conclusion", H1))
    s.append(P("Each insight separates what the data shows from the intervention management should consider. All five describe the "
               "simulation, so they show the method AICIC would apply to real records.", BODY))
    rows = [["#", "What the data shows (evidence)", "Recommended action"],
            ["1", "Prior overdue history is the clearest default signal: 34% default with no prior overdue versus 64% with four "
                  "(Spearman rho = 0.23, p &lt; 0.001).", "Prioritise payment reminders for students with prior overdue history."],
            ["2", f"All 108 defaults (46% of the {NUM['n_cohort']} cohort) fall inside the 30-day window; none outside it, by definition.",
             "Time reminders to students whose due date is within 30 days."],
            ["3", f"Twelve spike item-days hold NGN {NUM['loss_spike']:,} ({NUM['loss_spike'] / NUM['loss_total']:.0%}) of NGN "
                  f"{NUM['loss_total']:,}; routine variation adds NGN {NUM['loss_routine']:,} (about NGN 795 per day; Figure 5).",
             "Set per-item thresholds and log opening and closing printer page-counter readings."],
            ["4", f"Cash share showed no relationship with stock discrepancy (Spearman rho = 0.10, p = {NUM['p_cash']:.3f}; "
                  "Mann-Whitney p = 0.692).", "Do not target cash days yet; keep the monitor running on real data."],
            ["5", f"Revenue is flat at about NGN {NUM['rev_mean']:,} per day with no significant weekday pattern (Kruskal-Wallis p = 0.380).",
             "No evidence yet for weekday-specific staffing or stock plans; revisit with real history."]]
    s.append(table(rows, [0.6 * cm, 9.6 * cm, PW - 10.2 * cm]))
    s.append(P("Limitations and risk mitigation", H2))
    s += bullets([
        "<b>Synthetic data.</b> Results show how the system behaves, not how AICIC performs. Mitigation: retrain on real exports "
        "using the versioned pipeline (candidate models are promoted only if not worse than the active model by a stated margin).",
        "<b>Modest predictive ceiling.</b> The classifier cannot beat about 0.63 ROC-AUC on this data, and clusters are weak. "
        "Mitigation: show probabilities, keep a human in the loop and treat output as prioritisation, not a verdict.",
        "<b>Short history.</b> Only 120 operating days exist for forecasting, which limits seasonal models. Mitigation: the "
        "served forecast is a transparent baseline and reports its method.",
        "<b>Flags are not proof.</b> Anomalies and reminders are prompts for a human check; reminders are simulated.",
        "<b>Operational scope.</b> SQLite and two demo roles suit a single-site prototype; production use would need a "
        "server database, account management and rate limiting. Student and Business Centre data share no key, so no "
        "cross-department analysis was possible."], SMALL)
    s.append(P("Conclusion", H2))
    s.append(P(
        "The project turns three separate files into a working decision-support system: it reconciles sales with stock, flags "
        "unusual consumption, estimates payment risk within a 30-day window, forecasts demand honestly and exposes everything "
        "through a secured API and staff dashboard. Its most valuable results are the disciplined ones: a leakage-controlled "
        "pipeline, an oracle ceiling that stops over-claiming, null findings reported as null, and recommendations "
        "kept separate from evidence. The next step is to run the same pipeline on real AICIC records."))
    return s


def main():
    print("Numbers:")
    load_numbers()
    doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.35 * cm,
                          bottomMargin=1.5 * cm, title="AICIC Capstone Technical Report",
                          author="Ikebuaku Emmanuel Somtochukwu",
                          subject="AICIC Integrated Operations: Business Centre & Student Finance Intelligence System")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame])])
    doc.build(build(), canvasmaker=Numbered)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
