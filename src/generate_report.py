from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


TEAL = colors.HexColor("#064A56")
SLATE = colors.HexColor("#2C3E50")
LIGHT_BG = colors.HexColor("#F2F7F8")
GRID_COLOR = colors.HexColor("#CFDADC")


def load_artifacts() -> tuple[dict, dict]:
    with open("artifacts/evaluation_metrics.json", encoding="utf-8") as f:
        eval_data = json.load(f)
    with open("artifacts/prediction_summary.json", encoding="utf-8") as f:
        pred_data = json.load(f)
    return eval_data, pred_data


def build_pdf(eval_data: dict, pred_data: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        textColor=TEAL,
        spaceAfter=4,
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10.5,
        textColor=colors.HexColor("#455A60"),
        spaceAfter=14,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        textColor=TEAL,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.8,
        leading=13.5,
        textColor=SLATE,
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=14,
        bulletIndent=4,
        spaceAfter=4,
    )

    mean_cv = eval_data["temporal_cv"]["mean_cv"]
    per_fold = eval_data["temporal_cv"]["per_fold"]
    city_test = eval_data["unseen_city_stress_test"]
    q_abl = eval_data["quote_signal_ablation"]

    story = []
    story.append(Paragraph("Freight Rate Prediction Challenge — Technical Report", title_style))
    story.append(
        Paragraph(
            "Validation Strategy, Data Quality Remediation, Hybrid Modeling & December 2025 Forecast",
            subtitle_style,
        )
    )

    # 1. Executive Summary & Key Findings
    story.append(Paragraph("1. Exploratory Findings & Data Quality Remediation", h1_style))
    story.append(
        Paragraph(
            "Analysis of <b>train_test.csv</b> (48,000 loads, Jan 1 – Oct 31, 2025) and "
            "<b>validation.csv</b> (12,000 loads, Nov 1 – Dec 31, 2025) uncovered six critical structural "
            "and data-quality issues that directly dictate both feature engineering and validation design:",
            body_style,
        )
    )

    findings = [
        "<b>quote_signal Regime Collapse (Leakage Trap):</b> In months 1–3, 6, and 9, <i>quote_signal</i> closely tracks true rate-per-mile (r = +0.45 to +0.48 overall; r = +0.993 on inliers). In months 4, 5, 7, and 10 it is inverted (r = -0.43 to -0.47). In month 8 and across all of validation (Nov–Dec 2025), it collapses to uncorrelated noise (mean ~2.05, std ~0.22, r ~ 0.00 vs. distance, weight, and equipment). We drop <i>quote_signal</i> completely.",
        "<b>Strict Future Horizon & Unseen Cities:</b> Validation is strictly out-of-time (Nov–Dec 2025) and introduces 8 unseen cities (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) affecting 1,447 loads (12.1%). We exclude raw city-ID memorization and rely on continuous spatial coordinates (pickup/delivery lat/lon, midpoint, deltas, Haversine distance, circuity).",
        "<b>Sign-Flipped & Missing Weights:</b> 292 training rows and 145 validation rows contain negative weights (-47,500 to -5,000 lb); taking <i>abs(weight)</i> restores valid [5,000, 47,500] lb loads. Missing weights (300 train; 165 val) are imputed with the training median plus a missingness indicator.",
        "<b>Missing market_index:</b> 374 training rows and 249 validation rows lack <i>market_index</i>. Because within-day variance is tiny (std ~0.025), missing values are imputed using the same-day median <i>market_index</i>.",
        "<b>Target Corruption Outliers:</b> 677 training loads (1.41%) exhibit extreme rate-per-mile corruption (&lt; 1.3 or &gt; 3.7 $/mi, spanning 0.33 to 14.13 $/mi). Filtering these outliers during training prevents L2 tree splits from distorting normal loads (cutting Fold-3 inlier RMSE from $198.29 to $83.43 even before hybridization).",
        "<b>Multiplicative Economics, Drift & Quarter-End Surges:</b> Equipment premiums scale multiplicatively with distance (+8.3% Flatbed, +13% Reefer over Dry Van). On top of weekly <i>market_index</i> cycles, rates exhibit steady secular upward drift across 2025 plus sharp quarter-end surges in late March, June, and September (implying a Q4 surge in late December).",
    ]
    for item in findings:
        story.append(Paragraph(f"• {item}", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Image("artifacts/figures/quote_signal_drift.png", width=6.9 * inch, height=2.52 * inch))
    story.append(Spacer(1, 8))

    # 2. Validation & Split Approach
    story.append(PageBreak())
    story.append(Paragraph("2. Train/Test Split & Validation Approach", h1_style))
    story.append(
        Paragraph(
            "A naive random K-Fold split fails on this dataset for two reasons: (1) it leaks future temporal "
            "drift and quarter-end patterns, and (2) it exploits <i>quote_signal</i> leakage in months 1–7, 9–10 "
            "while hiding its failure in month 8 and Nov–Dec. Therefore, we designed a three-part validation framework:",
            body_style,
        )
    )
    val_bullets = [
        "<b>3-Fold Expanding-Window Temporal CV:</b> Mimics the 2-month future validation horizon using strictly past training windows: Fold 1 (Jan–Apr → May–Jun), Fold 2 (Jan–Jun → Jul–Aug), and Fold 3 (Jan–Aug → Sep–Oct, matching a quarter-end + post-quarter pair like Nov–Dec).",
        f"<b>Unseen-City Stress Test:</b> Holds out 8 cities completely from Jan–Aug training and evaluates on Sep–Oct loads involving those unseen cities (n = {city_test['n_unseen_rows']:,}) vs. seen cities (n = {city_test['n_seen_rows']:,}).",
        "<b>quote_signal Regime Ablation:</b> Compares random 5-fold CV with <i>quote_signal</i> against out-of-time Month 8 evaluation (where <i>quote_signal</i> is pure noise, matching Nov–Dec).",
    ]
    for item in val_bullets:
        story.append(Paragraph(f"• {item}", bullet_style))

    # 3. Model Reasoning & Architecture
    story.append(Paragraph("3. Modeling Architecture: Hybrid Ridge + GBDT Ensemble", h1_style))
    story.append(
        Paragraph(
            "Pure gradient-boosted trees cannot extrapolate monotonic time features (<i>day_of_year</i>) beyond "
            "the Oct 31 training boundary, causing systematic underprediction in future months (Fold 3 bias = +$55.17). "
            "To solve this while retaining non-linear expressiveness, we built <b>HybridFreightRateModel</b> on "
            "<i>log(posted_rate / distance)</i>:",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Stage 1 — Standardized Ridge Backbone:</b> Models base multiplicative economics (<i>log_dist</i>, "
            "<i>inv_dist</i>, weight, <i>log(market_index)</i>, equipment, mid-lat/lon), quarter-end ramp/harmonic "
            "terms (<i>qend_ramp</i>, <i>qend_exp</i>, <i>sin/cos</i> of quarter progress), and linear annual drift "
            "(<i>t_year</i>) so temporal trends extrapolate smoothly into Nov–Dec 2025.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Stage 2 — Diverse GBDT Residual Ensemble:</b> LightGBM (40%), XGBoost (30%), and CatBoost (30%) "
            "learn non-linear spatial, distance, weight, and calendar interactions on the Ridge residuals—explicitly "
            "excluding monotonic <i>t_year</i>. Final predictions reconstruct <i>exp(ridge + ens_residual) × distance</i>.",
            bullet_style,
        )
    )

    story.append(PageBreak())

    # 4. Quantitative Validation Results
    story.append(Paragraph("4. Validation Results & Ablations", h1_style))

    cv_rows = [[
        "Model",
        "CV Inlier\nRMSE ($)",
        "CV Inlier\nMAE ($)",
        "CV Inlier\nR²",
        "CV Inlier\nMAPE",
        "Fold 3 Inlier\nRMSE ($)",
        "CV All-Row\nMAE ($)",
    ]]
    display_names = {
        "ridge": "Ridge Backbone",
        "lgb": "Hybrid LightGBM",
        "xgb": "Hybrid XGBoost",
        "cat": "Hybrid CatBoost",
        "ensemble": "Hybrid Ensemble (Final)",
    }
    for key in ["ridge", "lgb", "xgb", "cat", "ensemble"]:
        inl = mean_cv[key]["inliers"]
        al = mean_cv[key]["all"]
        f3_rmse = per_fold[2]["models"][key]["inliers"]["rmse"]
        cv_rows.append([
            display_names[key],
            f"{inl['rmse']:.2f}",
            f"{inl['mae']:.2f}",
            f"{inl['r2']:.5f}",
            f"{inl['mape_pct']:.2f}%",
            f"{f3_rmse:.2f}",
            f"{al['mae']:.2f}",
        ])

    t1 = Table(cv_rows, colWidths=[1.65 * inch, 0.92 * inch, 0.88 * inch, 0.80 * inch, 0.82 * inch, 0.98 * inch, 0.95 * inch])
    t1.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), TEAL),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
            ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, LIGHT_BG]),
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#DCEEEF")),
            ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(t1)
    story.append(Spacer(1, 8))

    abl_rows = [
        ["Validation Experiment", "RMSE ($)", "MAE ($)", "R²", "MAPE"],
        [
            "Random 5-Fold CV WITH quote_signal (Misleading Leakage)",
            f"{q_abl['random_cv_with_quote_signal']['rmse']:.2f}",
            f"{q_abl['random_cv_with_quote_signal']['mae']:.2f}",
            f"{q_abl['random_cv_with_quote_signal']['r2']:.5f}",
            f"{q_abl['random_cv_with_quote_signal']['mape_pct']:.2f}%",
        ],
        [
            "Month 8 Temporal Test WITH quote_signal (Collapses)",
            f"{q_abl['month8_naive_lgb_with_quote_signal']['rmse']:.2f}",
            f"{q_abl['month8_naive_lgb_with_quote_signal']['mae']:.2f}",
            f"{q_abl['month8_naive_lgb_with_quote_signal']['r2']:.5f}",
            f"{q_abl['month8_naive_lgb_with_quote_signal']['mape_pct']:.2f}%",
        ],
        [
            "Month 8 Temporal Test — Hybrid Ensemble (No quote_signal)",
            f"{q_abl['month8_hybrid_without_quote_signal']['rmse']:.2f}",
            f"{q_abl['month8_hybrid_without_quote_signal']['mae']:.2f}",
            f"{q_abl['month8_hybrid_without_quote_signal']['r2']:.5f}",
            f"{q_abl['month8_hybrid_without_quote_signal']['mape_pct']:.2f}%",
        ],
        [
            "Unseen-City Stress Test: Seen Cities (Fold 3)",
            f"{city_test['seen_inliers']['rmse']:.2f}",
            f"{city_test['seen_inliers']['mae']:.2f}",
            f"{city_test['seen_inliers']['r2']:.5f}",
            f"{city_test['seen_inliers']['mape_pct']:.2f}%",
        ],
        [
            "Unseen-City Stress Test: 8 Held-Out Unseen Cities (Fold 3)",
            f"{city_test['unseen_inliers']['rmse']:.2f}",
            f"{city_test['unseen_inliers']['mae']:.2f}",
            f"{city_test['unseen_inliers']['r2']:.5f}",
            f"{city_test['unseen_inliers']['mape_pct']:.2f}%",
        ],
    ]
    t2 = Table(abl_rows, colWidths=[3.5 * inch, 0.85 * inch, 0.85 * inch, 0.9 * inch, 0.9 * inch])
    t2.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), TEAL),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(t2)
    story.append(Spacer(1, 8))
    story.append(Image("artifacts/figures/model_cv_performance.png", width=6.9 * inch, height=2.52 * inch))
    story.append(PageBreak())

    # 5. December Chart & Prediction Summary
    story.append(Paragraph("5. Fixed December 2025 Prediction Chart (score.py)", h1_style))
    story.append(
        Paragraph(
            f"Trained on all {pred_data['n_train_inliers']:,} cleaned inliers from <i>train_test.csv</i>, the final "
            f"Hybrid Ensemble predicts all {pred_data['n_val_predictions']:,} validation loads (range "
            f"${pred_data['val_pred_min']:,.2f} – ${pred_data['val_pred_max']:,.2f}, median "
            f"${pred_data['val_pred_median']:,.2f}) and the 31 fixed December loads (Lexington → Fort Wayne, 360 mi, "
            f"Dry Van, 32,000 lb; range ${pred_data['dec_pred_min']:,.2f} – ${pred_data['dec_pred_max']:,.2f}). "
            "Because December 2025 inherits both weekly market tightness (Thursday peaks, Sunday troughs) and the Q4 "
            "quarter-end surge observed in March, June, and September, rates step up smoothly across late December.",
            body_style,
        )
    )
    story.append(Spacer(1, 4))
    story.append(Image("scorer_results/candidate_december.png", width=6.9 * inch, height=3.05 * inch))

    doc.build(story)


def build_docx(eval_data: dict, pred_data: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    title = doc.add_heading("Freight Rate Prediction Challenge — Technical Report", level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(0x06, 0x4A, 0x56)

    doc.add_paragraph(
        "Validation Strategy, Data Quality Remediation, Hybrid Modeling & December 2025 Forecast"
    )

    doc.add_heading("1. Exploratory Findings & Data Quality Remediation", level=1)
    doc.add_paragraph(
        "Analysis of train_test.csv (48,000 loads, Jan–Oct 2025) and validation.csv (12,000 loads, Nov–Dec 2025) "
        "revealed six critical characteristics:"
    )
    for b in [
        "quote_signal Regime Collapse: Tracks RPM in months 1–3, 6, 9 (r = +0.993 on inliers), inverts in months 4, 5, 7, 10 (r ~ -0.46), and collapses to uncorrelated noise in month 8 and throughout validation (Nov–Dec 2025). Excluded from modeling.",
        "8 Unseen Validation Cities: 1,447 validation loads (12.1%) involve 8 cities absent from training. Spatial features use continuous lat/lon geometry rather than memorized city IDs.",
        "Negative & Missing Weights: 292 train and 145 val rows have sign-flipped negative weights; fixed via abs(weight) and median imputation + missing indicator.",
        "Missing market_index: 374 train and 249 val rows imputed via same-day median market_index (within-day std ~0.025).",
        "Target Outliers: 677 train loads (1.41%) have extreme RPM corruption (<1.3 or >3.7 $/mi). Filtering during training prevents severe L2 tree distortion.",
        "Multiplicative Structure & Quarter-End Surges: Equipment premiums scale multiplicatively; rates exhibit linear annual drift plus sharp quarter-end surges in months 3, 6, 9 (and Q4 in December).",
    ]:
        doc.add_paragraph(b, style="List Bullet")

    doc.add_picture("artifacts/figures/quote_signal_drift.png", width=Inches(6.3))

    doc.add_heading("2. Validation & Split Approach", level=1)
    doc.add_paragraph(
        "Instead of random K-Fold (which leaks future drift and quote_signal), we used a 3-fold expanding-window "
        "temporal CV (Jan–Apr → May–Jun, Jan–Jun → Jul–Aug, Jan–Aug → Sep–Oct), an 8-city unseen-city stress test, "
        "and a Month 8 quote_signal regime ablation."
    )

    doc.add_heading("3. Hybrid Ridge + GBDT Ensemble Results", level=1)
    mean_cv = eval_data["temporal_cv"]["mean_cv"]
    per_fold = eval_data["temporal_cv"]["per_fold"]
    tbl = doc.add_table(rows=1, cols=6)
    tbl.style = "Table Grid"
    hdr = tbl.rows[0].cells
    for idx, text in enumerate(["Model", "CV Inlier RMSE", "CV Inlier MAE", "CV Inlier R²", "CV MAPE", "Fold 3 RMSE"]):
        hdr[idx].text = text
    for key, label in [
        ("ridge", "Ridge Backbone"),
        ("lgb", "Hybrid LightGBM"),
        ("xgb", "Hybrid XGBoost"),
        ("cat", "Hybrid CatBoost"),
        ("ensemble", "Hybrid Ensemble (Final)"),
    ]:
        row = tbl.add_row().cells
        inl = mean_cv[key]["inliers"]
        row[0].text = label
        row[1].text = f"${inl['rmse']:.2f}"
        row[2].text = f"${inl['mae']:.2f}"
        row[3].text = f"{inl['r2']:.5f}"
        row[4].text = f"{inl['mape_pct']:.2f}%"
        row[5].text = f"${per_fold[2]['models'][key]['inliers']['rmse']:.2f}"

    doc.add_paragraph("")
    doc.add_picture("artifacts/figures/model_cv_performance.png", width=Inches(6.3))

    doc.add_heading("4. Fixed December 2025 Prediction Chart (score.py)", level=1)
    doc.add_paragraph(
        f"Final validation predictions (12,000 rows) span ${pred_data['val_pred_min']:,.2f} to "
        f"${pred_data['val_pred_max']:,.2f} (median ${pred_data['val_pred_median']:,.2f}). "
        f"December fixed-lane predictions span ${pred_data['dec_pred_min']:,.2f} to "
        f"${pred_data['dec_pred_max']:,.2f}, reflecting weekly market cycles and the Q4 surge."
    )
    doc.add_picture("scorer_results/candidate_december.png", width=Inches(6.3))
    doc.save(str(out_path))


def main() -> None:
    eval_data, pred_data = load_artifacts()
    pdf_path = Path("report/Freight_Rate_ML_Report.pdf")
    docx_path = Path("report/Freight_Rate_ML_Report.docx")
    build_pdf(eval_data, pred_data, pdf_path)
    build_docx(eval_data, pred_data, docx_path)
    print(f"Created {pdf_path} and {docx_path}")


if __name__ == "__main__":
    main()
