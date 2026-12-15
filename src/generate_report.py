from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, RGBColor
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


def _styled_table(rows: list[list[str]], col_widths: list[float], highlight_last: bool = False) -> Table:
    tbl = Table(rows, colWidths=col_widths)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.0),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]
    if highlight_last:
        cmds.extend([
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#DCEEEF")),
            ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ])
    tbl.setStyle(TableStyle(cmds))
    return tbl


def build_pdf(eval_data: dict, pred_data: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=19,
        textColor=TEAL,
        spaceAfter=4,
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10.2,
        textColor=colors.HexColor("#455A60"),
        spaceAfter=12,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        textColor=TEAL,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.4,
        leading=13.0,
        textColor=SLATE,
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=14,
        bulletIndent=4,
        spaceAfter=3.5,
    )

    out_inv = eval_data["outlier_investigation"]
    out_cnt = out_inv["counts"]
    oracle_all = out_inv["clean_month_oracle_bound"]["all"]
    oracle_inl = out_inv["clean_month_oracle_bound"]["inliers"]
    strat = out_inv["strategy_comparison_fold4"]

    tuning = eval_data["hyperparameter_tuning"]
    cv = eval_data["temporal_cv"]
    mean_cv4 = cv["mean_cv_4fold"]
    per_fold = cv["per_fold"]
    w_opt = cv["oof_optimized_weights"]
    city_cv = eval_data["unseen_city_cv"]
    q_abl = eval_data["quote_signal_ablation"]

    story = []
    story.append(Paragraph("Freight Rate Prediction Challenge — Technical Report", title_style))
    story.append(
        Paragraph(
            "Outlier Audit, Leakage-Free Temporal & Unseen-City Validation, OOF Ensemble Optimization & Diagnostics",
            subtitle_style,
        )
    )

    # 1. Data Findings & Outlier Investigation
    story.append(Paragraph("1. Exploratory Findings & Outlier Audit (677 Excluded Rows)", h1_style))
    story.append(
        Paragraph(
            f"<b>train_test.csv</b> contains {out_cnt['total_train']:,} loads (Jan–Oct 2025) and "
            "<b>validation.csv</b> contains 12,000 future loads (Nov–Dec 2025). Auditing both datasets revealed "
            "six key structural properties:",
            body_style,
        )
    )
    findings = [
        "<b>quote_signal Regime Collapse (Leakage Trap):</b> Tracks RPM in months 1–3, 6, 9 (r = +0.993 on inliers), inverts in months 4, 5, 7, 10 (r ≈ -0.46), and degrades to uncorrelated noise in month 8 and throughout Nov–Dec validation (mean ≈ 2.05, std ≈ 0.22, r ≈ 0.00 vs. distance/weight/equipment). Excluded completely.",
        "<b>Future Horizon & 8 Unseen Cities:</b> Validation is strictly out-of-time and adds 8 unseen cities (1,447 loads, 12.1%). Spatial modeling uses continuous coordinates, midpoint/deltas, Haversine distance, circuity, bearing, and US-center distances.",
        "<b>Negative & Missing Inputs:</b> 292 train / 145 val rows have negative weights fixed via <i>abs(weight)</i> + indicator; 300 train / 165 val missing weights imputed via training median; 374 train / 249 val missing <i>market_index</i> imputed via same-day peer medians or training DOW fallback.",
        f"<b>Justifying the 677 Excluded Outliers:</b> Filtering <i>rpm ∈ [1.3, 3.7]</i> retains {out_cnt['inliers']:,} loads (actual span [{out_cnt['inlier_rpm_min']:.3f}, {out_cnt['inlier_rpm_max']:.3f}] $/mi) and excludes {out_cnt['total_excluded']} spikes ({out_cnt['low_outliers']} low ≤ {out_cnt['low_outlier_rpm_max']:.3f}; {out_cnt['high_outliers']} high ≥ {out_cnt['high_outlier_rpm_min']:.3f}). In clean months (1,2,3,6,9), every row inside [1.3, 3.7] matches <i>quote_signal</i> within {out_cnt['clean_month_inliers_max_q_diff']:.4f} $/mi, while every excluded row diverges by ≥ {out_cnt['clean_month_outliers_min_q_diff']:.4f} $/mi.",
        f"<b>Why All-Row RMSE (~$601–$630) Exceeds Inlier RMSE (~$49–$53):</b> Even an oracle predictor using uncorrupted clean-month <i>quote_signal × distance</i> (inlier RMSE ${oracle_inl['rmse']:.2f}) incurs <b>${oracle_all['rmse']:.2f}</b> all-row RMSE (${oracle_all['mae']:.2f} MAE) due to the ~1.41% corrupted targets.",
    ]
    for item in findings:
        story.append(Paragraph(f"• {item}", bullet_style))

    story.append(Spacer(1, 4))
    out_rows = [
        ["Fold 4 Outlier Strategy (Jan–Aug → Sep–Oct)", "Inlier RMSE ($)", "Inlier MAE ($)", "All-Row RMSE ($)", "All-Row MAE ($)"],
        ["All Rows — L2 Loss", f"{strat['all_rows_l2']['inliers']['rmse']:.2f}", f"{strat['all_rows_l2']['inliers']['mae']:.2f}", f"{strat['all_rows_l2']['all']['rmse']:.2f}", f"{strat['all_rows_l2']['all']['mae']:.2f}"],
        ["All Rows — Huber Loss", f"{strat['all_rows_huber']['inliers']['rmse']:.2f}", f"{strat['all_rows_huber']['inliers']['mae']:.2f}", f"{strat['all_rows_huber']['all']['rmse']:.2f}", f"{strat['all_rows_huber']['all']['mae']:.2f}"],
        ["All Rows — Winsorized RPM [1.3, 3.7]", f"{strat['winsorized_rpm']['inliers']['rmse']:.2f}", f"{strat['winsorized_rpm']['inliers']['mae']:.2f}", f"{strat['winsorized_rpm']['all']['rmse']:.2f}", f"{strat['winsorized_rpm']['all']['mae']:.2f}"],
        ["All Rows — L1 (Median) Loss", f"{strat['all_rows_l1']['inliers']['rmse']:.2f}", f"{strat['all_rows_l1']['inliers']['mae']:.2f}", f"{strat['all_rows_l1']['all']['rmse']:.2f}", f"{strat['all_rows_l1']['all']['mae']:.2f}"],
        ["Inlier-Filtered [1.3, 3.7] + L2 (Selected)", f"{strat['inlier_filtered']['inliers']['rmse']:.2f}", f"{strat['inlier_filtered']['inliers']['mae']:.2f}", f"{strat['inlier_filtered']['all']['rmse']:.2f}", f"{strat['inlier_filtered']['all']['mae']:.2f}"],
    ]
    story.append(_styled_table(out_rows, [2.75 * inch, 1.1 * inch, 1.1 * inch, 1.15 * inch, 1.1 * inch], highlight_last=True))
    story.append(Spacer(1, 6))
    story.append(Image("artifacts/figures/quote_signal_drift.png", width=6.9 * inch, height=2.45 * inch))

    # 2. Validation Design & Hybrid Architecture
    story.append(PageBreak())
    story.append(Paragraph("2. Leakage-Free Validation & Modeling Architecture", h1_style))
    story.append(
        Paragraph(
            "All preprocessing statistics (weight/DOW market medians and city coordinates) are fit strictly inside "
            "each training fold (zero validation coupling). Our validation protocol consists of:",
            body_style,
        )
    )
    for item in [
        "<b>4-Fold Expanding-Window Temporal CV:</b> Fold 1 (Jan–Feb → Mar–Apr), Fold 2 (Jan–Apr → May–Jun), Fold 3 (Jan–Jun → Jul–Aug), and strictly held-out Fold 4 (Jan–Aug → Sep–Oct).",
        "<b>Temporal Hyperparameter Tuning (Folds 1–3 Only):</b> Selected Ridge α = "
        f"{tuning['best_ridge_alpha']:g} (vs. default 10.0), LightGBM (num_leaves={tuning['best_lgb_params']['num_leaves']}, n_estimators={tuning['best_lgb_params']['n_estimators']}), "
        f"XGBoost (max_depth={tuning['best_xgb_params']['max_depth']}, n_estimators={tuning['best_xgb_params']['n_estimators']}), and "
        f"CatBoost (depth={tuning['best_cat_params']['depth']}, l2_leaf_reg={tuning['best_cat_params']['l2_leaf_reg']}).",
        f"<b>OOF Simplex Ensemble Optimization (Folds 1–3 Only):</b> Minimized RMSE over out-of-fold predictions on the probability simplex, yielding weights <b>LGB={w_opt['lgb']:.4f}, XGB={w_opt['xgb']:.4f}, CAT={w_opt['cat']:.4f}</b>.",
        "<b>4-Fold Unseen-City GroupKFold:</b> Partitions cities into 4 disjoint 8-city holdout groups evaluated on Sep–Oct loads touching unseen cities.",
        "<b>Hybrid Architecture:</b> Stage 1 Ridge fits <i>log(RPM)</i> linear drift (<i>t_year</i>), quarter-end surges, and base economics; Stage 2 GBDT ensemble fits non-linear spatial/route/calendar residuals without <i>t_year</i> so trees never freeze at Oct 31.",
    ]:
        story.append(Paragraph(f"• {item}", bullet_style))

    story.append(Spacer(1, 4))
    cv_rows = [[
        "Model (4-Fold Expanding CV)",
        "Inlier\nRMSE ($)",
        "Inlier\nMAE ($)",
        "Inlier\nR²",
        "Inlier\nMAPE",
        "Fold 4\nRMSE ($)",
        "All-Row\nRMSE ($)",
        "All-Row\nMAE ($)",
    ]]
    names = {
        "ridge": "Ridge Backbone",
        "lgb": "Hybrid LightGBM",
        "xgb": "Hybrid XGBoost",
        "cat": "Hybrid CatBoost",
        "ensemble": "OOF-Weighted Ensemble",
    }
    for k in ["ridge", "lgb", "xgb", "cat", "ensemble"]:
        inl = mean_cv4[k]["inliers"]
        al = mean_cv4[k]["all"]
        f4_r = per_fold[3]["models"][k]["inliers"]["rmse"]
        cv_rows.append([
            names[k],
            f"{inl['rmse']:.2f}",
            f"{inl['mae']:.2f}",
            f"{inl['r2']:.5f}",
            f"{inl['mape_pct']:.2f}%",
            f"{f4_r:.2f}",
            f"{al['rmse']:.2f}",
            f"{al['mae']:.2f}",
        ])
    story.append(_styled_table(cv_rows, [1.55 * inch, 0.78 * inch, 0.75 * inch, 0.75 * inch, 0.72 * inch, 0.78 * inch, 0.85 * inch, 0.82 * inch], highlight_last=True))
    story.append(Spacer(1, 6))

    abl_rows = [
        ["Generalization & Leakage Checks", "RMSE ($)", "MAE ($)", "R²", "MAPE"],
        ["Random 5-Fold CV WITH quote_signal (Leakage Trap)", f"{q_abl['random_cv_with_quote_signal']['rmse']:.2f}", f"{q_abl['random_cv_with_quote_signal']['mae']:.2f}", f"{q_abl['random_cv_with_quote_signal']['r2']:.5f}", f"{q_abl['random_cv_with_quote_signal']['mape_pct']:.2f}%"],
        ["Month 8 Temporal Test WITH quote_signal (Collapses)", f"{q_abl['month8_naive_lgb_with_quote_signal']['rmse']:.2f}", f"{q_abl['month8_naive_lgb_with_quote_signal']['mae']:.2f}", f"{q_abl['month8_naive_lgb_with_quote_signal']['r2']:.5f}", f"{q_abl['month8_naive_lgb_with_quote_signal']['mape_pct']:.2f}%"],
        ["Month 8 Temporal Test — Hybrid Ensemble (No quote_signal)", f"{q_abl['month8_hybrid_without_quote_signal']['rmse']:.2f}", f"{q_abl['month8_hybrid_without_quote_signal']['mae']:.2f}", f"{q_abl['month8_hybrid_without_quote_signal']['r2']:.5f}", f"{q_abl['month8_hybrid_without_quote_signal']['mape_pct']:.2f}%"],
        ["4-Fold City CV: Seen Cities (Sep–Oct Inliers)", f"{city_cv['mean_seen_inliers']['rmse']:.2f}", f"{city_cv['mean_seen_inliers']['mae']:.2f}", f"{city_cv['mean_seen_inliers']['r2']:.5f}", f"{city_cv['mean_seen_inliers']['mape_pct']:.2f}%"],
        ["4-Fold City CV: 8 Unseen Cities/Fold (Sep–Oct Inliers)", f"{city_cv['mean_unseen_inliers']['rmse']:.2f}", f"{city_cv['mean_unseen_inliers']['mae']:.2f}", f"{city_cv['mean_unseen_inliers']['r2']:.5f}", f"{city_cv['mean_unseen_inliers']['mape_pct']:.2f}%"],
    ]
    story.append(_styled_table(abl_rows, [3.6 * inch, 0.85 * inch, 0.85 * inch, 0.95 * inch, 0.95 * inch]))
    story.append(Spacer(1, 6))
    story.append(Image("artifacts/figures/model_cv_performance.png", width=6.9 * inch, height=2.45 * inch))

    # 3. SHAP & Residual Diagnostics
    story.append(PageBreak())
    story.append(Paragraph("3. TreeSHAP Feature Attribution & Residual Diagnostics", h1_style))
    story.append(
        Paragraph(
            "Exact ensemble TreeSHAP attributions on 2,000 Fold 4 loads confirm that Stage 1 Ridge captures linear "
            "distance scaling, equipment multipliers, market index, and temporal drift, while Stage 2 GBDTs refine "
            "non-linear geography (<i>mid_lon</i>, <i>pickup/delivery lat/lon</i>, <i>delivery/pickup_center_dist</i>), "
            "weight curves, and day-of-week residuals (<i>cos_dow</i>).",
            body_style,
        )
    )
    story.append(Image("artifacts/figures/shap_importance.png", width=6.9 * inch, height=2.6 * inch))
    story.append(Spacer(1, 6))
    story.append(Image("artifacts/figures/residual_diagnostics.png", width=6.9 * inch, height=4.75 * inch))

    # 4. Fixed December Prediction Chart
    story.append(PageBreak())
    story.append(Paragraph("4. Final Validation Summary & Fixed December 2025 Chart (score.py)", h1_style))
    story.append(
        Paragraph(
            f"Trained on all {pred_data['n_train_inliers']:,} clean inliers with OOF-optimized weights "
            f"(LGB={pred_data['weights']['lgb']:.3f}, XGB={pred_data['weights']['xgb']:.3f}, "
            f"CAT={pred_data['weights']['cat']:.3f}), the final model predicts {pred_data['n_val_predictions']:,} "
            f"validation loads (range ${pred_data['val_pred_min']:,.2f}–${pred_data['val_pred_max']:,.2f}, median "
            f"${pred_data['val_pred_median']:,.2f}) and 31 fixed December loads (Lexington → Fort Wayne, 360 mi, "
            f"Dry Van, 32,000 lb; range ${pred_data['dec_pred_min']:,.2f}–${pred_data['dec_pred_max']:,.2f}). "
            "Limitations: residual bias in Fold 3/4 (+$14.30 in Sep–Oct) reflects mild macro-drift uncertainty "
            "across a 2-month horizon, and extreme corrupted target spikes (~1.4%) remain unpredictable by design.",
            body_style,
        )
    )
    story.append(Spacer(1, 6))
    story.append(Image("scorer_results/candidate_december.png", width=6.9 * inch, height=3.05 * inch))
    doc.build(story)


def build_docx(eval_data: dict, pred_data: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    title = doc.add_heading("Freight Rate Prediction Challenge — Technical Report", level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(0x06, 0x4A, 0x56)

    out_cnt = eval_data["outlier_investigation"]["counts"]
    mean_cv4 = eval_data["temporal_cv"]["mean_cv_4fold"]
    per_fold = eval_data["temporal_cv"]["per_fold"]
    w_opt = eval_data["temporal_cv"]["oof_optimized_weights"]
    city_cv = eval_data["unseen_city_cv"]

    doc.add_heading("1. Exploratory Findings & Outlier Audit", level=1)
    for b in [
        "quote_signal Regime Collapse: Tracks RPM in months 1–3, 6, 9, inverts in months 4, 5, 7, 10, and collapses to noise in month 8 and Nov–Dec validation. Excluded from features.",
        f"677 Excluded Outliers: {out_cnt['low_outliers']} low (<1.3 $/mi) and {out_cnt['high_outliers']} high (>3.7 $/mi) spikes verified as corrupted targets against clean-month ground truth (all genuine loads lie in [{out_cnt['inlier_rpm_min']:.3f}, {out_cnt['inlier_rpm_max']:.3f}] $/mi).",
        "Leakage-Free Preprocessing: abs(weight) + negative/missing indicators; same-day peer/DOW market_index imputation; ReferenceStats fit strictly on training folds.",
    ]:
        doc.add_paragraph(b, style="List Bullet")
    doc.add_picture("artifacts/figures/quote_signal_drift.png", width=Inches(6.3))

    doc.add_heading("2. Validation & OOF Ensemble Results", level=1)
    doc.add_paragraph(
        f"4-fold expanding temporal CV with Folds 1–3 tuning and OOF simplex weights "
        f"(LGB={w_opt['lgb']:.4f}, XGB={w_opt['xgb']:.4f}, CAT={w_opt['cat']:.4f}). "
        f"4-fold unseen-city GroupKFold achieved RMSE=${city_cv['mean_unseen_inliers']['rmse']:.2f} "
        f"(seen=${city_cv['mean_seen_inliers']['rmse']:.2f})."
    )
    tbl = doc.add_table(rows=1, cols=7)
    tbl.style = "Table Grid"
    hdr = tbl.rows[0].cells
    for idx, text in enumerate(["Model", "Inlier RMSE", "Inlier MAE", "Inlier R²", "Fold 4 RMSE", "All RMSE", "All MAE"]):
        hdr[idx].text = text
    for key, label in [
        ("ridge", "Ridge Backbone"),
        ("lgb", "Hybrid LightGBM"),
        ("xgb", "Hybrid XGBoost"),
        ("cat", "Hybrid CatBoost"),
        ("ensemble", "OOF-Weighted Ensemble"),
    ]:
        row = tbl.add_row().cells
        inl, al = mean_cv4[key]["inliers"], mean_cv4[key]["all"]
        row[0].text = label
        row[1].text = f"${inl['rmse']:.2f}"
        row[2].text = f"${inl['mae']:.2f}"
        row[3].text = f"{inl['r2']:.5f}"
        row[4].text = f"${per_fold[3]['models'][key]['inliers']['rmse']:.2f}"
        row[5].text = f"${al['rmse']:.2f}"
        row[6].text = f"${al['mae']:.2f}"

    doc.add_paragraph("")
    doc.add_picture("artifacts/figures/model_cv_performance.png", width=Inches(6.3))
    doc.add_heading("3. SHAP Feature Attribution & Residual Diagnostics", level=1)
    doc.add_picture("artifacts/figures/shap_importance.png", width=Inches(6.3))
    doc.add_picture("artifacts/figures/residual_diagnostics.png", width=Inches(6.3))

    doc.add_heading("4. Fixed December 2025 Prediction Chart (score.py)", level=1)
    doc.add_paragraph(
        f"Final validation predictions (12,000 rows): ${pred_data['val_pred_min']:,.2f} to "
        f"${pred_data['val_pred_max']:,.2f} (median ${pred_data['val_pred_median']:,.2f}). "
        f"December fixed-lane predictions: ${pred_data['dec_pred_min']:,.2f} to ${pred_data['dec_pred_max']:,.2f}."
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
