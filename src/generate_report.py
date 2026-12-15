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
    """Load verified evaluation and prediction summary JSON artifacts."""
    with open("artifacts/evaluation_metrics.json", encoding="utf-8") as f:
        eval_data = json.load(f)
    with open("artifacts/prediction_summary.json", encoding="utf-8") as f:
        pred_data = json.load(f)
    return eval_data, pred_data


def _styled_table(
    rows: list[list[str]],
    col_widths: list[float],
    highlight_last: bool = False,
    font_size: float = 7.8,
) -> Table:
    """Create a consistently styled ReportLab table."""
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.0),
    ]
    if highlight_last:
        cmds.extend(
            [
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#DCEEEF")),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
            ]
        )
    tbl.setStyle(TableStyle(cmds))
    return tbl


def build_pdf(eval_data: dict, pred_data: dict, out_path: Path) -> None:
    """Generate the comprehensive technical assessment report in PDF format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=17.5,
        textColor=TEAL,
        spaceAfter=3,
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#455A60"),
        spaceAfter=9,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=11.8,
        textColor=TEAL,
        spaceBefore=6,
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.0,
        textColor=SLATE,
        spaceBefore=5,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=8.9,
        leading=12.2,
        textColor=SLATE,
        spaceAfter=4,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=12,
        bulletIndent=3,
        spaceAfter=2.8,
    )

    out_inv = eval_data["outlier_investigation"]
    out_cnt = out_inv["counts"]
    thresh_folds = out_inv["threshold_stability_across_folds"]
    oracle_all = out_inv["clean_month_oracle_bound"]["all"]
    oracle_inl = out_inv["clean_month_oracle_bound"]["inliers"]
    strat = out_inv["strategy_comparison_4fold"]

    tuning = eval_data["hyperparameter_tuning"]
    cv = eval_data["temporal_cv"]
    dev_cv = cv["development_cv_folds_1_to_3"]
    f4_cv = cv["final_holdout_fold_4"]
    w_opt = cv["oof_optimized_weights"]
    conf = cv["conformal_uncertainty_90pct"]
    resid = cv["holdout_fold4_residual_breakdown"]

    city_cv = eval_data["unseen_city_cv"]
    causal_abl = eval_data["causal_route_ablation"]
    q_abl = eval_data["quote_signal_ablation"]
    dec_cmp = pred_data["december_market_index_comparison"]

    story = []

    # ---------------- PAGE 1: Data Findings & Outlier Investigation ----------------
    story.append(Paragraph("Freight Rate Prediction Challenge — Technical Report", title_style))
    story.append(
        Paragraph(
            "Outlier Audit, Leakage-Free Temporal & Unseen-City Validation, OOF Ensemble Optimization & Diagnostics",
            subtitle_style,
        )
    )

    story.append(Paragraph("1. Exploratory Audit & Investigation of the 677 Excluded Outliers", h1_style))
    story.append(
        Paragraph(
            f"<b>Dataset Scope:</b> <i>train_test.csv</i> contains {out_cnt['total_train']:,} loads (Jan–Oct 2025) across 56 cities; "
            f"<i>validation.csv</i> contains 12,000 unlabeled future loads (Nov–Dec 2025) introducing 8 unseen cities "
            f"(1,447 loads, 12.1%; 64 unique cities total across pickup ∪ delivery). Cleaning repairs 292 train / 145 val "
            "negative weights (<i>abs(weight)</i> + flag), imputes 300 train / 165 val missing weights (train median), "
            "and imputes 374 train / 249 val missing <i>market_index</i> via same-day peer median or training DOW fallback.",
            body_style,
        )
    )
    thresh_pcts = ", ".join(f"{t['excluded_pct']:.2f}%" for t in thresh_folds)
    findings = [
        f"<b>Why 677 Rows Are Excluded (rpm ∉ [1.3, 3.7]):</b> Retain {out_cnt['inliers']:,} inliers "
        f"(actual span [{out_cnt['inlier_rpm_min']:.3f}, {out_cnt['inlier_rpm_max']:.3f}] $/mi) and remove "
        f"{out_cnt['total_excluded']} ({out_cnt['excluded_pct']:.2f}%) extreme targets ({out_cnt['low_outliers']} low "
        f"≤ {out_cnt['low_outlier_rpm_max']:.3f}; {out_cnt['high_outliers']} high ≥ {out_cnt['high_outlier_rpm_min']:.3f} $/mi), "
        "leaving an empty gap with zero genuine transactions near the boundaries. Clean months (1,2,3,6,9) prove every "
        f"inlier matches uncorrupted <i>quote_signal</i> within {out_cnt['clean_month_inliers_max_q_diff']:.4f} $/mi, "
        f"while every excluded row diverges by ≥ {out_cnt['clean_month_outliers_min_q_diff']:.4f} $/mi.",
        f"<b>Profile of Excluded Rows:</b> Spread uniformly across equipment (Dry Van: {out_cnt['excluded_by_equipment']['Dry Van']}, "
        f"Reefer: {out_cnt['excluded_by_equipment']['Reefer']}, Flatbed: {out_cnt['excluded_by_equipment']['Flatbed']}), "
        f"median distance ({out_cnt['excluded_distance_median']:.1f} vs {out_cnt['inlier_distance_median']:.1f} mi), and "
        f"median weight ({out_cnt['excluded_weight_median']:,.0f} vs {out_cnt['inlier_weight_median']:,.0f} lb) — confirming target corruption rather than a real market segment.",
        f"<b>Chronological Threshold Stability & Oracle Bound:</b> Excluded rate stays stable across Folds 1–4 "
        f"({thresh_pcts}). Even an oracle clean-month predictor "
        f"(<i>quote_signal × distance</i>, inlier RMSE ${oracle_inl['rmse']:.2f}) incurs <b>${oracle_all['rmse']:.2f}</b> "
        f"all-row RMSE (${oracle_all['mae']:.2f} MAE) due to corrupted targets, explaining the inlier vs. all-row gap.",
    ]
    for item in findings:
        story.append(Paragraph(f"• {item}", bullet_style))

    story.append(Spacer(1, 3))
    strat_rows = [
        [
            "4-Fold Outlier Handling Strategy\n(Same Hybrid Pipeline)",
            "Dev F1–3\nInlier RMSE",
            "Dev F1–3\nAll RMSE",
            "Holdout F4\nInlier RMSE",
            "Holdout F4\nInlier MAE",
            "Holdout F4\nAll RMSE",
            "Holdout F4\nAll MAE",
        ],
    ]
    strat_labels = [
        ("all_rows_l2", "All Rows — L2 Loss"),
        ("all_rows_huber", "All Rows — Huber Loss"),
        ("winsorized_rpm", "All Rows — Winsorized [1.3, 3.7]"),
        ("all_rows_l1", "All Rows — L1 (Median) Loss"),
        ("inlier_filtered", "Inlier-Filtered [1.3, 3.7] + L2 (Selected)"),
    ]
    for key, label in strat_labels:
        d_m = strat[key]["dev_folds_1_to_3"]
        h_m = strat[key]["holdout_fold_4"]
        strat_rows.append(
            [
                label,
                f"${d_m['inliers']['rmse']:.2f}",
                f"${d_m['all']['rmse']:.2f}",
                f"${h_m['inliers']['rmse']:.2f}",
                f"${h_m['inliers']['mae']:.2f}",
                f"${h_m['all']['rmse']:.2f}",
                f"${h_m['all']['mae']:.2f}",
            ]
        )
    story.append(
        _styled_table(
            strat_rows,
            [2.4 * inch, 0.82 * inch, 0.82 * inch, 0.86 * inch, 0.84 * inch, 0.84 * inch, 0.82 * inch],
            highlight_last=True,
            font_size=7.5,
        )
    )
    story.append(Spacer(1, 5))
    story.append(Image("artifacts/figures/outlier_analysis.png", width=7.2 * inch, height=2.55 * inch))

    # ---------------- PAGE 2: Leakage Control, Architecture & Temporal CV ----------------
    story.append(PageBreak())
    story.append(Paragraph("2. Leakage-Free Architecture, Development CV & Holdout Fold 4", h1_style))
    story.append(
        Paragraph(
            "<b>Inference-Time Field Rules & Zero Leakage:</b> <i>ReferenceStats</i> (weight median, DOW market medians, "
            "equipment mode, city coordinates) are fit strictly on training data inside each fold—never on validation rows. "
            "<i>validation.csv</i> legitimately supplies unlabeled load inputs including observed <i>market_index</i> (zero targets exist). "
            "<b>quote_signal</b> is excluded completely: it tracks RPM in months 1–3/6/9 (r = +0.993), inverts in months 4/5/7/10 "
            "(r ≈ -0.46), and collapses to noise in Month 8 and Nov–Dec validation.",
            body_style,
        )
    )
    for item in [
        f"<b>Stage 1 Ridge (α={tuning['best_ridge_alpha']:g}) + Stage 2 GBDTs:</b> Ridge fits <i>log(RPM)</i> linear time drift (<i>t_year</i>), "
        "quarter-end surges, distance, weight, and equipment; GBDTs fit non-linear spatial/calendar residuals without <i>t_year</i> so trees generalize beyond Oct 31.",
        f"<b>Development Selection (Folds 1–3 Only) vs. Untouched Holdout (Fold 4):</b> Hyperparameters and OOF simplex weights "
        f"(<b>LGB={w_opt['lgb']:.4f}, XGB={w_opt['xgb']:.4f}, CAT={w_opt['cat']:.4f}</b>) are fit strictly on Folds 1–3; Fold 4 (Jan–Aug → Sep–Oct) remains untouched.",
        f"<b>Causal Route History Rejected:</b> Adding strictly prior (date &lt; t) route residuals/counts degraded Dev RMSE "
        f"(${causal_abl['without_causal_route_stats']['dev_folds_1_to_3_inliers']['rmse']:.2f} → "
        f"${causal_abl['with_causal_route_stats']['dev_folds_1_to_3_inliers']['rmse']:.2f}) and Fold 4 RMSE "
        f"(${causal_abl['without_causal_route_stats']['holdout_fold_4_inliers']['rmse']:.2f} → "
        f"${causal_abl['with_causal_route_stats']['holdout_fold_4_inliers']['rmse']:.2f}) due to sparsity (11.96 rows/route).",
    ]:
        story.append(Paragraph(f"• {item}", bullet_style))

    story.append(Spacer(1, 3))
    cv_rows = [
        [
            "Model Comparison\n(Folds 1–3 Dev vs Fold 4 Holdout)",
            "Dev F1–3\nInlier RMSE",
            "Dev F1–3\nInlier MAE",
            "Holdout F4\nInlier RMSE",
            "Holdout F4\nInlier MAE",
            "Holdout F4\nInlier R²",
            "Holdout F4\nAll RMSE",
            "Holdout F4\nAll MAE",
        ]
    ]
    model_labels = [
        ("ridge", "Stage 1: Ridge Backbone"),
        ("lgb", "Hybrid LightGBM (Tuned)"),
        ("xgb", "Hybrid XGBoost (Tuned)"),
        ("cat", "Hybrid CatBoost (Tuned)"),
        ("ensemble_40_30_30", "Fixed 40/30/30 Ensemble"),
        ("ensemble_oof", "OOF-Optimized Ensemble"),
    ]
    for k, label in model_labels:
        d_inl = dev_cv[k]["inliers"]
        h_inl = f4_cv[k]["inliers"]
        h_all = f4_cv[k]["all"]
        cv_rows.append(
            [
                label,
                f"${d_inl['rmse']:.2f}",
                f"${d_inl['mae']:.2f}",
                f"${h_inl['rmse']:.2f}",
                f"${h_inl['mae']:.2f}",
                f"{h_inl['r2']:.5f}",
                f"${h_all['rmse']:.2f}",
                f"${h_all['mae']:.2f}",
            ]
        )
    story.append(
        _styled_table(
            cv_rows,
            [2.05 * inch, 0.78 * inch, 0.76 * inch, 0.80 * inch, 0.78 * inch, 0.78 * inch, 0.75 * inch, 0.70 * inch],
            highlight_last=True,
            font_size=7.4,
        )
    )
    story.append(Spacer(1, 4))

    q_rows = [
        ["Leakage & Conformal\nUncertainty Check", "Scope", "Inlier RMSE", "Inlier MAE / Metric", "Result / Interpretation"],
        [
            "Random 5-Fold CV + quote_signal",
            "Train All",
            f"${q_abl['random_cv_with_quote_signal']['rmse']:.2f}",
            f"MAE ${q_abl['random_cv_with_quote_signal']['mae']:.2f}",
            "Illusory leakage (fails in future drift)",
        ],
        [
            "Month 8 Temporal + quote_signal",
            "Month 8",
            f"${q_abl['month8_naive_lgb_with_quote_signal']['rmse']:.2f}",
            f"MAE ${q_abl['month8_naive_lgb_with_quote_signal']['mae']:.2f}",
            "Collapses when quote_signal breaks down",
        ],
        [
            "Month 8 Temporal — Hybrid (No quote_signal)",
            "Month 8",
            f"${q_abl['month8_hybrid_without_quote_signal']['rmse']:.2f}",
            f"MAE ${q_abl['month8_hybrid_without_quote_signal']['mae']:.2f}",
            "Stable out-of-time accuracy",
        ],
        [
            "Split-Conformal 90% Prediction Interval",
            "Holdout F4",
            f"±{conf['calibrated_relative_halfwidth_q90'] * 100:.2f}%",
            f"Width ${conf['holdout_fold4_mean_interval_width']:.2f}",
            f"Coverage: {conf['holdout_fold4_inlier_coverage']*100:.1f}% inlier / {conf['holdout_fold4_all_row_coverage']*100:.1f}% all-row",
        ],
    ]
    story.append(_styled_table(q_rows, [2.15 * inch, 0.8 * inch, 0.85 * inch, 1.15 * inch, 2.45 * inch], font_size=7.4))
    story.append(Spacer(1, 5))
    story.append(Image("artifacts/figures/quote_signal_drift.png", width=7.1 * inch, height=2.35 * inch))

    # ---------------- PAGE 3: Unseen-City Generalization & TreeSHAP ----------------
    story.append(PageBreak())
    story.append(Paragraph("3. Unseen-City Spatial Generalization (64-City Union) & TreeSHAP", h1_style))
    story.append(
        Paragraph(
            f"We partition the union of pickup ∪ delivery cities ({city_cv['n_unique_cities_union']} cities total) into "
            "4 disjoint 8-city holdout groups evaluated on Sep–Oct inliers while removing every route touching a held-out city "
            "from training. Two realistic experiments separate geographic coordinate access from true no-coordinate fallback:",
            body_style,
        )
    )
    city_rows = [
        ["4-Fold Unseen-City Experiment (64-City Union)", "Inlier RMSE ($)", "Inlier MAE ($)", "Inlier R²", "Inlier MAPE", "Bias ($)"],
        [
            "Seen Cities Reference Baseline",
            f"${city_cv['mean_seen_inliers']['rmse']:.2f}",
            f"${city_cv['mean_seen_inliers']['mae']:.2f}",
            f"{city_cv['mean_seen_inliers']['r2']:.5f}",
            f"{city_cv['mean_seen_inliers']['mape_pct']:.2f}%",
            f"${city_cv['mean_seen_inliers']['bias']:+.2f}",
        ],
        [
            "Exp A: Unseen Cities (Known Geo Coord Reference)",
            f"${city_cv['mean_exp_a_known_coord_ref_unseen']['rmse']:.2f}",
            f"${city_cv['mean_exp_a_known_coord_ref_unseen']['mae']:.2f}",
            f"{city_cv['mean_exp_a_known_coord_ref_unseen']['r2']:.5f}",
            f"{city_cv['mean_exp_a_known_coord_ref_unseen']['mape_pct']:.2f}%",
            f"${city_cv['mean_exp_a_known_coord_ref_unseen']['bias']:+.2f}",
        ],
        [
            "Exp B1: Unseen Cities (Per-Load Coords Only, No Lookup)",
            f"${city_cv['mean_exp_b1_load_coords_only_unseen']['rmse']:.2f}",
            f"${city_cv['mean_exp_b1_load_coords_only_unseen']['mae']:.2f}",
            f"{city_cv['mean_exp_b1_load_coords_only_unseen']['r2']:.5f}",
            f"{city_cv['mean_exp_b1_load_coords_only_unseen']['mape_pct']:.2f}%",
            f"${city_cv['mean_exp_b1_load_coords_only_unseen']['bias']:+.2f}",
        ],
        [
            "Exp B2: Unseen Cities (Centroid Fallback, Missing Coords)",
            f"${city_cv['mean_exp_b2_centroid_fallback_unseen']['rmse']:.2f}",
            f"${city_cv['mean_exp_b2_centroid_fallback_unseen']['mae']:.2f}",
            f"{city_cv['mean_exp_b2_centroid_fallback_unseen']['r2']:.5f}",
            f"{city_cv['mean_exp_b2_centroid_fallback_unseen']['mape_pct']:.2f}%",
            f"${city_cv['mean_exp_b2_centroid_fallback_unseen']['bias']:+.2f}",
        ],
    ]
    story.append(_styled_table(city_rows, [3.2 * inch, 0.9 * inch, 0.9 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch], font_size=7.6))
    story.append(Spacer(1, 5))
    story.append(Image("artifacts/figures/model_cv_performance.png", width=7.1 * inch, height=2.35 * inch))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "<b>TreeSHAP Insights:</b> Stage 1 Ridge captures global distance, weight, equipment, market_index, and <i>t_year</i>, "
            "while Stage 2 GBDTs explain non-linear regional geography (<i>mid_lon</i>, <i>pickup_lat</i>, <i>delivery_lat/lon</i>, "
            "<i>delivery_center_dist</i>), weight scaling, and weekly rhythm (<i>cos_dow</i>).",
            body_style,
        )
    )
    story.append(Image("artifacts/figures/shap_importance.png", width=7.1 * inch, height=2.45 * inch))

    # ---------------- PAGE 4: Residual Breakdown & Diagnostics ----------------
    story.append(PageBreak())
    story.append(Paragraph("4. Holdout Fold 4 Residual Breakdown & Diagnostic Plots", h1_style))
    story.append(
        Paragraph(
            "Evaluating untouched Fold 4 (Sep–Oct, n = 9,379 inliers) across distance, equipment, month, and US Census pickup "
            "region shows consistent accuracy (~1.40–1.56% MAPE) alongside predictable regional cost spread (Midwest $37.73 vs "
            "West $67.32 RMSE) and October seasonal tightening (+$24.78 bias vs +$3.48 in September).",
            body_style,
        )
    )

    res_rows = [["Slice Category & Segment", "Count", "Inlier RMSE ($)", "Inlier MAE ($)", "Inlier R²", "MAPE", "Bias ($)"]]
    slice_groups = [
        ("Distance", resid["by_distance_bucket"]),
        ("Equipment", resid["by_equipment"]),
        ("Month", resid["by_month"]),
        ("Region", resid["by_pickup_region"]),
    ]
    for grp_name, grp_dict in slice_groups:
        for seg_name, m in grp_dict.items():
            res_rows.append(
                [
                    f"{grp_name}: {seg_name}",
                    f"{m['count']:,}",
                    f"${m['rmse']:.2f}",
                    f"${m['mae']:.2f}",
                    f"{m['r2']:.5f}",
                    f"{m['mape_pct']:.2f}%",
                    f"${m['bias']:+.2f}",
                ]
            )
    story.append(_styled_table(res_rows, [2.3 * inch, 0.75 * inch, 0.92 * inch, 0.9 * inch, 0.85 * inch, 0.8 * inch, 0.88 * inch], font_size=7.3))
    story.append(Spacer(1, 5))
    story.append(Image("artifacts/figures/residual_diagnostics.png", width=7.1 * inch, height=3.85 * inch))

    # ---------------- PAGE 5: December Sensitivity, Scorer Chart & Limitations ----------------
    story.append(PageBreak())
    story.append(Paragraph("5. Final Predictions, December Market-Index Sensitivity & Limitations", h1_style))
    story.append(
        Paragraph(
            f"Trained on all {pred_data['n_train_inliers']:,} clean inliers with OOF weights "
            f"(LGB={pred_data['weights']['lgb']:.4f}, XGB={pred_data['weights']['xgb']:.4f}, CAT={pred_data['weights']['cat']:.4f}), "
            f"the serialized model (<i>artifacts/hybrid_model.joblib</i>) predicts all {pred_data['n_val_predictions']:,} rows in "
            f"<i>validation_predictions.csv</i> (range ${pred_data['val_pred_min']:,.2f}–${pred_data['val_pred_max']:,.2f}, "
            f"median ${pred_data['val_pred_median']:,.2f}, mean ${pred_data['val_pred_mean']:,.2f}).",
            body_style,
        )
    )
    obs_mi = dec_cmp["observed_val_mi"]
    dow_mi = dec_cmp["train_only_dow_mi"]
    dec_rows = [
        ["December 2025 Market-Index Mode\n(31 Days Fixed Lane)", "MI Range (Mean)", "Pred Min", "Pred Median", "Pred Mean", "Pred Max"],
        [
            "Unlabeled validation.csv Daily Median MI (Selected)",
            f"{obs_mi['mi_min']:.3f}–{obs_mi['mi_max']:.3f} ({obs_mi['mi_mean']:.3f})",
            f"${obs_mi['pred_min']:.2f}",
            f"${obs_mi['pred_median']:.2f}",
            f"${obs_mi['pred_mean']:.2f}",
            f"${obs_mi['pred_max']:.2f}",
        ],
        [
            "Strictly Training-Only DOW Median Fallback",
            f"{dow_mi['mi_min']:.3f}–{dow_mi['mi_max']:.3f} ({dow_mi['mi_mean']:.3f})",
            f"${dow_mi['pred_min']:.2f}",
            f"${dow_mi['pred_median']:.2f}",
            f"${dow_mi['pred_mean']:.2f}",
            f"${dow_mi['pred_max']:.2f}",
        ],
    ]
    story.append(_styled_table(dec_rows, [2.75 * inch, 1.5 * inch, 0.78 * inch, 0.8 * inch, 0.78 * inch, 0.79 * inch], font_size=7.4))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            f"<b>Interpretation:</b> Because unlabeled December <i>validation.csv</i> rows reflect softer winter spot conditions "
            f"(mean market_index 0.935 vs. Jan–Oct 1.039), observed-MI predictions average ${obs_mi['pred_mean']:.2f} vs. "
            f"${dow_mi['pred_mean']:.2f} under training-only DOW fallback (mean daily diff ${dec_cmp['mean_abs_daily_rate_diff']:.2f}, "
            f"max ${dec_cmp['max_abs_daily_rate_diff']:.2f}). Both preserve realistic weekday/holiday curves without tuning to targets.",
            body_style,
        )
    )
    story.append(Image("scorer_results/candidate_december.png", width=7.1 * inch, height=3.05 * inch))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Key Limitations & Engineering Safeguards", h2_style))
    for lim in [
        "<b>Corrupted Target Regime (~1.41%):</b> Extreme synthetic spikes (≤ $1.25/mi or ≥ $4.06/mi) dominate MSE/RMSE if unclipped/unfiltered; modeling targets inliers while reporting both all-row and inlier metrics honestly.",
        "<b>Horizon & Seasonal Drift Bias:</b> Linear Stage 1 time trend yields +$3.48 bias in Sep vs +$24.78 in Oct (mean +$14.32 over 2-month Fold 4); split-conformal 90% intervals (±3.29%) quantify this uncertainty.",
        "<b>Production Safeguards & Reproducibility:</b> Verified via 9 automated pytest tests covering missing/negative/infinite inputs, zero distance, unknown equipment, missing-city centroid fallback, deterministic seeds, joblib roundtrip, exact ID alignment, and <i>score.py</i>.",
    ]:
        story.append(Paragraph(f"• {lim}", bullet_style))

    doc.build(story)


def build_docx(eval_data: dict, pred_data: dict, out_path: Path) -> None:
    """Generate matching Word DOCX version of the technical report."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    title = doc.add_heading("Freight Rate Prediction Challenge — Technical Report", level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(0x06, 0x4A, 0x56)

    out_inv = eval_data["outlier_investigation"]
    out_cnt = out_inv["counts"]
    strat = out_inv["strategy_comparison_4fold"]
    cv = eval_data["temporal_cv"]
    dev_cv = cv["development_cv_folds_1_to_3"]
    f4_cv = cv["final_holdout_fold_4"]
    w_opt = cv["oof_optimized_weights"]
    conf = cv["conformal_uncertainty_90pct"]
    city_cv = eval_data["unseen_city_cv"]
    causal_abl = eval_data["causal_route_ablation"]
    dec_cmp = pred_data["december_market_index_comparison"]

    doc.add_heading("1. Exploratory Audit & Investigation of 677 Outliers", level=1)
    for b in [
        "quote_signal Collapse: Tracks RPM in months 1–3, 6, 9, inverts in months 4, 5, 7, 10, and collapses to noise in month 8 and Nov–Dec validation. Completely excluded.",
        f"677 Excluded Rows: Filtering rpm ∈ [1.3, 3.7] retains {out_cnt['inliers']:,} genuine loads (span [{out_cnt['inlier_rpm_min']:.3f}, {out_cnt['inlier_rpm_max']:.3f}] $/mi) and removes {out_cnt['total_excluded']} ({out_cnt['excluded_pct']:.2f}%) extreme corrupted spikes across all equipment types and stable across all 4 folds.",
        "Zero-Leakage Preprocessing: Fit strictly on training folds (abs(weight) + flags, median weights, same-day peer/DOW market_index, centroid fallback on missing coordinates).",
    ]:
        doc.add_paragraph(b, style="List Bullet")
    doc.add_picture("artifacts/figures/outlier_analysis.png", width=Inches(6.4))

    doc.add_heading("2. Development CV (Folds 1–3) vs. Untouched Holdout (Fold 4)", level=1)
    doc.add_paragraph(
        f"Hyperparameters and OOF simplex weights (LGB={w_opt['lgb']:.4f}, XGB={w_opt['xgb']:.4f}, CAT={w_opt['cat']:.4f}) "
        f"were selected on Folds 1–3 only. Causal route history degraded accuracy "
        f"(Dev ${causal_abl['without_causal_route_stats']['dev_folds_1_to_3_inliers']['rmse']:.2f} → "
        f"${causal_abl['with_causal_route_stats']['dev_folds_1_to_3_inliers']['rmse']:.2f}) and was rejected. "
        f"Conformal 90% halfwidth is ±{conf['calibrated_relative_halfwidth_q90']*100:.2f}% "
        f"(Holdout Fold 4 coverage: {conf['holdout_fold4_inlier_coverage']*100:.1f}% inliers / {conf['holdout_fold4_all_row_coverage']*100:.1f}% all-row)."
    )
    tbl = doc.add_table(rows=1, cols=7)
    tbl.style = "Table Grid"
    for idx, text in enumerate(
        ["Model", "Dev F1–3 Inlier RMSE", "Holdout F4 Inlier RMSE", "Holdout F4 Inlier MAE", "Holdout F4 R²", "Holdout F4 All RMSE", "Holdout F4 All MAE"]
    ):
        tbl.rows[0].cells[idx].text = text
    for key, label in [
        ("ridge", "Ridge Backbone"),
        ("lgb", "Hybrid LightGBM"),
        ("xgb", "Hybrid XGBoost"),
        ("cat", "Hybrid CatBoost"),
        ("ensemble_40_30_30", "Fixed 40/30/30 Ensemble"),
        ("ensemble_oof", "OOF-Optimized Ensemble"),
    ]:
        row = tbl.add_row().cells
        row[0].text = label
        row[1].text = f"${dev_cv[key]['inliers']['rmse']:.2f}"
        row[2].text = f"${f4_cv[key]['inliers']['rmse']:.2f}"
        row[3].text = f"${f4_cv[key]['inliers']['mae']:.2f}"
        row[4].text = f"{f4_cv[key]['inliers']['r2']:.5f}"
        row[5].text = f"${f4_cv[key]['all']['rmse']:.2f}"
        row[6].text = f"${f4_cv[key]['all']['mae']:.2f}"

    doc.add_paragraph("")
    doc.add_picture("artifacts/figures/quote_signal_drift.png", width=Inches(6.4))

    doc.add_heading("3. Unseen-City Spatial Generalization & TreeSHAP", level=1)
    doc.add_paragraph(
        f"4-fold GroupKFold across all {city_cv['n_unique_cities_union']} cities (union of pickup and delivery): "
        f"Seen=${city_cv['mean_seen_inliers']['rmse']:.2f}, Exp A (Known Coord Ref)=${city_cv['mean_exp_a_known_coord_ref_unseen']['rmse']:.2f}, "
        f"Exp B1 (Load Coords Only)=${city_cv['mean_exp_b1_load_coords_only_unseen']['rmse']:.2f}, "
        f"Exp B2 (Centroid Fallback)=${city_cv['mean_exp_b2_centroid_fallback_unseen']['rmse']:.2f}."
    )
    doc.add_picture("artifacts/figures/model_cv_performance.png", width=Inches(6.4))
    doc.add_picture("artifacts/figures/shap_importance.png", width=Inches(6.4))

    doc.add_heading("4. Residual Diagnostics & Fixed December 2025 Predictions", level=1)
    doc.add_picture("artifacts/figures/residual_diagnostics.png", width=Inches(6.4))
    obs_mi = dec_cmp["observed_val_mi"]
    dow_mi = dec_cmp["train_only_dow_mi"]
    doc.add_paragraph(
        f"Final validation predictions ({pred_data['n_val_predictions']:,} rows): "
        f"${pred_data['val_pred_min']:,.2f}–${pred_data['val_pred_max']:,.2f} (median ${pred_data['val_pred_median']:,.2f}). "
        f"December fixed lane with observed unlabeled validation.csv daily MI averages ${obs_mi['pred_mean']:.2f} "
        f"(${obs_mi['pred_min']:.2f}–${obs_mi['pred_max']:.2f}) vs. ${dow_mi['pred_mean']:.2f} with train-only DOW fallback "
        f"(mean abs daily diff ${dec_cmp['mean_abs_daily_rate_diff']:.2f})."
    )
    doc.add_picture("scorer_results/candidate_december.png", width=Inches(6.4))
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
