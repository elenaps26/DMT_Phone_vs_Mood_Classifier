from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/6final_classification_dataset.csv")
FIG_PATH = Path("output/fig_missingness_over_time_side.svg")
USER_FIG_PATH = Path("output/fig_user_date_coverage_side.svg")
CSV_PATH = Path("output/missingness_over_time_summary.csv")
USER_CSV_PATH = Path("output/user_date_coverage_summary.csv")


def longest_true_streak(mask: pd.Series) -> int:
    best = 0
    current = 0
    for value in mask.astype(bool):
        if value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def main() -> None:
    df = pd.read_csv(DATA_PATH, parse_dates=["date", "target_date"])
    df = df.sort_values(["date", "id"]).reset_index(drop=True)

    meta_cols = {
        "id",
        "date",
        "target_date",
        "set",
        "mood_next",
        "mood_next_class",
        "gap_to_target",
    }
    feature_cols = [c for c in df.columns if c not in meta_cols]

    missing_by_date = (
        df.groupby("date")[feature_cols]
        .apply(lambda g: g.isna().mean() * 100)
        .T
    )

    summary_rows = []
    for feature in feature_cols:
        feature_missing = df[feature].isna()
        summary_rows.append(
            {
                "feature": feature,
                "missing_pct_overall": round(feature_missing.mean() * 100, 2),
                "longest_missing_streak_rows": longest_true_streak(feature_missing),
                "n_missing_rows": int(feature_missing.sum()),
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values(
        ["missing_pct_overall", "longest_missing_streak_rows"],
        ascending=[False, False],
    )
    summary.to_csv(CSV_PATH, index=False)

    # Build a user-date panel to highlight participant-specific gaps.
    users = sorted(df["id"].unique())
    full_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    panel_index = pd.MultiIndex.from_product([users, full_dates], names=["id", "date"])

    row_missing_mean = df[feature_cols].isna().mean(axis=1) * 100
    user_date = (
        df.assign(row_missing_pct=row_missing_mean)[["id", "date", "row_missing_pct"]]
        .drop_duplicates(subset=["id", "date"])
        .set_index(["id", "date"])
        .reindex(panel_index)
        .reset_index()
    )
    user_date["observed"] = user_date["row_missing_pct"].notna().astype(int)
    user_date["row_missing_pct_filled"] = user_date["row_missing_pct"].fillna(100.0)

    user_summary_rows = []
    for user in users:
        sub = user_date[user_date["id"] == user].copy()
        missing_dates = (sub["observed"] == 0)
        user_summary_rows.append(
            {
                "id": user,
                "observed_days": int(sub["observed"].sum()),
                "missing_calendar_days": int(missing_dates.sum()),
                "longest_gap_days": longest_true_streak(missing_dates),
                "avg_feature_missingness_on_observed_days": round(
                    sub.loc[sub["observed"] == 1, "row_missing_pct_filled"].mean(), 2
                ),
            }
        )
    user_summary = pd.DataFrame(user_summary_rows).sort_values(
        ["longest_gap_days", "missing_calendar_days"], ascending=[False, False]
    )
    user_summary.to_csv(USER_CSV_PATH, index=False)

    user_count_by_date = df.groupby("date")["id"].nunique()
    total_missing_share = df.groupby("date")[feature_cols].apply(lambda g: g.isna().mean().mean() * 100)

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    dates = list(missing_by_date.columns)
    features = list(missing_by_date.index)

    margin_left = 270
    margin_top = 70
    margin_right = 40
    margin_bottom = 210
    cell_w = 11
    cell_h = 24
    width = margin_left + len(dates) * cell_w + margin_right
    height = margin_top + len(features) * cell_h + margin_bottom

    def color_for_pct(value: float) -> str:
        # 0% = light cream, 100% = dark red.
        t = max(0.0, min(1.0, value / 100.0))
        r0, g0, b0 = (250, 245, 235)
        r1, g1, b1 = (133, 23, 39)
        r = int(r0 + (r1 - r0) * t)
        g = int(g0 + (g1 - g0) * t)
        b = int(b0 + (b1 - b0) * t)
        return f"rgb({r},{g},{b})"

    date_step = max(1, len(dates) // 10)
    user_max = max(user_count_by_date.max(), 1)
    miss_max = max(total_missing_share.max(), 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="30" y="35" font-size="22" font-family="Arial, Helvetica, sans-serif" font-weight="700">Sidecar Diagnostic: Feature Missingness And Date Coverage</text>',
        '<text x="30" y="58" font-size="12" font-family="Arial, Helvetica, sans-serif" fill="#555">Classification dataset (data/6final_classification_dataset.csv), missingness shown as % missing per feature per date.</text>',
    ]

    # Heatmap cells
    for i, feature in enumerate(features):
        y = margin_top + i * cell_h
        parts.append(
            f'<text x="{margin_left - 10}" y="{y + 16}" text-anchor="end" font-size="11" font-family="Arial, Helvetica, sans-serif">{feature}</text>'
        )
        for j, date in enumerate(dates):
            x = margin_left + j * cell_w
            val = float(missing_by_date.iloc[i, j])
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{color_for_pct(val)}" stroke="none"/>'
            )

    # Date labels
    for j, date in enumerate(dates):
        if j % date_step != 0 and j != len(dates) - 1:
            continue
        x = margin_left + j * cell_w + 3
        y = margin_top + len(features) * cell_h + 18
        parts.append(
            f'<text x="{x}" y="{y}" transform="rotate(45 {x},{y})" font-size="10" font-family="Arial, Helvetica, sans-serif" fill="#444">{pd.Timestamp(date).date()}</text>'
        )

    # Color legend
    legend_x = margin_left
    legend_y = margin_top + len(features) * cell_h + 95
    legend_w = 220
    legend_h = 16
    for k in range(100):
        x = legend_x + (legend_w * k / 100)
        parts.append(
            f'<rect x="{x:.1f}" y="{legend_y}" width="{legend_w/100 + 0.5:.2f}" height="{legend_h}" fill="{color_for_pct(k)}" stroke="none"/>'
        )
    parts.extend(
        [
            f'<text x="{legend_x}" y="{legend_y - 8}" font-size="11" font-family="Arial, Helvetica, sans-serif">Heatmap scale: % missing on that date</text>',
            f'<text x="{legend_x}" y="{legend_y + 32}" font-size="10" font-family="Arial, Helvetica, sans-serif">0%</text>',
            f'<text x="{legend_x + legend_w - 20}" y="{legend_y + 32}" font-size="10" font-family="Arial, Helvetica, sans-serif">100%</text>',
        ]
    )

    # Coverage context mini-lines
    panel_x = margin_left + 320
    panel_y = margin_top + len(features) * cell_h + 70
    panel_w = len(dates) * cell_w - 340
    panel_h = 90
    parts.append(
        f'<rect x="{panel_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#cccccc" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{panel_x}" y="{panel_y - 8}" font-size="11" font-family="Arial, Helvetica, sans-serif">Coverage context by date</text>'
    )
    # Users observed line
    user_points = []
    miss_points = []
    for j, date in enumerate(dates):
        x = panel_x + (panel_w * j / max(len(dates) - 1, 1))
        y_users = panel_y + panel_h - (panel_h * user_count_by_date.loc[date] / user_max)
        y_miss = panel_y + panel_h - (panel_h * total_missing_share.loc[date] / miss_max)
        user_points.append(f"{x:.1f},{y_users:.1f}")
        miss_points.append(f"{x:.1f},{y_miss:.1f}")
    parts.append(
        f'<polyline fill="none" stroke="#1f77b4" stroke-width="2" points="{" ".join(user_points)}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="#d62728" stroke-width="2" stroke-dasharray="5,4" points="{" ".join(miss_points)}"/>'
    )
    parts.extend(
        [
            f'<text x="{panel_x + 8}" y="{panel_y + 14}" font-size="10" font-family="Arial, Helvetica, sans-serif" fill="#1f77b4">Users observed</text>',
            f'<text x="{panel_x + 110}" y="{panel_y + 14}" font-size="10" font-family="Arial, Helvetica, sans-serif" fill="#d62728">Avg. feature missingness</text>',
        ]
    )

    parts.append("</svg>")
    FIG_PATH.write_text("\n".join(parts), encoding="utf-8")

    # User-by-date coverage figure
    user_margin_left = 90
    user_margin_top = 70
    user_margin_right = 40
    user_margin_bottom = 155
    user_cell_w = 11
    user_cell_h = 20
    user_width = user_margin_left + len(full_dates) * user_cell_w + user_margin_right
    user_height = user_margin_top + len(users) * user_cell_h + user_margin_bottom

    user_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{user_width}" height="{user_height}" viewBox="0 0 {user_width} {user_height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="30" y="35" font-size="22" font-family="Arial, Helvetica, sans-serif" font-weight="700">Sidecar Diagnostic: User-by-Date Coverage And Row Missingness</text>',
        '<text x="30" y="58" font-size="12" font-family="Arial, Helvetica, sans-serif" fill="#555">White = no user-day row, darker green = observed day with lower missingness, darker orange/red = observed day with higher row-level missingness.</text>',
    ]

    def coverage_color(observed: int, row_missing_pct: float) -> str:
        if observed == 0:
            return "rgb(255,255,255)"
        t = max(0.0, min(1.0, row_missing_pct / 100.0))
        # green to red
        r0, g0, b0 = (32, 160, 96)
        r1, g1, b1 = (179, 49, 45)
        r = int(r0 + (r1 - r0) * t)
        g = int(g0 + (g1 - g0) * t)
        b = int(b0 + (b1 - b0) * t)
        return f"rgb({r},{g},{b})"

    date_step_user = max(1, len(full_dates) // 10)
    for i, user in enumerate(users):
        y = user_margin_top + i * user_cell_h
        user_parts.append(
            f'<text x="{user_margin_left - 8}" y="{y + 14}" text-anchor="end" font-size="11" font-family="Arial, Helvetica, sans-serif">{user}</text>'
        )
        sub = user_date[user_date["id"] == user].reset_index(drop=True)
        for j, date in enumerate(full_dates):
            x = user_margin_left + j * user_cell_w
            observed = int(sub.loc[j, "observed"])
            miss = float(sub.loc[j, "row_missing_pct_filled"])
            user_parts.append(
                f'<rect x="{x}" y="{y}" width="{user_cell_w}" height="{user_cell_h}" fill="{coverage_color(observed, miss)}" stroke="#f0f0f0" stroke-width="0.2"/>'
            )

    for j, date in enumerate(full_dates):
        if j % date_step_user != 0 and j != len(full_dates) - 1:
            continue
        x = user_margin_left + j * user_cell_w + 3
        y = user_margin_top + len(users) * user_cell_h + 16
        user_parts.append(
            f'<text x="{x}" y="{y}" transform="rotate(45 {x},{y})" font-size="10" font-family="Arial, Helvetica, sans-serif" fill="#444">{pd.Timestamp(date).date()}</text>'
        )

    # Legend
    leg_x = user_margin_left
    leg_y = user_margin_top + len(users) * user_cell_h + 75
    user_parts.extend(
        [
            f'<rect x="{leg_x}" y="{leg_y}" width="18" height="18" fill="rgb(255,255,255)" stroke="#999" stroke-width="0.8"/>',
            f'<text x="{leg_x + 28}" y="{leg_y + 13}" font-size="11" font-family="Arial, Helvetica, sans-serif">No row for that user-date</text>',
            f'<rect x="{leg_x + 240}" y="{leg_y}" width="18" height="18" fill="{coverage_color(1, 0)}" stroke="#999" stroke-width="0.8"/>',
            f'<text x="{leg_x + 268}" y="{leg_y + 13}" font-size="11" font-family="Arial, Helvetica, sans-serif">Observed day, low row missingness</text>',
            f'<rect x="{leg_x + 520}" y="{leg_y}" width="18" height="18" fill="{coverage_color(1, 100)}" stroke="#999" stroke-width="0.8"/>',
            f'<text x="{leg_x + 548}" y="{leg_y + 13}" font-size="11" font-family="Arial, Helvetica, sans-serif">Observed day, high row missingness</text>',
        ]
    )

    USER_FIG_PATH.write_text("\n".join(user_parts + ["</svg>"]), encoding="utf-8")

    print(f"Saved figure: {FIG_PATH}")
    print(f"Saved user-date figure: {USER_FIG_PATH}")
    print(f"Saved summary: {CSV_PATH}")
    print(f"Saved user-date summary: {USER_CSV_PATH}")
    print()
    print("Top features by overall missingness:")
    print(summary.head(12).to_string(index=False))
    print()
    print("Users with the longest calendar gaps:")
    print(user_summary.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
