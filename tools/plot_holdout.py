"""Draw the holdout figure from the saved predictions. Requires matplotlib."""

import csv
import gzip
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "astana_winter/results/test_predictions.csv.gz"
FIGURE = ROOT / "docs/figures/holdout.png"
MARKS_PER_LINE = 30

# Keys are the alert decisions for airport logistic regression and airport + city trees.
STYLES = {
    (False, False): ("o", "#819193", "Neither model"),
    (True, False): ("s", "#126883", "Airport logistic regression only"),
    (False, True): ("^", "#a94f27", "Airport + city boosted trees only"),
    (True, True): ("D", "#5b427b", "Both models"),
}
PAPER = "#fbfaf6"
INK = "#202e33"
MUTED = "#475c60"
RULE = "#d7dcd9"


def read_onsets():
    months = defaultdict(list)
    with gzip.open(PREDICTIONS, "rt", newline="") as source:
        for row in csv.DictReader(source):
            issue = datetime.fromisoformat(row["issue_time_local"])
            month = months[issue.strftime("%Y-%m")]
            if row["snow_onset"] == "1":
                decision = (row["alert_logistic_airport"] == "1",
                            row["alert_boosting_airport_city"] == "1")
                month.append((issue, decision))
    return {key: sorted(events) for key, events in sorted(months.items())}


def draw():
    months = read_onsets()
    counts = Counter(decision for events in months.values() for _, decision in events)
    line_counts = {key: max(1, (len(events) + MARKS_PER_LINE - 1) // MARKS_PER_LINE)
                   for key, events in months.items()}
    # Vertical coordinates are points from the top of the figure.
    table_top = 180
    legend_top = table_top + sum(28 + 17 * (lines - 1) for lines in line_counts.values()) + 30
    height = legend_top + 97
    width = 565
    left, right = 22, width - 22
    first_mark, last_mark = 112, 490
    mark_spacing = (last_mark - first_mark) / (MARKS_PER_LINE - 1)

    fig = plt.figure(figsize=(width / 72, height / 72), facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, words, size=12, color=INK, **kwargs):
        ax.text(x, y, words, fontsize=size, color=color, va="center", **kwargs)

    def mark(x, y, decision):
        marker, color, _ = STYLES[decision]
        empty = decision == (False, False)
        ax.scatter(x, y, marker=marker, s=31 if empty else 43,
                   facecolor=PAPER if empty else color, edgecolor=color, linewidth=.9)

    start, end = [datetime.strptime(key, "%Y-%m") for key in (min(months), max(months))]
    span = f"{start:%B %Y} – {end:%B %Y}"
    label(left, 24, f"Astana Airport   /   {span}", 13, MUTED)
    title = f"Only {counts[True, True]} of {counts.total()} snow onsets\nwere caught by both models"
    label(left, 72, title, 31, fontfamily="STIXGeneral", linespacing=1.0)
    label(left, 122, "Each mark is one dry airport report followed by snow 30 minutes later.", 13)
    label(left, 141, "Within each month, marks run in time order from left to right.", 12, MUTED)

    label(left, table_top - 18, "Month", 12, MUTED)
    label(first_mark - 4, table_top - 18, "Observed onsets", 12, MUTED)
    label(right, table_top - 18, "Total", 12, MUTED, ha="right")
    y = table_top
    for key, events in months.items():
        ax.plot([left, right], [y - 8, y - 8], color=RULE, linewidth=.7)
        label(left, y + 6, datetime.strptime(key, "%Y-%m").strftime("%B"), 13)
        label(right, y + 6, str(len(events)), 13, ha="right")
        for i, (_, decision) in enumerate(events):
            line, column = divmod(i, MARKS_PER_LINE)
            mark(first_mark + column * mark_spacing, y + 6 + line * 17, decision)
        y += 28 + 17 * (line_counts[key] - 1)
    ax.plot([left, right], [y - 8, y - 8], color=RULE, linewidth=.7)

    for x, y, decision in [(left + 4, legend_top - 12, (False, False)),
                           (left + 4, legend_top + 10, (True, True)),
                           (226, legend_top - 12, (True, False)),
                           (226, legend_top + 10, (False, True))]:
        mark(x, y, decision)
        label(x + 12, y, f"{STYLES[decision][2]}  ·  {counts[decision]}", 12)
    label(left, legend_top + 52, "Alerts use thresholds fixed before this winter.", 12, MUTED)
    label(left, legend_top + 69, "A storm can produce more than one dry-to-snow transition.", 12, MUTED)
    fig.savefig(FIGURE, dpi=180, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    draw()
