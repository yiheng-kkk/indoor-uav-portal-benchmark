"""Plot all four flights on each registered floor plan from the frozen scores."""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
MODES = ("global_reset", "radius", "permanent", "view_signature")
LABELS = {
    "en": (["Global reset", "Range-based retry", "Permanent exclusion", "View-dependent retry"],
           ["Closed", "Five regions, open mission", "Fewer than five", "Takeoff gate failed", "Missing record"],
           "Held-out floor plan (rank)", "Paired cost difference (s)",
           "(a) Mission outcome by floor plan", "(b) View-dependent retry minus permanent exclusion"),
    "zh": (["全局重置", "量程内解禁", "永久跳过", "可见集合重试"],
           ["完整闭环", "已访五区，未闭环", "未访齐五区", "起飞稳定未通过", "缺少记录"],
           "留出户型序位", "配对任务用时差 / s",
           "(a) 四种规则的逐户终态", "(b) 可见集合重试相对永久跳过的任务用时差"),
}
STYLES = (("o", "#0072B2"), ("s", "#D55E00"), ("x", "#202020"), ("+", "#777777"), ("D", "none"))


def load():
    scoring = ROOT / "独立评分"
    registration = json.loads((ROOT / "户型选择清单.json").read_bytes())["selected"]
    aggregate = json.loads((scoring / "配对结果.json").read_bytes())
    assert [p["rank"] for p in registration] == list(range(25, 49))
    assert aggregate["planned_houses"] == 24 and aggregate["planned_flights"] == 96
    cases = []
    pins = {}
    for item in registration:
        path = scoring / f"{item['rank']:02d}_逐架.json"
        contents = path.read_bytes()
        pins[path.name] = sha256(contents).hexdigest()
        case = json.loads(contents)
        assert (case["rank"], case["house_id"]) == (item["rank"], item["house_id"])
        assert set(case["variants"]) == set(MODES)
        cases.append(case)
    for mode in MODES:
        successes = sum(case["variants"][mode]["full_mission"] for case in cases)
        assert successes == aggregate["summary"][mode]["endpoint"]["full_mission"]
    return cases, pins


def category(row):
    if not row["available"]:
        return 4
    if row["full_mission"]:
        return 0
    if row["exploration_begin_s"] is None:
        return 3
    return 1 if row["rooms_seen"] == 5 else 2


def draw(cases, lang):
    arms, outcomes, rank_label, cost_label, title_a, title_b = LABELS[lang]
    plt.rcParams.update({
        "font.family": ["Songti SC", "Times New Roman", "DejaVu Serif"] if lang == "zh"
                       else ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5, "text.color": "#000000", "axes.labelcolor": "#000000",
        "xtick.color": "#000000", "ytick.color": "#000000", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt":"houseexpo-four-rules",
    })
    fig, (score_ax, cost_ax) = plt.subplots(2, 1, sharex=True, figsize=(7.05, 3.5),
                                           gridspec_kw={"height_ratios": [1.07, 1]})
    fig.subplots_adjust(left=.175, right=.975, top=.91, bottom=.15, hspace=.85)
    ranks = np.asarray([item["rank"] for item in cases])
    displayed = set()
    for y, mode in enumerate(MODES):
        status = np.array([category(item["variants"][mode]) for item in cases])
        score_ax.axhline(y, color="#D5D9DC", linewidth=.45, zorder=0)
        for code in set(status):
            marker, color = STYLES[code]
            score_ax.plot(ranks[status == code], np.full(sum(status == code), y), linestyle="none",
                          marker=marker, markersize=4.5, markeredgewidth=.8, markerfacecolor=color,
                          markeredgecolor="#333333" if code == 4 else color)
            displayed.add(code)
    score_ax.set(yticks=range(len(MODES)), yticklabels=arms, ylim=(3.45, -.45), xlim=(24.4, 48.6))
    score_ax.spines["bottom"].set_visible(False)
    score_ax.spines["left"].set_visible(False)
    score_ax.tick_params(length=0)
    handles = [Line2D([], [], marker=STYLES[code][0], color="#333333" if code == 4 else STYLES[code][1],
                      markerfacecolor=STYLES[code][1], linestyle="none", markersize=4.8,
                      label=outcomes[code]) for code in sorted(displayed)]
    score_ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-.015,-.1),
                    ncol=len(handles), frameon=False, fontsize=7.8, handletextpad=.2,
                    columnspacing=1.0, borderpad=0)
    deltas = np.asarray([case["variants"]["view_signature"]["penalized_duration_s"] -
                         case["variants"]["permanent"]["penalized_duration_s"] for case in cases])
    cost_ax.axhline(0, color="#6D7275", linewidth=.65)
    cost_ax.vlines(ranks, 0, deltas, color="#0072B2", linewidth=1.05)
    cost_ax.plot(ranks, deltas, "o", color="#0072B2", ms=3.3)
    if np.all(deltas == 0):
        cost_ax.set(ylim=(-1,1), yticks=[0])
    cost_ax.set(xticks=[25,28,32,36,40,44,48], xlabel=rank_label, ylabel=cost_label)
    for ax, label in ((score_ax, title_a), (cost_ax, title_b)):
        ax.set_title(label, loc="left", fontsize=9.5, color="#000000", pad=5)
    for ext in ("pdf","svg","png"):
        fig.savefig(ROOT / f"fig_retry_controls_{lang}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cases, pins = load()
    for language in LABELS:
        draw(cases, language)
    (ROOT / "四臂图输入SHA256.json").write_text(json.dumps(pins, indent=2) + "\n")
