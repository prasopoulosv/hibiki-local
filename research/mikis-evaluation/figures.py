"""Generate the evaluation's vector and raster figures from exported results."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / 'data/results.json').read_text())
DIR = ROOT / 'figures'
DIR.mkdir(exist_ok=True)
INK = '#182F38'
MUTED = '#50666D'
TEAL = '#006F68'
TEAL_LIGHT = '#DDEFEA'
SLATE = '#647782'
CLAY = '#AB512D'
LINE = '#D6E1DF'
PAPER = '#FBFDFC'
mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.edgecolor': LINE, 'grid.color': LINE, 'figure.facecolor': PAPER,
    'axes.facecolor': PAPER, 'svg.fonttype': 'path',
})


def save(fig, name):
    for extension, dpi in [('svg', 150), ('png', 220)]:
        target = DIR / f'{name}.{extension}'
        fig.savefig(target, dpi=dpi, bbox_inches='tight', pad_inches=0.16,
                    facecolor=fig.get_facecolor())
        if extension == 'svg':
            lines = target.read_text().splitlines()
            target.write_text('\n'.join(line.rstrip() for line in lines) + '\n')
    plt.close(fig)


def workflow():
    fig, ax = plt.subplots(figsize=(11.4, 4))
    ax.set(xlim=(0, 11.4), ylim=(0, 4))
    ax.axis('off')

    def box(x, y, width, title, body, fill=PAPER):
        fixed = FancyBboxPatch((x, y), width, 0.86, boxstyle='round,pad=0.05,rounding_size=0.09',
                               linewidth=1.0, edgecolor=LINE, facecolor=fill)
        ax.add_patch(fixed)
        ax.text(x + .14, y + .62, title, fontsize=11, fontweight='bold', va='center')
        ax.text(x + .14, y + .24, body, fontsize=8.9, color=MUTED, va='center', linespacing=1.2)

    def arrow(x, y, ex, ey):
        ax.add_patch(FancyArrowPatch((x, y), (ex, ey), arrowstyle='-|>', mutation_scale=11,
                                    color=SLATE, linewidth=1.12))

    rows = [
        (2.68, 'A  ·  RETRIEVAL COMPARISON', '14 questions', '11 + 3 controls',
         'Two evidence packs', 'Passages / pages + passages', 'Previous prompt', '28 Gemini 3.5 answers'),
        (1.01, 'B  ·  PROMPT COMPARISONS', 'Same questions', 'Same reference criteria',
         'Frozen evidence packs', 'Same pack across prompts', 'Three prompts', 'Previous, first, second'),
    ]
    for y, title, t1, b1, t2, b2, t3, b3 in rows:
        ax.text(.18, y + 1.06, title, fontsize=9.8, color=TEAL, weight='bold')
        box(.2, y, 2.04, t1, b1)
        box(2.6, y, 3.12, t2, b2, TEAL_LIGHT)
        box(6.08, y, 1.94, t3, b3)
        arrow(2.3, y + .43, 2.53, y + .43)
        arrow(5.78, y + .43, 6.01, y + .43)
    # Both experiments enter Stage 1 before the Stage 2 release.
    ax.plot([8.08, 8.28, 8.28], [1.44, 1.44, 3.11], color=SLATE, linewidth=1.12)
    arrow(8.08, 3.11, 8.44, 3.11)
    box(8.53, 2.68, 2.63, 'Blind stage 1', 'Claims, sources, attribution,\nand source-based style', TEAL_LIGHT)
    arrow(9.85, 2.63, 9.85, 1.95)
    box(8.53, 1.01, 2.63, 'Blind stage 2', 'Reference facts and\nabstention boundaries', TEAL_LIGHT)
    ax.text(.2, .40, 'Two independent Greek-language reviewers. Each used a separately randomized packet.',
            fontsize=9.6, color=MUTED)
    save(fig, '01-study-design')


def retrieval():
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 3.75), sharex=True)
    old = DATA['historical_offline']
    new = DATA['rebuilt_retrieval']
    groups = [
        ('Recall', [old['recall'], [new[a]['full_witness_recall'] for a in ('passages', 'pages_and_passages')]]),
        ('Mean reciprocal rank', [old['mrr'], [new[a]['full_witness_mrr'] for a in ('passages', 'pages_and_passages')]]),
    ]
    for ax, (title, scores) in zip(axes, groups):
        ax.set_title(title, fontsize=15, loc='left', fontweight='bold', color=INK, pad=13)
        for vertical, (a, b) in zip((1, 0), scores):
            ax.hlines(vertical, a, b, color=TEAL, alpha=.5, linewidth=2)
            ax.scatter(a, vertical, color=SLATE, s=74, zorder=3)
            ax.scatter(b, vertical, color=TEAL, s=74, zorder=3)
            ax.annotate(f'{a:.3f}', (a, vertical), xytext=(-10, -17), textcoords='offset points',
                        ha='right', color=SLATE, fontsize=10)
            ax.annotate(f'{b:.3f}', (b, vertical), xytext=(3, 10), textcoords='offset points',
                        ha='center', color=TEAL, weight='bold', fontsize=10)
        ax.set(yticks=[0, 1], yticklabels=['Rebuilt full witness', 'Earlier offline'],
               xlim=(0, 1.01), ylim=(-.55, 1.45), xticks=[0, .25, .50, .75, 1])
        ax.tick_params(length=0, pad=7)
        ax.grid(axis='x')
    fig.subplots_adjust(left=.18, right=.985, bottom=.22, top=.84, wspace=.51)
    fig.text(.18, .055, '●  Passages', color=SLATE, fontsize=9.5)
    fig.text(.32, .055, '●  Pages + passages', color=TEAL, fontsize=9.5, fontweight='bold')
    save(fig, '02-retrieval')


def prompt_metrics():
    fig, axes = plt.subplots(2, 2, figsize=(10.9, 5.9))
    metrics = [
        ('Claim faithfulness', 'claim_faithfulness', .5, 1),
        ('Grounding precision', 'grounding_precision', .5, 1),
        ('Gold-answer claim recall', 'gold_answer_claim_recall', .5, 1),
        ('Seven-dimension rubric', 'rubric_mean', 3, 5),
    ]
    prev = DATA['runs']['second']['reader_mean']['active']
    r1 = DATA['runs']['first']['reader_mean']['candidate']
    r2 = DATA['runs']['second']['reader_mean']['candidate']
    for ax, (title, key, low, high) in zip(axes.ravel(), metrics):
        ax.set_title(title, fontsize=14, loc='left', pad=12, weight='bold')
        ax.axvline(DATA['fred_table1'][key], color=CLAY, linestyle=(0, (3, 2)), linewidth=1.6)
        for y, scores, color in zip([2, 1, 0], [prev, r1, r2], [SLATE, '#8D7244', TEAL]):
            value = scores[key]
            ax.scatter(value, y, s=77, color=color, zorder=4)
            ax.annotate(f'{value:.2f}' if key == 'rubric_mean' else f'{value:.3f}', (value, y),
                        xytext=(-9 if value > high - (high - low) * .17 else 9, 0),
                        textcoords='offset points', ha='right' if value > high - (high - low) * .17 else 'left',
                        va='center', color=color, fontsize=10, weight='bold' if y == 0 else None,
                        bbox={'facecolor': PAPER, 'edgecolor': 'none', 'pad': .15})
        ax.set(yticks=[0, 1, 2], yticklabels=['Installed', 'First candidate', 'Previous'],
               ylim=(-.52, 2.53), xlim=(low, high + .018 * (high - low)),
               xticks=[low, (low + high) / 2, high])
        ax.tick_params(length=0, pad=6)
        ax.grid(axis='x')
    fig.subplots_adjust(left=.17, right=.99, top=.89, bottom=.14, wspace=.45, hspace=.66)
    fig.text(.17, .013, 'Dashed line  ·  Fred persona, Table 1 (descriptive reference)',
             color=CLAY, fontsize=10)
    save(fig, '03-prompt-quality')


def boundaries():
    fig, axes = plt.subplots(1, 3, figsize=(11.25, 3.05))
    runs = DATA['runs']
    per_arm = [runs['second']['readers']['1']['active'], runs['first']['readers']['1']['candidate'],
               runs['second']['readers']['1']['candidate']]
    groups = [
        ('Over-refusals', [a['over_refusal_count'] for a in per_arm], 11),
        ('Controls passed', [a['zero_boundary_pass_count'] for a in per_arm], 3),
        ('Confirmed speaker errors', [len(a['speaker_errors']) for a in per_arm], 14),
    ]
    for ax, (title, vals, denominator) in zip(axes, groups):
        ax.set_title(title, loc='left', fontsize=12, weight='bold', pad=10)
        upper = max(vals) + 1.28
        for y, count, color in zip([2, 1, 0], vals, [SLATE, '#8D7244', TEAL]):
            ax.barh(y, count, color=color, height=.42, zorder=3)
            ax.text(count + .15, y, f'{count}/{denominator}',
                    va='center', fontsize=10, color=color, weight='bold' if y == 0 else None)
        ax.set(xlim=(0, upper), ylim=(-.5, 2.5), yticks=[0, 1, 2],
               yticklabels=['Installed', 'First', 'Previous'], xticks=[])
        ax.tick_params(length=0)
        ax.spines['bottom'].set_visible(False)
    fig.subplots_adjust(left=.12, right=.99, top=.82, bottom=.1, wspace=.49)
    save(fig, '05-refusals-and-attribution')


def heatmap():
    fig, ax = plt.subplots(figsize=(9.8, 5.5))
    rows = [r for r in DATA['per_question'] if r['coverage'] != 'zero']
    arms = ('passages', 'pages', 'first', 'second')
    heat = [[row[arm]['coverage'] for arm in arms] for row in rows]
    cmap = LinearSegmentedColormap.from_list('coverage', ['#F3EEE6', '#CCE3DE', '#177870'])
    ax.imshow(heat, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    ax.set(yticks=range(len(rows)), yticklabels=[r['name'] for r in rows],
           xticks=range(len(arms)), xticklabels=['Passages\nprevious prompt', 'Pages + passages\nprevious prompt',
                                                 'First\ncandidate', 'Installed\nprompt'])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=9)
    ax.spines['bottom'].set_visible(False)
    ax.set_xticks([x - .5 for x in range(1, len(arms))], minor=True)
    ax.set_yticks([y - .5 for y in range(1, len(rows))], minor=True)
    ax.grid(which='minor', color=PAPER, linewidth=2)
    ax.tick_params(which='minor', length=0)
    for i, row in enumerate(heat):
        for j, value in enumerate(row):
            ax.text(j, i, f'{value:.0%}', ha='center', va='center', fontsize=11,
                    color='white' if value > .75 else INK, weight='bold' if j == 3 else None)
    ax.axvline(1.5, color=INK, linewidth=1.2)
    fig.subplots_adjust(left=.24, right=.985, bottom=.03, top=.88)
    save(fig, '04-question-coverage')


if __name__ == '__main__':
    workflow()
    retrieval()
    prompt_metrics()
    boundaries()
    heatmap()
