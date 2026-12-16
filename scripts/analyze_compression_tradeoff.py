"""Reproduce cross-architecture compression tradeoffs from saved evaluations.

Run from repository root:
    python scripts/analyze_compression_tradeoff.py --root .

No GPU or model inference. Reuses the repository's own benchmark aggregation
and model-memory accounting, so the comparisons match its published plots.
"""
import argparse
import csv
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / 'src'))
    try:
        from easyep.viz_cross import _blended_rows
    except ImportError as e:
        raise SystemExit(f'Cannot import project plotting code: {e}\nRun: python -m pip install numpy matplotlib')

    roots = {
        'q30b': root/'runs/eval',
        'q235b': root/'runs/q235/eval',
        'olmoe': root/'runs/olmoe/eval',
        'moonlight': root/'runs/moonlight/eval',
        'dsv2lite': root/'runs/dsv2lite/eval',
        'mixtral': root/'runs/mixtral/eval',
        'qwen4': root/'runs/qwen4',
        'minicpm5': root/'runs/minicpm5',
        'lfm25': root/'runs/lfm25',
        'gptoss20b': root/'runs/gptoss20b',
    }
    raw = _blended_rows(roots)
    if not raw:
        raise SystemExit('No complete saved comparisons found. Check runs/ subfolders.')
    rows = []
    for r in raw:
        original_acc, easy_acc, ours_acc = r['acc']
        original_gb, easy_gb, ours_gb = r['gb']
        rows.append({
            'model': r['name'], 'domains_tested': r['domains'].replace('\n',' '),
            'full_accuracy_pct': round(original_acc, 3),
            'easyep_accuracy_pct': round(easy_acc, 3),
            'ours_accuracy_pct': round(ours_acc, 3),
            'full_storage_gb': round(original_gb, 3),
            'easyep_storage_gb': round(easy_gb, 3),
            'ours_storage_gb': round(ours_gb, 3),
            'ours_accuracy_retention_pct': round(100*ours_acc/original_acc, 2),
            'ours_storage_reduction_pct': round(100*(1-ours_gb/original_gb), 2),
            'ours_compression_factor': round(original_gb/ours_gb, 2),
            'ours_vs_easyep_accuracy_points': round(ours_acc-easy_acc, 2),
            'ours_vs_easyep_size_factor': round(easy_gb/ours_gb, 2),
        })
    out = root/'runs/compression_tradeoff_analysis'
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out/'tradeoff_summary.csv'
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6))
    for r in rows:
        ax.scatter(r['ours_storage_reduction_pct'],r['ours_accuracy_retention_pct'],s=65)
        ax.annotate(r['model'], (r['ours_storage_reduction_pct'],r['ours_accuracy_retention_pct']),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.set_xlabel('Estimated weight-storage reduction vs. full model (%)')
    ax.set_ylabel('Mean in-domain accuracy retention vs. full model (%)')
    ax.set_title('Compression tradeoff across MoE model families')
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out/'tradeoff_scatter.png',dpi=200)
    plt.close(fig)

    findings = [
        '# Cross-model compression tradeoff analysis','',
        'Source: saved project evaluation summaries and the project\'s own `easyep.viz_cross._blended_rows` aggregation.',
        'No new model inference was run.','',
        '| Model | Accuracy retention | Storage reduction | Compression | vs EASY-EP (accuracy pts) |',
        '|---|---:|---:|---:|---:|',
    ]
    for r in rows:
        findings.append(f"| {r['model']} | {r['ours_accuracy_retention_pct']:.2f}% | {r['ours_storage_reduction_pct']:.2f}% | {r['ours_compression_factor']:.2f}x | {r['ours_vs_easyep_accuracy_points']:+.2f} |")
    findings += ['', '## Interpretation and limitations', '',
        '- Higher accuracy retention and greater storage reduction indicate a better tradeoff, but there is no single universally optimal point.',
        '- Each domain is evaluated with a **separately domain-specialized compressed model**. These averages do not show the general-purpose accuracy of one compressed checkpoint.',
        '- The script reproduces the repository\'s **equal-weight mean of domain accuracies**; benchmark accuracies are averaged within each domain.',
        '- For each model, reported storage is the **largest specialist configuration** among its evaluated domains, not an average and not measured peak GPU RAM.',
        '- Some architectures are evaluated on fewer domains, so their accuracy averages are not directly comparable; check `domains_tested`.',
        '- GPT-OSS-20B ships with quantized experts already; its original storage baseline differs from 16-bit models.',
        '- This is a secondary analysis of existing evaluations, not a fresh independent experimental replication.',
    ]
    (out/'README.md').write_text('\n'.join(findings)+'\n',encoding='utf-8')
    print('\n'.join(findings[:6+len(rows)]))
    print(f'\nSaved {csv_path}, {out / "tradeoff_scatter.png"}, and README.md')

if __name__=='__main__':
    main()
