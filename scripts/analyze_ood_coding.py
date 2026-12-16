"""Analyze code-domain retention and output-length failures from EASY-EP summaries.

Run from the project root:
    python scripts/analyze_ood_coding.py --root .
Requires only the Python standard library. Outputs CSV and a Markdown results summary.
"""
import argparse
import csv
import json
from pathlib import Path

MODELS = {
    'Full Qwen3-30B': 'full',
    'Math-pruned (64 experts)': 'math_easyep_k64',
    'Math-pruned + GPTQ + router healing': 'math_easyep_k64_g3-math-160k_heal-router-200',
    'Code-pruned + GPTQ + router healing': 'code_easyep_k64_g3-code-160k_heal-router-200',
}
FIELDS = ['model', 'benchmark', 'n_questions', 'accuracy_pct', 'truncated_pct', 'mean_output_tokens']


def summarize(root):
    rows = []
    for label, rel in MODELS.items():
        for bench in ('humaneval', 'mbpp'):
            path = root / 'runs' / 'eval' / rel / (bench + '.summary.json')
            if not path.exists():
                raise FileNotFoundError(f'Missing saved evaluation summary: {path}')
            d = json.loads(path.read_text())
            if int(d.get('n', 1)) != 1:
                raise ValueError(f'Expected a single evaluation run for {path}')
            rows.append({
                'model': label, 'benchmark': bench,
                'n_questions': int(d['num_problems']),
                'accuracy_pct': round(float(d['pass@1']), 2),
                'truncated_pct': round(100 * float(d['truncated_frac']), 2),
                'mean_output_tokens': round(float(d['mean_tokens']), 1),
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, default=Path('runs/ood_coding_analysis'))
    args = parser.parse_args()
    rows = summarize(args.root)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'coding_failure_analysis.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Cross-domain coding failure analysis', '',
             '| Model | Benchmark | Pass@1 (%) | Truncated (%) | Mean output tokens |',
             '|---|---|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['model']} | {r['benchmark']} | {r['accuracy_pct']:.2f} | {r['truncated_pct']:.2f} | {r['mean_output_tokens']:.1f} |")
    lines += ['', 'Source: existing evaluation summaries in runs/eval. No new model inference.',
              'Interpretation: higher truncation and longer outputs are associated with the observed coding failures,',
              'but summary-level statistics alone cannot establish why individual answers failed.']
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nWrote {out / "coding_failure_analysis.csv"} and {out / "README.md"}')


if __name__ == '__main__':
    main()
