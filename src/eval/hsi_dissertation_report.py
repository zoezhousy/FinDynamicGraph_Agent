"""Render the frozen HSI result bundle as a dissertation table and audit record."""
import argparse
import json
from pathlib import Path


def render(run_dir):
    summary = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    paths = json.loads((run_dir / 'paths.json').read_text(encoding='utf-8'))
    priced = len(paths)
    labelled = sum(row['label'] is not None for row in paths)
    eligible = sum(row['path_count'] > 0 for row in paths)
    if (priced, labelled, eligible) != tuple(summary[k] for k in
            ('test_priced', 'test_labelled', 'path_days')):
        raise ValueError('Path records disagree with the run summary')
    lines = [
        '| Method | Labelled stock-days | Accuracy | Precision | Recall | F1 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for key, label in (('momentum', 'One-day momentum'), ('xgboost', 'XGBoost'),
                       ('majority_up_reference', 'Always UP')):
        stats = summary[key]
        if stats['n'] != labelled:
            raise ValueError(f'{label} count differs from the labelled test set')
        values = ' | '.join(f'{stats[m]:.2%}' for m in ('accuracy', 'precision', 'recall', 'f1'))
        lines.append(f'| {label} | {labelled:,} | {values} |')
    if eligible == 0:
        lines.append('| Rule-gated four-agent model | 0 | — | — | — | — |')
    lines.extend(['', f'Path coverage: {eligible:,}/{priced:,} priced stock-days.',
                  f'Missing next-session labels: {priced - labelled:,}.'])
    if eligible == 0:
        lines.append('Paired full-model comparisons: 0. Analyst calls were not reached in this path audit.')
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    print(render(parser.parse_args().run_dir))
