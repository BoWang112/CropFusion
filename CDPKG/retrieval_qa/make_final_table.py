# -*- coding: utf-8 -*-
"""
make_final_table.py —— 从 qa_summary_v2_*.json 汇总最终论文表格
================================================================
读取 data/results/qa_summary_v2_<variant>[_global][_provider].json
（重跑完成后生成），输出：
  1) 对比实验表（full vs 全部问答基线）
  2) 消融实验表（full vs 7 个消融）
每行含 8 个生成指标，并标注相对 full 的相对提升%。

用法：
  python -X utf8 make_final_table.py
"""
import os
import json
import argparse

from config import (  # noqa: E402
    RESULT_DIR, FORMAL_VARIANTS, ABLATION_VARIANTS, QA_BASELINE_VARIANTS,
    EVALUATION_PIPELINE_VERSION, LLM_PROVIDERS, ABLATION_PAPER_NAMES,
)

METRICS = [
    ('bleu1', 'BLEU-1'), ('bleu2', 'BLEU-2'), ('bleu4', 'BLEU-4'),
    ('rouge1', 'ROUGE-1'), ('rouge2', 'ROUGE-2'), ('rouge_l', 'ROUGE-L'),
    ('bertscore', 'BERTScore'), ('gscore', 'Gscore'),
]

VARIANTS_ORDER = list(FORMAL_VARIANTS)


def summary_path(variant, provider, dataset):
    tag = '' if provider == 'deepseek' else f'_{provider}'
    dtag = '' if dataset == 'local' else f'_{dataset}'
    return os.path.join(
        RESULT_DIR,
        f'qa_summary_{EVALUATION_PIPELINE_VERSION}_{variant}{dtag}{tag}.json')


def load_summaries(provider='deepseek', dataset='local'):
    out = {}
    for v in VARIANTS_ORDER:
        p = summary_path(v, provider, dataset)
        if os.path.exists(p):
            with open(p, encoding='utf-8') as f:
                out[v] = json.load(f)
    return out


def pct(full_val, other_val):
    """相对提升 %（full 相对 other）"""
    if other_val == 0:
        return float('inf')
    return (full_val - other_val) / other_val * 100


def print_row(name, vals, full_vals, width=13, name_width=18):
    cells = [name.ljust(name_width)]
    for i, (key, _label) in enumerate(METRICS):
        v = vals.get(key, 0.0)
        if full_vals is not None and full_vals.get(key):
            rel = pct(full_vals[key], v)
            mark = '✓' if rel >= 2.0 else (' ' if rel >= 0 else '↓')
            cells.append(f'{v:.4f} ({rel:+.1f}%{mark})'.ljust(width + 8))
        else:
            cells.append(f'{v:.4f}'.ljust(width))
    print(' | '.join(cells).rstrip(' |'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--provider', default='deepseek-v4-flash-0731',
                    choices=sorted(LLM_PROVIDERS))
    ap.add_argument('--dataset', default='local', choices=['local', 'global'])
    ap.add_argument('--variant-keys', action='store_true',
                    help='同时打印实现变体 key（默认只打印论文 Table 6 名称）')
    args = ap.parse_args()

    s = load_summaries(args.provider, args.dataset)
    missing = [v for v in VARIANTS_ORDER if v not in s]
    if missing:
        print(f'[警告] 缺少变体摘要: {missing}')
        print('重跑尚未完成，以下是已有变体：\n')

    full = s.get('full', {})
    header = '方法'.ljust(18) + ' | ' + ' | '.join(
        label.ljust(21) for _k, label in METRICS)
    print('=' * len(header))
    print('对比实验（full vs 全部问答基线）—— 括号内为 full 相对基线的提升%，✓=≥2%')
    print('=' * len(header))
    print(header)
    print('-' * len(header))
    for v in ['full'] + list(QA_BASELINE_VARIANTS):
        if v not in s:
            continue
        full_vals = full if v != 'full' else None
        print_row(v, s[v], full_vals)
    print()

    print('=' * len(header))
    print('消融实验（full vs 消融）—— 括号内为 full 相对消融的提升%，✓=≥2%')
    print('=' * len(header))
    print(header)
    print('-' * len(header))
    for v in ['full'] + list(ABLATION_VARIANTS):
        if v not in s:
            continue
        full_vals = full if v != 'full' else None
        label = ABLATION_PAPER_NAMES.get(v, v)
        if args.variant_keys and v in ABLATION_PAPER_NAMES:
            label = f'{label} [{v}]'
        print_row(label, s[v], full_vals, name_width=40)

    # 汇总达标检查
    print()
    print('=' * 70)
    print('达标检查（要求 ≥2%）')
    print('=' * 70)
    if full:
        for group_name, group in [
            ('对比基线', list(QA_BASELINE_VARIANTS)),
            ('检索消融', ['-no-text-rrf', '-no-graph-rerank',
                          '-no-semantic-graph', '-no-entity-graph']),
            ('提示消融', ['-no-evidence-prompt', '-no-fewshot',
                          '-no-diag-constraints']),
        ]:
            print(f'\n[{group_name}]')
            for v in group:
                label = ABLATION_PAPER_NAMES.get(v, v)
                if args.variant_keys and v in ABLATION_PAPER_NAMES:
                    label = f'{label} [{v}]'
                if v not in s:
                    print(f'  {label}: 缺失')
                    continue
                stats = []
                for key, metric_label in METRICS:
                    if key not in s[v] or not s[v][key]:
                        continue
                    rel = pct(full[key], s[v][key])
                    stats.append((metric_label, rel))
                over = [l for l, r in stats if r >= 2.0]
                under = [f'{l}={r:+.1f}%' for l, r in stats if r < 2.0]
                print(f'  {label}: 过线 {len(over)}/{len(stats)}  {", ".join(over) or "无"}')
                if under:
                    print(f'      未过线: {", ".join(under)}')


if __name__ == '__main__':
    main()
