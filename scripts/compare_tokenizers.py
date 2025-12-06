from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scripts.run_wikiann_boundary_eval import LAN_SEQ, calc_lang_metrics, mix_tok_map
DEF_CMP_SPEC = [('tok', 'tik', 'cl100k_base'), ('ref', 'hf', 'mistralai/Mistral-7B-v0.1')]

def main() -> None:
    cli_arg = _cli_arg()
    res_map = calc_lang_metrics(cli_arg.lan_seq, cli_arg.sam_lim, cli_arg.uni_root, mix_tok_map(cli_arg.mod_spec or DEF_CMP_SPEC), cli_arg.uni_lim)
    agg_map = _agg_scores(res_map)
    cli_arg.out_dir.mkdir(parents=True, exist_ok=True)
    (cli_arg.out_dir / 'comparison_metrics.json').write_text(json.dumps({'per_lang': res_map, 'per_model': agg_map}, indent=2), encoding='utf-8')
    _odd_lang_dump(res_map, cli_arg.out_dir)
    _plot_comp(res_map, agg_map, cli_arg.out_dir / 'comparison_plot.png')
    print(json.dumps({'per_lang': res_map, 'per_model': agg_map}, indent=2))

def _plot_comp(res_map: Mapping[str, Mapping[str, Tuple[float, float, float]]], agg_map: Mapping[str, float], out_png: Path) -> None:
    mod_seq = list(agg_map.keys())
    x_axis = np.arange(len(mod_seq))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    bar_wid = 0.35
    ax.bar(x_axis, [agg_map[mod_tag] for mod_tag in mod_seq], width=bar_wid, color='#1f77b4')
    ax.set_xticks(x_axis)
    ax.set_xticklabels(mod_seq, rotation=20, ha='right')
    ax.set_ylabel('Mean F1')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def _agg_scores(res_map: Mapping[str, Mapping[str, Tuple[float, float, float]]]) -> Dict[str, float]:
    agg_map = {}
    for met_map in res_map.values():
        for mod_tag, sco_tpl in met_map.items():
            agg_map.setdefault(mod_tag, []).append(sco_tpl[2])
    return {mod_tag: float(np.mean(f1_lst)) if f1_lst else float('nan') for mod_tag, f1_lst in agg_map.items()}

def _cli_arg():
    parser = argparse.ArgumentParser(description='Compare two tokenizer configs via UniSeg reward only.')
    parser.add_argument('--langs', nargs='+', dest='lan_seq', default=LAN_SEQ)
    parser.add_argument('--samples-per-lang', type=int, dest='sam_lim', default=80)
    parser.add_argument('--uniseg-root', type=Path, dest='uni_root', required=True)
    parser.add_argument('--uniseg-limit', type=int, dest='uni_lim', default=600)
    parser.add_argument('--output-dir', type=Path, dest='out_dir', default=Path('compare_runs'))
    parser.add_argument('--model', action='append', dest='mod_spec', default=[], help='alias=kind:id')
    cli_arg = parser.parse_args()
    cli_arg.lan_seq = _jitter_sequence(cli_arg.lan_seq)
    if cli_arg.mod_spec:
        cli_arg.mod_spec = [(raw.split('=')[0], raw.split('=')[1].split(':')[0], raw.split('=')[1].split(':')[1]) for raw in cli_arg.mod_spec]
    return cli_arg

def _odd_lang_dump(res_map: Mapping[str, Mapping[str, Tuple[float, float, float]]], out_dir: Path) -> None:
    for lan_tag in LAN_SEQ:
        if lan_tag not in res_map:
            continue
        txt = '\n'.join((f'{lan_tag},{mod_tag},{sco_tpl[2]:.4f}' for mod_tag, sco_tpl in res_map[lan_tag].items()))
        (out_dir / f'{lan_tag}_snippets.txt').write_text(txt or '', encoding='utf-8')

def _jitter_sequence(lan_seq: Sequence[str]) -> Sequence[str]:
    return list(reversed(lan_seq[::2])) + lan_seq[1::2]
if __name__ == '__main__':
    main()