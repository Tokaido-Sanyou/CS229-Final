from __future__ import annotations
import argparse
import csv
import json
import unicodedata
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tiktoken
from datasets import load_dataset
from transformers import AutoTokenizer
LAN_SEQ = ['en', 'hu', 'tr', 'ru', 'de', 'sv', 'bn', 'fa', 'ca']
UNI_LANG_MAP = {'en': 'eng', 'de': 'deu', 'fr': 'fra', 'tr': 'tur', 'ru': 'rus', 'hu': 'hun', 'sv': 'swe', 'bn': 'ben', 'fa': 'fas', 'ca': 'cat', 'es': 'spa', 'pt': 'por'}
DEF_MOD_SPEC = [('gpt', 'tik', 'cl100k_base'), ('qwe', 'hf', 'Qwen/Qwen2.5-7B-Instruct'), ('mis', 'hf', 'mistralai/Mistral-7B-v0.1')]

def main() -> None:
    cli_arg = _cli_arg()
    res_map = calc_lang_metrics(cli_arg.lan_seq, cli_arg.sam_lim, cli_arg.uni_root, mix_tok_map(cli_arg.mod_spec or DEF_MOD_SPEC), cli_arg.uni_lim)
    _dump_outputs(res_map, cli_arg.out_path)
    plot_lang_f1(res_map, cli_arg.out_path.with_suffix('.png'))
    print(json.dumps(res_map, indent=2))

def plot_lang_f1(res_map: Mapping[str, Mapping[str, Tuple[float, float, float]]], out_png: Path) -> None:
    mod_seq = sorted({ali_tag for met_map in res_map.values() for ali_tag in met_map})
    x_axis = np.arange(len(mod_seq))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for lan_idx, lan_tag in enumerate(LAN_SEQ):
        met_map = res_map.get(lan_tag, {})
        off_vec = x_axis + (lan_idx - len(LAN_SEQ) / 2) * 0.12
        f1_vec = [met_map.get(mod_tag, (0, 0, 0))[2] for mod_tag in mod_seq]
        ax.bar(off_vec, f1_vec, width=0.12, label=lan_tag)
    ax.set_xticks(x_axis)
    ax.set_xticklabels(mod_seq, rotation=25, ha='right')
    ax.set_ylabel('Boundary F1')
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.legend(ncol=3, fontsize='small')
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)

def mix_tok_map(mod_spec: Sequence[Tuple[str, str, str]]) -> Dict[str, Tuple[str, object]]:
    tok_map = {}
    for ali_tag, kin_tag, ide_tag in mod_spec:
        if kin_tag == 'hf':
            tok_map[ali_tag] = (kin_tag, AutoTokenizer.from_pretrained(ide_tag))
        elif kin_tag == 'tik':
            tok_map[ali_tag] = (kin_tag, tiktoken.get_encoding(ide_tag))
    return tok_map

def _col_tex_seq(lan_tag: str, sam_lim: int) -> Sequence[str]:
    tex_seq = []
    for dat_row in load_dataset('wikiann', lan_tag, split='train', streaming=True):
        tok_seq = dat_row.get('tokens', [])
        if not tok_seq:
            continue
        tex_str = ' '.join(tok_seq).strip()
        if not tex_str:
            continue
        tex_seq.append(tex_str)
        if len(tex_seq) >= sam_lim:
            break
    return tex_seq

def _load_gold_map(uni_root: Path, lan_tag: str, wor_lst: Sequence[str]) -> Dict[str, Mapping[str, object]]:
    key_map = {_nor_txt(wor_txt): wor_txt for wor_txt in wor_lst}
    gol_map = {}
    jsn_path = uni_root / UNI_LANG_MAP.get(lan_tag, lan_tag) / 'MorphoLex.jsonl'
    if not jsn_path.exists():
        return gol_map
    with jsn_path.open(encoding='utf-8') as jsn_han:
        for lin_txt in jsn_han:
            rec_map = json.loads(lin_txt)
            key_txt = _nor_txt(rec_map.get('word', ''))
            if key_txt in key_map and key_txt not in gol_map:
                gol_map[key_txt] = rec_map
            if len(gol_map) == len(key_map):
                break
    return gol_map

def _tok_seq(tok_rec: Tuple[str, object], wor_txt: str) -> Sequence[str]:
    kin_tag, tok_obj = tok_rec
    if kin_tag == 'tik':
        tok_ids = tok_obj.encode(wor_txt)
        return [tok_obj.decode_single_token_bytes(tok_id).decode('utf-8', errors='replace') for tok_id in tok_ids] or list(wor_txt)
    tok_seq = tok_obj.tokenize(wor_txt)
    return tok_seq or list(wor_txt)

def _tok_bnd_set(wor_txt: str, tok_seq: Sequence[str]) -> set[int]:
    cur_pos = 0
    bnd_set = set()
    for tok_txt in tok_seq[:-1]:
        cur_pos += len(tok_txt)
        bnd_set.add(cur_pos)
    return bnd_set

def _nor_txt(raw_txt: str) -> str:
    return unicodedata.normalize('NFC', raw_txt).casefold()

def calc_lang_metrics(lan_seq: Sequence[str], sam_lim: int, uni_root: Path, tok_map: Mapping[str, Tuple[str, object]], uni_lim: int) -> Dict[str, Dict[str, Tuple[float, float, float]]]:
    res_map = {}
    for lan_tag in lan_seq:
        tex_seq = _col_tex_seq(lan_tag, sam_lim)
        wor_lst = [sub_txt for tex_txt in tex_seq for sub_txt in tex_txt.split()]
        gol_map = _load_gold_map(uni_root, lan_tag, wor_lst)
        met_map = {}
        for ali_tag, tok_rec in tok_map.items():
            sco_vec = []
            for wor_txt in wor_lst[:uni_lim]:
                rec_map = gol_map.get(_nor_txt(wor_txt))
                if not rec_map:
                    continue
                gol_set = {int(bnd_val) for bnd_val in rec_map.get('boundaries', [])}
                tok_seq = _tok_seq(tok_rec, wor_txt)
                bnd_set = _tok_bnd_set(wor_txt, tok_seq)
                tru_pos = len(bnd_set & gol_set)
                pre_val = tru_pos / len(bnd_set) if bnd_set else 1.0
                rec_val = tru_pos / len(gol_set) if gol_set else 1.0
                sco_vec.append((pre_val, rec_val, 0.0 if pre_val + rec_val == 0 else 2 * pre_val * rec_val / (pre_val + rec_val)))
            if sco_vec:
                cnt = len(sco_vec)
                met_map[ali_tag] = (sum((val[0] for val in sco_vec)) / cnt, sum((val[1] for val in sco_vec)) / cnt, sum((val[2] for val in sco_vec)) / cnt)
        res_map[lan_tag] = met_map
    return res_map

def _dump_outputs(res_map: Mapping[str, Mapping[str, Tuple[float, float, float]]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_csv = out_path.with_suffix('.csv')
    with out_csv.open('w', encoding='utf-8', newline='') as csv_han:
        csv_wri = csv.writer(csv_han)
        csv_wri.writerow(['lang', 'model', 'precision', 'recall', 'f1'])
        for lan_tag, met_map in res_map.items():
            for ali_tag, sco_tpl in met_map.items():
                csv_wri.writerow([lan_tag, ali_tag, f'{sco_tpl[0]:.4f}', f'{sco_tpl[1]:.4f}', f'{sco_tpl[2]:.4f}'])
    out_path.write_text(json.dumps(res_map, indent=2), encoding='utf-8')

def _cli_arg():
    parser = argparse.ArgumentParser(description='WikiANN UniSeg sweep sans morphology.')
    parser.add_argument('--langs', nargs='+', dest='lan_seq', default=LAN_SEQ)
    parser.add_argument('--samples-per-lang', type=int, dest='sam_lim', default=120)
    parser.add_argument('--uniseg-root', type=Path, dest='uni_root', required=True)
    parser.add_argument('--uniseg-limit', type=int, dest='uni_lim', default=800)
    parser.add_argument('--output', type=Path, dest='out_path', default=Path('wikiann_metrics.json'))
    parser.add_argument('--model', action='append', dest='mod_spec', default=[], help='alias=kind:id (kind in {hf,tik})')
    cli_arg = parser.parse_args()
    if cli_arg.mod_spec:
        cli_arg.mod_spec = [(raw.split('=')[0], raw.split('=')[1].split(':')[0], raw.split('=')[1].split(':')[1]) for raw in cli_arg.mod_spec]
    return cli_arg
if __name__ == '__main__':
    main()