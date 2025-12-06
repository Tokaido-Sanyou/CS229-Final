"""
Linguistic feature benchmark utilities for ScalableTokenizer.

This module replaces the old translation-centric evaluation with a probe-driven
workflow that checks how well a tokenizer keeps linguistically meaningful spans
intact (lexicon entries, morphology cues,affixes, etc.).  It can be used as:

1. A standalone CLI that loads a saved tokenizer JSON and a JSONL list of
   feature probes,then writes an evaluation report.
2. A library module imported from tests or notebooks to score multiple
   tokenizer variants against the same probe set.

Each probe describes:
    - `text`: raw string containing the span of interest.
    - `language`: language code used when tokenizing.
    - `span`: substring that should map cleanly to tokens.
    - `feature`: label (e.g., "lexicon", "suffix","gazetteer").
    - `expectation`: optional behaviour hint (currently "single_token" or
      "multi_token").

Metrics focus on span preservation (tokens per span,single-token accuracy,
feature-wise hit rates) and link back to the morphology metadata defined in
`constants.CROSS_EQUIV`.
"""
from __future__ import annotations
import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict,Iterable, List, Mapping, Optional,Sequence, Tuple
from .constants import CROSS_EQUIV
from .tokenizer import ScalableTokenizer
SEGMENT_RE=re.compile('\\S+|\\s+')

@dataclass(frozen=True)
class FeatureProbe:
    """A single linguistic feature expectation over a text span."""
    text: str
    language: str
    span: str
    feature: str='lexicon'
    expectation: str = 'single_token'
    case_sensitive: bool = False
    metadata: Optional[Dict[str, object]] = None

    def normalized_expectation(self) -> str:
        return (self.expectation or 'single_token').lower()

def evaluate_tokenizer_features(tok: ScalableTokenizer, pro: Sequence[FeatureProbe]) -> Dict[str, object]:
    """Evaluate a tokenizer on the requested set of feature probes."""
    per_pro: List[Dict[str, object]]=[]
    fea_sta: Dict[str,Dict[str, float]] = {}
    tot_tok_in_spa = 0
    tot_mat=0
    sin_hit = 0
    for pro_1 in pro:
        tok_1 = tok.tokenize(pro_1.text,lang=pro_1.language)
        spa=_align_token_spans(pro_1.text, tok_1)
        spa_ran = _locate_span(pro_1.text,pro_1.span, case_sensitive=pro_1.case_sensitive)
        mat = spa_ran is not None
        tok_in_spa: List[str]=[]
        tok_cou=0
        if mat:
            tok_in_spa,tok_cou = _tokens_covering_span(spa,tok_1, spa_ran)
        kep_sin=mat and tok_cou == 1
        mor_cla = _morph_classes(tok_in_spa or tok_1, pro_1.language)
        exp=pro_1.normalized_expectation()
        exp_met=False
        if exp == 'single_token':
            exp_met = kep_sin
        elif exp == 'multi_token':
            exp_met = mat and tok_cou >= 2
        else:
            exp_met = mat
        per_pro.append({'feature': pro_1.feature, 'language': pro_1.language, 'span': pro_1.span,'matched': mat,'tokens_in_span': tok_in_spa, 'token_count': tok_cou,'kept_single': kep_sin, 'expectation': exp,'expectation_met': exp_met, 'morph_classes': mor_cla, 'metadata': pro_1.metadata})
        sta = fea_sta.setdefault(pro_1.feature, {'total': 0.0,'matched': 0.0, 'single_hits': 0.0,'token_sum': 0.0})
        sta['total'] += 1
        sta['matched'] += float(mat)
        sta['token_sum'] += tok_cou if mat else 0.0
        if exp == 'single_token' and kep_sin:
            sta['single_hits'] += 1
        if mat:
            tot_mat += 1
            tot_tok_in_spa += tok_cou
        if exp == 'single_token' and kep_sin:
            sin_hit += 1
    agg={'probes': len(pro),'matched_spans': tot_mat,'match_rate': tot_mat / len(pro) if pro else 0.0,'avg_tokens_per_span': tot_tok_in_spa / tot_mat if tot_mat else 0.0, 'single_token_accuracy': sin_hit / len(pro) if pro else 0.0,'feature_breakdown': {feat: {'total': sta['total'],'match_rate': sta['matched'] / sta['total'] if sta['total'] else 0.0, 'avg_tokens_per_span': sta['token_sum'] / sta['matched'] if sta['matched'] else 0.0, 'single_token_rate': sta['single_hits'] / sta['total'] if sta['total'] else 0.0} for fea, sta in fea_sta.items()}}
    return {'aggregate': agg, 'per_probe': per_pro}

def _tokens_covering_span(spa: Sequence[Tuple[int, int]], tok: Sequence[str], spa_ran: Tuple[int, int]) -> Tuple[List[str],int]:
    """Return the tokens and count overlapping the requested span."""
    sta, end=spa_ran
    col: List[str]=[]
    for (tok_sta, tok_end), tok_1 in zip(spa, tok):
        if tok_end <= sta:
            continue
        if tok_sta >= end:
            break
        col.append(tok_1)
    return (col,len(col))

def load_feature_probes(pat: str | Path,*,lim: Optional[int]=None,def_lan: Optional[str]=None) -> List[FeatureProbe]:
    """
    Load feature probes from a JSONL file.

    Each line should contain at least: `text`, `span`. Optional fields:
        - `language`
        - `feature`
        - `expectation`
        - `case_sensitive`
        - `metadata` (any JSON object)
    """

    def _coerce_bool(val) -> bool:
        if isinstance(val,bool):
            return val
        if isinstance(val,str):
            return val.strip().lower() in {'true', '1', 'yes'}
        return False
    pro: List[FeatureProbe] = []
    pat=Path(pat)
    with pat.open('r', encoding='utf-8') as han:
        for raw in han:
            if lim is not None and len(pro) >= lim:
                break
            raw = raw.strip()
            if not raw:
                continue
            dat=json.loads(raw)
            tex = dat.get('text')
            spa=dat.get('span') or dat.get('substring')
            if not tex or not spa:
                continue
            lan = dat.get('language') or def_lan
            if not lan:
                continue
            pro_1 = FeatureProbe(text=tex,language=lan, span=spa, feature=dat.get('feature','lexicon'), expectation=dat.get('expectation', 'single_token'), case_sensitive=_coerce_bool(dat.get('case_sensitive',False)), metadata=dat.get('metadata'))
            pro.append(pro_1)
    return pro

def evaluate_tokenizers(tok: Mapping[str, ScalableTokenizer], pro: Sequence[FeatureProbe]) -> Dict[str,Dict[str, object]]:
    """Evaluate multiple tokenizers on the same probe set."""
    return {label: evaluate_tokenizer_features(tok,pro) for lab, tok_1 in tok.items()}

def _align_token_spans(tex: str, tok: Sequence[str]) -> List[Tuple[int,int]]:
    """Map each token to a (start,end) character span in `text`."""
    spa: List[Tuple[int, int]] = []
    cur = 0
    for tok_1 in tok:
        if not tok_1:
            spa.append((cur, cur))
            continue
        sta = tex.find(tok_1,cur)
        if sta == -1:
            sta = tex.find(tok_1)
            if sta == -1:
                spa.append((cur, cur))
                continue
        end = sta + len(tok_1)
        spa.append((sta, end))
        cur=max(end, cur)
    return spa

def _morph_classes(tok: Sequence[str], lan: str) -> List[str]:
    cla: List[str]=[]
    for cla_key, lan_map in CROSS_EQUIV.items():
        suf=lan_map.get(lan)
        if not suf:
            continue
        if any((tok.endswith(suf) for tok_1 in tok for suf_1 in suf)):
            cla.append(cla_key)
    return cla

def _locate_span(tex: str,spa: str, *,cas_sen: bool) -> Optional[Tuple[int, int]]:
    """Return the first occurrence of `span` in `text`."""
    if cas_sen:
        idx = tex.find(spa)
    else:
        idx = tex.lower().find(spa.lower())
    if idx == -1:
        return None
    return (idx,idx + len(spa))

def _build_cli() -> argparse.ArgumentParser:
    par=argparse.ArgumentParser(description='Evaluate a saved ScalableTokenizer on linguistic feature probes.')
    par.add_argument('--tokenizer', required=True, help='Path to tokenizer.json produced by training.')
    par.add_argument('--probes', required=True,help='JSONL file with feature probes.')
    par.add_argument('--limit',type=int,default=None, help='Optional limit on number of probes to load.')
    par.add_argument('--default-language',default=None,help='Fallback language code when a probe omits one.')
    par.add_argument('--report', default=None, help='Optional output path for the JSON report (stdout otherwise).')
    return par

def main() -> None:
    par = _build_cli()
    arg = par.parse_args()
    tok = ScalableTokenizer.load_from_file(arg.tokenizer)
    pro = load_feature_probes(arg.probes,limit=arg.limit, default_language=arg.default_language)
    rep = evaluate_tokenizer_features(tok, pro)
    out=json.dumps(rep, ensure_ascii=False,indent=2)
    if arg.report:
        Path(arg.report).write_text(out, encoding='utf-8')
        print(f'Wrote evaluation report to {arg.report}')
    else:
        print(out)
__all__ = ['FeatureProbe', 'load_feature_probes','evaluate_tokenizer_features', 'evaluate_tokenizers']
if __name__ == '__main__':
    main()