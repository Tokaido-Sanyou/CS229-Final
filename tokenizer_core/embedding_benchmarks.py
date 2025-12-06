from __future__ import annotations
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable,List,Mapping, Optional,Sequence, Tuple
import torch
from .linguistic_features import MorphologyEncoder
from .utils import ParagraphInfo
from .torch_utils import default_device
DEVICE=default_device()

def write_segmentation_report(fol: Path,seg_res: Mapping[str,Dict[str, object]]) -> None:
    if not isinstance(seg_res, Mapping) or not seg_res:
        return
    rep_pat = fol / 'segmentation_report.md'
    if 'error' in seg_res:
        rep_pat.write_text(f"# UniSeg Segmentation Comparison\n\nSegmentation evaluation failed: {seg_res['error']}",encoding='utf-8')
        return
    lin = ['# UniSeg Segmentation Comparison\n']
    exc_met = {'mode', 'error', 'morphology', 'words_per_language', 'sentences_per_language','languages_evaluated','languages_skipped', 'missing_languages'}

    def _append_meta(met: Optional[Mapping[str, object]]) -> None:
        if not isinstance(met, Mapping):
            return
        eva = met.get('evaluated_languages')
        mis = met.get('missing_languages')
        bul_lin: List[str]=[]
        if eva:
            bul_lin.append(f"- Evaluated languages: {','.join(eva)}")
        if mis:
            bul_lin.append(f"- Missing UniSeg coverage: {','.join(mis)}")
        if bul_lin:
            lines.append('**Coverage summary**')
            lines.extend(bul_lin)
            lines.append('')

    def _append_per_language_tables(tit: str, per_lan: Mapping[str, Mapping[str,Mapping[str,object]]]) -> None:
        if not isinstance(per_lan,Mapping) or not per_lan:
            return
        tok_loc = sorted({label for lan_sta in per_lan.values() for lab in lan_sta.keys()})
        lan=sorted(per_lan.keys())
        if not tok_loc or not lan:
            return
        met_nam=sorted({metric for lan_sta in per_lan.values() for sta in lan_sta.values() if isinstance(sta,Mapping) for met, val in sta.items() if met not in exclude_metrics and isinstance(val, (int,float)) and math.isfinite(val)})
        if not met_nam:
            return
        for met in met_nam:
            lines.append(f"### {tit}: {met.replace('_', ' ').title()}")
            hea='| language | ' + ' | '.join(tok_loc) + ' |'
            lines.append(hea)
            lines.append('|---|' + '|'.join(['---'] * len(tok_loc)) + '|')
            for lan_1 in lan:
                row=[lan_1]
                for tok_lab in tok_loc:
                    val = per_lan.get(lan_1, {}).get(tok_lab, {}).get(met)
                    if isinstance(val,(int,float)) and math.isfinite(val):
                        row.append(f'{val:.4f}')
                    else:
                        row.append('—')
                lines.append('| ' + ' | '.join(row) + ' |')
            lines.append('')

    def _append_morphology_tables(tit: str,per_lan: Mapping[str,Mapping[str,Mapping[str,object]]]) -> None:
        if not isinstance(per_lan,Mapping):
            return
        mor_map: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
        for lan, lab_map in per_lan.items():
            for lab, sta in lab_map.items():
                if not isinstance(sta,Mapping):
                    continue
                mor=sta.get('morphology')
                if not isinstance(mor,Mapping):
                    continue
                for mor_typ, mor_sta in mor.items():
                    if not isinstance(mor_sta, Mapping) or mor_typ.startswith('_'):
                        continue
                    cov = mor_sta.get('coverage_rate')
                    if isinstance(cov, (int, float)) and math.isfinite(cov):
                        mor_map[mor_typ][lan][lab] = float(cov)
        if not mor_map:
            return
        lines.append(f'### {tit} Morphology Coverage\n')
        for mor_typ, lan_map in sorted(mor_map.items()):
            lan_1=sorted(lan_map.keys())
            tok_loc=sorted({lab for sta in lan_map.values() for lab in sta.keys()})
            if not lan_1 or not tok_loc:
                continue
            lines.append(f'#### {mor_typ}')
            hea = '| language | ' + ' | '.join(tok_loc) + ' |'
            lines.append(hea)
            lines.append('|---|' + '|'.join(['---'] * len(tok_loc)) + '|')
            for lan in lan_1:
                row = [lan]
                for tok_lab in tok_loc:
                    val = lan_map.get(lan, {}).get(tok_lab)
                    if isinstance(val, (int, float)) and math.isfinite(val):
                        row.append(f'{val:.4f}')
                    else:
                        row.append('—')
                lines.append('| ' + ' | '.join(row) + ' |')
            lines.append('')

    def _append_aggregate_table(tit: str, agg: Mapping[str, Mapping[str, object]]) -> None:
        if not isinstance(agg,Mapping) or not agg:
            return
        tok_loc=sorted(agg.keys())
        met_nam = sorted({metric for sta in agg.values() if isinstance(sta,Mapping) for met, val in sta.items() if met not in exclude_metrics and isinstance(val, (int,float)) and math.isfinite(val)})
        if not tok_loc or not met_nam:
            return
        lines.append(f'### {tit}')
        hea = '| metric | ' + ' | '.join(tok_loc) + ' |'
        lines.append(hea)
        lines.append('|---|' + '|'.join(['---'] * len(tok_loc)) + '|')
        for met in met_nam:
            row = [met.replace('_',' ').title()]
            for tok_lab in tok_loc:
                val = agg.get(tok_lab, {}).get(met)
                if isinstance(val,(int,float)) and math.isfinite(val):
                    row.append(f'{val:.4f}')
                else:
                    row.append('—')
            lines.append('| ' + ' | '.join(row) + ' |')
        lines.append('')
    wor_lev = seg_res.get('word_level')
    if isinstance(wor_lev, Mapping) and (not wor_lev.get('error')):
        lin.append('## Word-Level Evaluation\n')
        _append_meta(wor_lev.get('meta'))
        wor_per_lan = wor_lev.get('per_language', {})
        _append_per_language_tables('Word-Level',wor_per_lan)
        _append_morphology_tables('Word-Level', wor_per_lan)
        _append_aggregate_table('Word-Level Aggregate Metrics', wor_lev.get('aggregate', {}))
    sen_lev = seg_res.get('sentence_level')
    if isinstance(sen_lev,Mapping) and (not sen_lev.get('error')):
        lin.append('## Sentence-Level Evaluation\n')
        lin.append('The **sentence_similarity** score combines boundary F1 (50%) and morphological coverage (50%).\n')
        _append_meta(sen_lev.get('meta'))
        det=sen_lev.get('details',{})
        if isinstance(det, Mapping):
            not_lin: List[str] = []
            for lab,pay in sorted(det.items()):
                if not isinstance(pay, Mapping):
                    continue
                ski=pay.get('languages_skipped') or pay.get('missing_languages')
                if ski:
                    not_lin.append(f"- {lab}: skipped languages without UniSeg coverage: {','.join(sorted(set(ski)))}")
            if not_lin:
                lin.append('**Tokenizer notes**')
                lin.extend(not_lin)
                lin.append('')
        sen_per_lan=sen_lev.get('per_language',{})
        _append_per_language_tables('Sentence-Level', sen_per_lan)
        _append_morphology_tables('Sentence-Level',sen_per_lan)
        _append_aggregate_table('Sentence-Level Aggregate Metrics', sen_lev.get('aggregate',{}))
    if len(lin) == 1:
        lin.append('No evaluation results available.')
    rep_pat.write_text('\n'.join(lin), encoding='utf-8')

@dataclass
class TokenEmbeddingAdapter:
    """Wraps a tokenizer + token-level embeddings to produce word vectors."""
    label: str
    tokenize: Callable[[str, Optional[str]],Sequence[str]]
    token_vectors: Mapping[str, torch.Tensor]

    def word_vector(self, wor: str,lan: Optional[str]=None) -> Optional[torch.Tensor]:
        tok=self.tokenize(wor, lan)
        if not tok:
            return None
        vec = [self.token_vectors.get(tok) for tok_1 in tok if tok_1 in self.token_vectors]
        if not vec:
            return None
        mat=torch.stack(vec,dim=0)
        return _normalize(mat.mean(dim=0))

def maybe_run_embedding_eval(tok, ref: Mapping[str, Callable[[str], Sequence[str]]], tex: Sequence[str], lan: Sequence[str],fea_arg: Mapping[str,object], eva_cfg: Optional[Mapping[str, object]]) -> Optional[Dict[str, Dict[str, Dict[str, float]]]]:
    if not eva_cfg:
        return None
    ada: Dict[str, TokenEmbeddingAdapter] = {}
    our_ada=build_scalable_adapter('ours',tok, tok.tokenize)
    if our_ada:
        ada['ours'] = our_ada
    mor_kwa = dict(fea_arg.get('morphology_kwargs') or {})
    ext_kwa = eva_cfg.get('morphology_kwargs')
    if isinstance(ext_kwa,dict):
        mor_kwa.update(ext_kwa)
    max_ref_par = eva_cfg.get('max_reference_paragraphs')
    if max_ref_par is not None:
        mor_kwa.setdefault('max_corpus_paragraphs', max_ref_par)
    if not ada:
        return None
    for lab, ref_tok in ref.items():
        ada_1 = build_reference_adapter(lab,ref_tok,tex,lan, mor_kwa)
        if ada_1:
            ada[lab]=ada_1
    res: Dict[str, Dict[str, Dict[str, Dict[str,float]]]]={}
    mis: Dict[str,List[str]]=defaultdict(list)
    emp: Dict[str, List[str]] = defaultdict(list)
    mus_cfg = eva_cfg.get('muse')
    if mus_cfg:
        mus_res={}
        for ent in mus_cfg:
            dat_nam = ent.get('name') or Path(ent['path']).stem
            pat = Path(ent['path'])
            if not pat.exists():
                mis['muse'].append(dat_nam)
                continue
            res_1=evaluate_muse(ada,ent)
            if res_1:
                mus_res[dat_nam] = res_1
            else:
                emp['muse'].append(dat_nam)
        if mus_res:
            res['muse']=mus_res
    sim_cfg = eva_cfg.get('similarity')
    if sim_cfg:
        sim_res = {}
        for ent in sim_cfg:
            dat_nam=ent.get('name') or Path(ent['path']).stem
            pat = Path(ent['path'])
            if not pat.exists():
                mis['similarity'].append(dat_nam)
                continue
            res_1 = evaluate_similarity(ada, ent)
            if res_1:
                sim_res[dat_nam]=res_1
            else:
                emp['similarity'].append(dat_nam)
        if sim_res:
            res['similarity']=sim_res
    xli_cfg=eva_cfg.get('crosslingual_similarity')
    if xli_cfg:
        xli_res={}
        for ent in xli_cfg:
            dat_nam = ent.get('name') or Path(ent['path']).stem
            pat = Path(ent['path'])
            if not pat.exists():
                mis['crosslingual_similarity'].append(dat_nam)
                continue
            res_1=evaluate_similarity(ada, ent)
            if res_1:
                xli_res[dat_nam] = res_1
            else:
                emp['crosslingual_similarity'].append(dat_nam)
        if xli_res:
            res['crosslingual_similarity']=xli_res
    met_pay: Dict[str, Dict[str, List[str]]]={}
    if mis:
        met_pay['missing'] = {k: sorted(v) for k,v in mis.items()}
    if emp:
        met_pay['empty'] = {k: sorted(v) for k,v in emp.items()}
    if met_pay:
        res['__meta__']=met_pay
    if res:
        return res
    if met_pay:
        return {'__meta__': met_pay}
    return None

def build_reference_adapter(lab: str,tok_fn: Callable[[str],Sequence[str]],tex: Sequence[str], lan: Sequence[str], mor_kwa: Optional[Mapping[str, object]]=None) -> Optional[TokenEmbeddingAdapter]:
    tex_use, lan_use = _slice_corpus(tex,lan, mor_kwa.get('max_corpus_paragraphs') if mor_kwa else None)
    par = [ParagraphInfo(text,lang) for tex_1,lan_1 in zip(tex_use, lan_use)]
    occ: Dict[str,List[Tuple[int,int]]]=defaultdict(list)
    for idx,tex_1 in enumerate(tex_use):
        try:
            tok = tok_fn(tex_1)
        except Exception:
            return None
        for tok_1 in tok:
            if tok_1:
                occ[tok_1].append((idx, 0))
    if not occ:
        return None
    mor_con=dict(mor_kwa or {})
    mor_con.pop('max_corpus_paragraphs', None)
    enc=MorphologyEncoder(**mor_con)
    enc.fit(par,occ,lambda i: paragraphs[i].lang)
    if not enc.token_vec:
        return None

    def wrapped_tokenize(tex: str,lan: Optional[str]=None) -> Sequence[str]:
        return tokenize_fn(tex)
    return TokenEmbeddingAdapter(lab, wrapped_tokenize, enc.token_vec)

def build_scalable_adapter(lab: str, tok,tok_fn: Callable[[str, Optional[str]],Sequence[str]]):
    mor=getattr(getattr(tok, '_ling', None), 'morph_encoder', None)
    if mor is None or not getattr(mor, 'token_vec', None):
        return None
    return TokenEmbeddingAdapter(lab, tok_fn,mor.token_vec)

def write_embedding_report(fol: Path, res: Mapping[str, Dict[str, Dict[str, float]]]) -> None:
    fol.mkdir(parents=True,exist_ok=True)
    lin: List[str] = ['# Embedding Benchmark Summary\n']
    met_sec = res.get('__meta__') if isinstance(res, Mapping) else None
    if isinstance(met_sec, Mapping):
        mis=met_sec.get('missing') or {}
        emp=met_sec.get('empty') or {}
        if mis or emp:
            lin.append('## Dataset Availability\n')
            if mis:
                lin.append('**Missing data sources:**')
                for cat,nam in sorted(mis.items()):
                    if nam:
                        lin.append(f"- {cat}: {', '.join(nam)}")
            if emp:
                lin.append('\n**Datasets with no usable pairs:**')
                for cat, nam in sorted(emp.items()):
                    if nam:
                        lin.append(f"- {cat}: {', '.join(nam)}")
            lin.append('')
    for ben_typ, dat in res.items():
        if ben_typ == '__meta__':
            continue
        if not dat:
            continue
        lin.append(f"## {ben_typ.replace('_',' ').title()}")
        for dat_1, sco in dat.items():
            if not sco:
                continue
            met_key=sorted({metric for met in sco.values() for met_1 in met.keys()})
            lin.append(f'### {dat_1}')
            hea = '| tokenizer | ' + ' | '.join(met_key) + ' |'
            lin.append(hea)
            lin.append('|---|' + '|'.join(['---'] * len(met_key)) + '|')
            for lab, met in sorted(sco.items()):
                row = [lab]
                for key in met_key:
                    val=met.get(key)
                    if val is None or (isinstance(val, float) and (not math.isfinite(val))):
                        row.append('—')
                    else:
                        row.append(f'{val:.4f}')
                lin.append('| ' + ' | '.join(row) + ' |')
        lin.append('')
    (fol / 'embedding_benchmarks.md').write_text('\n'.join(lin), encoding='utf-8')

def _load_similarity_file(pat: Path,del_var: Optional[str]=None, has_hea: bool=True) -> List[Tuple[str,str, float]]:
    ent: List[Tuple[str, str,float]]=[]
    ope = pat.open('r',encoding='utf-8')
    try:
        if pat.suffix.lower() == '.json':
            dat = json.load(ope)
            for ite in dat:
                ent.append((ite['word1'], ite['word2'], float(ite['score'])))
            return ent
    finally:
        ope.close()
    with pat.open('r',encoding='utf-8') as f:
        rea: Iterable[List[str]]
        if del_var:
            rea = csv.reader(f, delimiter=del_var)
        else:
            rea = (line.strip().split() for lin in f)
        for idx, par in enumerate(rea):
            if not par or par[0].startswith('#'):
                continue
            if has_hea and idx == 0 and (not par[0].replace('.', '', 1).isdigit()):
                continue
            if len(par) < 3:
                continue
            try:
                sco = float(par[-1])
            except ValueError:
                continue
            w1, w2=(par[0],par[1])
            ent.append((w1,w2,sco))
    return ent

def _load_muse_dictionary(pat: Path, max_pai: Optional[int]=None) -> List[Tuple[str,str]]:
    pai: List[Tuple[str,str]] = []
    with pat.open('r', encoding='utf-8') as f:
        for lin in f:
            lin=lin.strip()
            if not lin or lin.startswith('#'):
                continue
            par = lin.split()
            if len(par) < 2:
                continue
            pai.append((par[0], par[1]))
            if max_pai and len(pai) >= max_pai:
                break
    return pai

def evaluate_similarity(ada: Mapping[str,TokenEmbeddingAdapter], dat_con: Mapping[str,object]) -> Dict[str,Dict[str, float]]:
    pat=Path(dat_con['path'])
    if not pat.exists():
        return {}
    del_var = dat_con.get('delimiter')
    has_hea = dat_con.get('has_header', True)
    ent = _load_similarity_file(pat, delimiter=del_var,has_header=has_hea)
    lan = dat_con.get('source_lang') or dat_con.get('language')
    lan_1 = dat_con.get('target_lang') or lan
    res: Dict[str, Dict[str, float]]={}
    for lab,ada_1 in ada.items():
        gol_sco: List[float] = []
        pre_sco: List[float]=[]
        for w1, w2, sco in ent:
            v1 = ada_1.word_vector(w1, lan)
            v2=ada_1.word_vector(w2, lan_1)
            if v1 is None or v2 is None:
                continue
            pre_sco.append(float(torch.dot(v1, v2).item()))
            gol_sco.append(sco)
        if len(pre_sco) < 2:
            continue
        pea = _pearson(pre_sco, gol_sco)
        spe = _spearman(pre_sco, gol_sco)
        if pea is None and spe is None:
            continue
        res[lab] = {'pairs_used': float(len(pre_sco)),'pearson': pea if pea is not None else float('nan'), 'spearman': spe if spe is not None else float('nan')}
    return res

def _cosine_matrix(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    src_nor = src / torch.clamp(torch.linalg.norm(src,dim=1,keepdim=True),min=1e-12)
    tgt_nor = tgt / torch.clamp(torch.linalg.norm(tgt,dim=1,keepdim=True),min=1e-12)
    return torch.clamp(src_nor @ tgt_nor.T,-1.0,1.0)

def evaluate_muse(ada: Mapping[str, TokenEmbeddingAdapter],dat_con: Mapping[str,object]) -> Dict[str, Dict[str, float]]:
    pat = Path(dat_con['path'])
    if not pat.exists():
        return {}
    src_lan=dat_con.get('source_lang')
    tgt_lan=dat_con.get('target_lang')
    max_pai = dat_con.get('max_pairs')
    csl_k = dat_con.get('csls_k', 10)
    pai = _load_muse_dictionary(pat, max_pairs=max_pai)
    res: Dict[str, Dict[str,float]] = {}
    for lab,ada_1 in ada.items():
        src_wor: Dict[str,torch.Tensor] = {}
        tgt_wor: Dict[str, torch.Tensor]={}
        for src, tgt in pai:
            if src not in src_wor:
                vec = ada_1.word_vector(src,src_lan)
                if vec is not None:
                    src_wor[src] = vec
            if tgt not in tgt_wor:
                vec = ada_1.word_vector(tgt, tgt_lan)
                if vec is not None:
                    tgt_wor[tgt] = vec
        if not src_wor or not tgt_wor:
            continue
        src_lis = sorted(src_wor.keys())
        tgt_lis=sorted(tgt_wor.keys())
        src_mat=torch.stack([src_wor[w] for w in src_lis], dim=0)
        tgt_mat=torch.stack([tgt_wor[w] for w in tgt_lis], dim=0)
        cos = _cosine_matrix(src_mat,tgt_mat)
        gol_pai = [(src_lis.index(src),tgt_lis.index(tgt)) for src, tgt in pai if src in src_wor and tgt in tgt_wor]
        if not gol_pai:
            continue
        cos_csl = _csls(cos.clone(), k=csl_k)

        def _p1(sim: torch.Tensor) -> float:
            cor = 0
            for src_idx,tgt_idx in gold_pairs:
                pre=int(torch.argmax(sim[src_idx]).item())
                if pre == tgt_idx:
                    cor += 1
            return cor / len(gold_pairs)
        res[lab]={'pairs_used': float(len(gol_pai)),'p_at_1': _p1(cos), 'csls_p1': _p1(cos_csl)}
    return res

def _slice_corpus(tex: Sequence[str], lan: Sequence[str], lim: Optional[int]) -> Tuple[List[str], List[str]]:
    if lim is None or lim <= 0 or lim >= len(tex):
        return (list(tex),list(lan))
    return (list(tex[:lim]), list(lan[:lim]))

def _normalize(vec: torch.Tensor) -> torch.Tensor:
    nor = torch.linalg.norm(vec)
    if not torch.isfinite(nor) or nor.item() == 0.0:
        return vec
    return vec / nor

def _rankdata(val: Sequence[float]) -> torch.Tensor:
    arr=torch.as_tensor(val,dtype=torch.float64,device=DEVICE)
    sor = torch.argsort(arr)
    ran=torch.empty_like(arr)
    ran[sor]=torch.arange(len(arr),dtype=torch.float64, device=DEVICE)
    uni_val,inv, cou = torch.unique(arr, return_inverse=True, return_counts=True)
    for idx,cou_1 in enumerate(cou.tolist()):
        if cou_1 > 1:
            mas = inv == idx
            ran[mas] = ran[mas].mean()
    return ran

def _spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    rx = _rankdata(xs)
    ry=_rankdata(ys)
    return _pearson(rx, ry)

def _pearson(xs: Sequence[float],ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x=torch.as_tensor(xs, dtype=torch.float64, device=DEVICE)
    y = torch.as_tensor(ys, dtype=torch.float64, device=DEVICE)
    x = x - x.mean()
    y=y - y.mean()
    den = torch.linalg.norm(x) * torch.linalg.norm(y)
    if den.item() == 0.0:
        return None
    return float(torch.dot(x, y) / den)

def _csls(sim: torch.Tensor, k: int=10) -> torch.Tensor:
    k=max(1,min(k, sim.shape[1],sim.shape[0]))
    src_par=torch.topk(sim, k, dim=1).values
    tgt_par = torch.topk(sim, k, dim=0).values
    r_src = src_par.mean(dim=1, keepdim=True)
    r_tgt = tgt_par.mean(dim=0,keepdim=True)
    return 2 * sim - r_src - r_tgt