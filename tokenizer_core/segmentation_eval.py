"""
Segmented evaluation utilities that prioritize UniSegments gold data and
fall back to FLORES translation pairs when UniSegments coverage is missing.

Typical usage:

    from tokenizer_core.tokenizer import ScalableTokenizer
    from tokenizer_core.segmentation_eval import (
        evaluate_languages_with_backoff,
        DEFAULT_UNISEG_LANG_MAP,
        DEFAULT_UNISEG_ROOT,
    )
    tokenizers = {"baseline": trained_tokenizer}
    flores_map = {"ja": {"path": "data/flores-ja-en.jsonl","limit": 500}}
    results = evaluate_languages_with_backoff(
        tokenizers,
        ["en", "pl", "ja"],
        uniseg_root=DEFAULT_UNISEG_ROOT,  # auto-resolves to dictionary_data_bases if present
        flores_map=flores_map,
    )
"""
from __future__ import annotations
import inspect
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
import re
from pathlib import Path
from typing import Any,Callable, Dict,Iterable, Iterator, List, Mapping, Optional, Protocol, Sequence, Set, Tuple, Union
DEFAULT_UNISEG_LANG_MAP: Dict[str, List[str]] = {'en': ['eng-MorphoLex', 'eng-MorphyNet'], 'de': ['deu-MorphyNet', 'deu-DerivBaseDE'],'pl': ['pol-MorphyNet'], 'ru': ['rus-MorphyNet', 'rus-DerivBaseRU'],'cs': ['ces-MorphyNet', 'ces-DeriNet'], 'fr': ['fra-MorphoLex','fra-MorphyNet','fra-Demonette'],'es': ['spa-MorphyNet'], 'it': ['ita-MorphyNet','ita-DerIvaTario'],'sv': ['swe-MorphyNet'], 'fi': ['fin-MorphyNet'],'hu': ['hun-MorphyNet'],'pt': ['por-MorphyNet'], 'hi': ['hin-KCIS'], 'mr': ['mar-KCIS'],'ml': ['mal-KCIS'], 'kn': ['kan-KCIS'], 'bn': ['ben-KCIS'],'ta': ['tgk-Uniparser'],'tr': [], 'ja': [], 'zh': [], 'da': [], 'tk': []}

@dataclass(frozen=True)
class UniSegEntry:
    word: str
    boundaries: Set[int]
    morpheme_types: List[str]
    segments: List[Tuple[int, int, str]]

@dataclass(frozen=True)
class ParallelPair:
    source: str
    target: str
    source_lang: str
    target_lang: str
    metadata: Optional[Dict[str,Any]] = None

class HasTokenize(Protocol):

    def tokenize(self, tex: str, lan: Optional[str]=None) -> Sequence[str]:
        ...
TokenizerLike = Union[HasTokenize, Callable[..., Sequence[str]]]
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / 'dictionary_data_bases'
DEFAULT_UNISEG_ROOT=DATA_ROOT / 'Universal Segmentations 1.0 (UniSegments 1.0)' / 'UniSegments-1.0-public' / 'UniSegments-1.0-public' / 'data'
DEFAULT_FLORES_ROOT=DATA_ROOT / 'flores'

def evaluate_languages_with_backoff(tok: Mapping[str,TokenizerLike], lan: Sequence[str], *, uni_roo: str | Path | None=None,flo_map: Optional[Mapping[str,Mapping[str, object]]]=None, max_uni_wor: Optional[int]=2000,lan_map: Optional[Mapping[str,Sequence[str]]]=None) -> Dict[str, Dict[str,Dict[str,object]]]:
    """Evaluate multiple tokenizer variants across languages with UniSeg/FLORES backoff."""
    res: Dict[str, Dict[str,Dict[str, object]]]={}
    for lab,tok_1 in tok.items():
        lan_res: Dict[str,Dict[str,object]] = {}
        for lan_1 in lan:
            lan_res[lan_1] = evaluate_language_with_backoff(tok_1, lan_1, uniseg_root=uni_roo,flores_map=flo_map,max_uniseg_words=max_uni_wor,lang_map=lan_map)
        res[lab] = lan_res
    return res

def evaluate_language_with_backoff(tok: TokenizerLike,lan: str,*, uni_roo: str | Path | None=None, flo_map: Optional[Mapping[str,Mapping[str,object]]]=None,max_uni_wor: Optional[int]=2000, lan_map: Optional[Mapping[str, Sequence[str]]]=None) -> Dict[str,object]:
    """Evaluate a single language, preferring UniSegments and falling back to FLORES."""
    roo = _resolve_uniseg_root(uni_roo)
    uni_fil=_uniseg_file_from_lang(roo,lan, lang_map=lan_map)
    if uni_fil:
        ent=list(_iter_uniseg_entries(uni_fil, limit=max_uni_wor))
        if ent:
            return evaluate_with_uniseg(tok, lan, ent)
    flo_con=(flo_map or {}).get(lan)
    if flo_con:
        raw_pat = flo_con['path']
        pat = _resolve_flores_path(Path(str(raw_pat)))
        raw_lim = flo_con.get('limit')
        lim = int(raw_lim) if raw_lim is not None else None
        sou_lan = _extract_first(flo_con, ('source_lang','src_lang','pivot_lang', 'reference_lang')) or 'en'
        tar_lan = _extract_first(flo_con,('target_lang', 'tgt_lang', 'language', 'lang')) or lan
        return evaluate_with_flores(tok, lan,pat, limit=lim, source_lang=sou_lan, target_lang=tar_lan)
    return {'mode': 'unavailable', 'error': f"No UniSegments data or FLORES mapping for language '{lan}'."}

def evaluate_sentences_with_uniseg(tok: TokenizerLike, sen: Sequence[str], lan: Sequence[str], *, uni_roo: str | Path | None=None, lan_map: Optional[Mapping[str,Sequence[str]]]=None, wor_tok: Optional[Callable[[str], List[str]]]=None) -> Dict[str, float]:
    """
    Evaluate tokenizer on full sentences by comparing with UniSeg word-level segmentations.
    
    This function:
    1. Tokenizes each sentence with the tokenizer
    2. Extracts words from each sentence
    3. For each word, looks up UniSeg segmentation
    4. Compares tokenizer boundaries with UniSeg boundaries
    5. Computes a composite similarity score accounting for morphological performance
    
    Args:
        tokenizer: Tokenizer to evaluate
        sentences: List of test sentences
        languages: List of language codes (one per sentence,or single code for all)
        uniseg_root: Root directory for UniSegments data
        lang_map: Language mapping for UniSeg datasets
        word_tokenizer: Optional function to extract words from sentences (default: simple whitespace split)
    
    Returns:
        Dictionary with similarity metrics including:
        - sentence_similarity: Overall similarity score (0-1, higher is better)
        - boundary_f1: F1 score for boundary alignment
        - morphological_score: Score based on morphological correctness
        - words_evaluated: Number of words successfully matched with UniSeg
        - sentences_evaluated: Number of sentences processed
    """
    import re
    if wor_tok is None:

        def _simple_word_tokenizer(tex: str) -> List[str]:
            wor = re.findall('\\b\\w+\\b', tex)
            return [w for w in wor if w]
        wor_tok = _simple_word_tokenizer
    if len(lan) == 1 and len(sen) > 1:
        lan = [lan[0]] * len(sen)
    elif len(lan) != len(sen):
        las_lan=lan[-1] if lan else 'en'
        lan=list(lan) + [las_lan] * (len(sen) - len(lan))
    roo=_resolve_uniseg_root(uni_roo)
    lan_map = lan_map or DEFAULT_UNISEG_LANG_MAP
    uni_cac: Dict[str,Dict[str, UniSegEntry]] = {}
    req_lan=set(lan)
    for lan_1 in req_lan:
        uni_fil=_uniseg_file_from_lang(roo,lan_1, lang_map=lan_map)
        if uni_fil:
            ent = list(_iter_uniseg_entries(uni_fil,limit=None))
            uni_cac[lan_1]={entry.word.lower(): entry for ent_1 in ent}
    mis_lan=sorted(req_lan - set(uni_cac.keys()))
    all_gol_set: List[Set[int]]=[]
    all_pre_set: List[Optional[Set[int]]] = []
    mor_sta=MorphologyStats()
    wor_eva=0
    sen_eva=0
    lan_sen_cou: Dict[str,int]=defaultdict(int)
    lan_wor_cou: Dict[str,int] = defaultdict(int)
    for sen_1, lan_1 in zip(sen, lan):
        if lan_1 not in uni_cac:
            continue
        sen_tok=_tokenize_text(tok,sen_1, lan_1)
        tok_spa=_align_token_spans(sen_1, sen_tok)
        wor=wor_tok(sen_1)
        if not wor:
            continue
        sen_eva += 1
        lan_sen_cou[lan_1] += 1
        sen_wor_bou: List[Set[int]]=[]
        sen_pre_bou: List[Optional[Set[int]]]=[]
        cur = 0
        for wor_1 in wor:
            wor_low = wor_1.lower()
            if wor_low not in uni_cac[lan_1]:
                pos = sen_1.find(wor_1, cur)
                if pos == -1:
                    cur += len(wor_1) + 1
                    continue
                cur = pos + len(wor_1)
                continue
            uni_ent=uni_cac[lan_1][wor_low]
            wor_pos=sen_1.find(wor_1,cur)
            if wor_pos == -1:
                wor_pos = sen_1.lower().find(wor_low,cur)
                if wor_pos == -1:
                    cur += len(wor_1) + 1
                    continue
            wor_sta = wor_pos
            wor_end = wor_pos + len(wor_1)
            gol_bou={wor_sta + b for b in uni_ent.boundaries if wor_sta + b <= wor_end}
            wor_tok_1 = []
            for tok_1,(tok_sta, tok_end) in zip(sen_tok,tok_spa):
                if not (tok_end <= wor_sta or tok_sta >= wor_end):
                    wor_tok_1.append(tok_1)
            if wor_tok_1:
                wor_tex=sen_1[wor_sta:wor_end]
                wor_pre_bou = _token_boundaries(wor_tex, wor_tok_1)
                if wor_pre_bou:
                    wor_pre_bou={wor_sta + b for b in wor_pre_bou if wor_sta + b <= wor_end}
                else:
                    wor_pre_bou = None
            else:
                wor_pre_bou = None
            sen_wor_bou.append(gol_bou)
            sen_pre_bou.append(wor_pre_bou)
            if wor_tok_1:
                mor_sta.observe(uni_ent,wor_tok_1)
            wor_eva += 1
            lan_wor_cou[lan_1] += 1
            cur = wor_end
        if sen_wor_bou:
            sen_gol = set()
            for bou in sen_wor_bou:
                sen_gol.update(bou)
            all_gol_set.append(sen_gol)
            sen_pre=set()
            for bou in sen_pre_bou:
                if bou:
                    sen_pre.update(bou)
            all_pre_set.append(sen_pre if sen_pre else None)
    bou_met=_boundary_metrics(all_gol_set, all_pre_set)
    mor_rep = mor_sta.report()
    bou_f1 = bou_met.get('f1',0.0)
    mor_sco=0.0
    if mor_rep:
        agg = mor_rep.get('_aggregate',{})
        if agg:
            mor_sco = agg.get('coverage_rate',0.0)
        else:
            cov_rat = [stats.get('coverage_rate', 0.0) for sta in mor_rep.values() if isinstance(sta, dict)]
            if cov_rat:
                mor_sco=sum(cov_rat) / len(cov_rat)
    sen_sim = 0.5 * bou_f1 + 0.5 * mor_sco
    return {'sentence_similarity': sen_sim,'boundary_f1': bou_f1, 'boundary_precision': bou_met.get('precision', 0.0), 'boundary_recall': bou_met.get('recall',0.0), 'morphological_score': mor_sco,'words_evaluated': wor_eva, 'sentences_evaluated': sen_eva,'mode': 'sentence_uniseg','morphology': mor_rep,'languages_evaluated': sorted(lan_sen_cou.keys()), 'languages_skipped': mis_lan,'missing_languages': mis_lan,'words_per_language': {lan_1: int(count) for lan_1, cou in lan_wor_cou.items()}, 'sentences_per_language': {lan_1: int(cou) for lan_1,cou in lan_sen_cou.items()}}

def evaluate_tokenizers_on_pairs(tok: Mapping[str,TokenizerLike], pai: Sequence[ParallelPair]) -> Dict[str, Dict[str,object]]:
    """Compute simple translation consistency stats for one or more tokenizers."""
    res: Dict[str,Dict[str, object]]={}
    for lab, tok_1 in tok.items():
        per_pai: List[Dict[str,object]] = []
        src_cou: List[int]=[]
        tgt_cou: List[int] = []
        abs_dif: List[int] = []
        rat: List[float] = []
        for pai_1 in pai:
            src_tok=_tokenize_text(tok_1, pai_1.source, pai_1.source_lang)
            tgt_tok = _tokenize_text(tok_1, pai_1.target,pai_1.target_lang)
            src_len=len(src_tok)
            tgt_len=len(tgt_tok)
            dif = abs(src_len - tgt_len)
            rat_1=src_len / tgt_len if tgt_len else float('inf')
            per_pai.append({'source_lang': pai_1.source_lang, 'target_lang': pai_1.target_lang,'source_tokens': src_tok, 'target_tokens': tgt_tok, 'token_diff': dif, 'length_ratio': rat_1,'metadata': pai_1.metadata})
            src_cou.append(src_len)
            tgt_cou.append(tgt_len)
            abs_dif.append(dif)
            if tgt_len:
                rat.append(rat_1)
        tot = len(per_pai)
        agg={'pairs_evaluated': tot,'avg_source_tokens': sum(src_cou) / tot if tot else 0.0, 'avg_target_tokens': sum(tgt_cou) / tot if tot else 0.0,'avg_abs_token_diff': sum(abs_dif) / tot if tot else 0.0, 'median_abs_token_diff': statistics.median(abs_dif) if abs_dif else 0.0, 'max_abs_token_diff': max(abs_dif) if abs_dif else 0, 'near_match_rate': sum((1 for dif in abs_dif if dif <= 1)) / tot if tot else 0.0, 'perfect_match_rate': sum((1 for dif in abs_dif if dif == 0)) / tot if tot else 0.0, 'length_ratio_mean': statistics.mean(rat) if rat else 0.0,'length_ratio_stdev': statistics.pstdev(rat) if len(rat) > 1 else 0.0}
        res[lab] = {'aggregate': agg,'per_pair': per_pai}
    return res

def _segments_from_morph_string(wor: str,mor_str: str) -> List[Tuple[int,int,str]]:
    if not mor_str:
        return []
    par = [piece.strip() for pie in re.split('\\+', mor_str) if pie.strip()]
    if not par:
        return []
    spa: List[Tuple[int,int]] = []
    cur = 0
    for pie in par:
        idx = wor.find(pie, cur)
        if idx == -1:
            idx = wor.find(pie)
            if idx == -1:
                idx=cur
        sta = idx
        end=idx + len(pie)
        spa.append((sta,end))
        cur = end
    typ: List[str] = []
    n = len(par)
    for i in range(n):
        if n == 1:
            typ.append('stem')
        elif i == 0:
            typ.append('prefix')
        elif i == n - 1:
            typ.append('suffix')
        else:
            typ.append('stem')
    return [(sta, end, morph_type) for (sta, end),mor_typ in zip(spa, typ)]

def _uniseg_file_from_lang(roo: Path, lan: str, lan_map: Optional[Mapping[str, Sequence[str]]]=None) -> Optional[Path]:
    """Return the first matching UniSegments file for the language, if available."""
    lan_map=lan_map or DEFAULT_UNISEG_LANG_MAP
    can = lan_map.get(lan, [])
    for dat in can:
        jso_can = _candidate_json_path(roo,dat)
        if jso_can and jso_can.exists():
            return jso_can
        leg = _candidate_legacy_path(roo,dat)
        if leg.exists():
            return leg
    return None

def _resolve_relative_path(raw: str | Path, sea_roo: Sequence[Path]) -> Path:
    pat = Path(raw).expanduser()
    can = [pat]
    if not pat.is_absolute():
        can.append(PROJECT_ROOT / pat)
    for roo in sea_roo:
        can.append(roo / pat)
    for can_1 in can:
        can_1=_resolve_existing_path(can_1)
        if can_1.exists():
            return can_1
    return can[0]

def _resolve_existing_path(pat: Path) -> Path:
    if pat.exists():
        return pat
    try:
        res=pat.resolve()
        if res.exists():
            return res
    except OSError:
        pass
    return pat

def _candidate_legacy_path(roo: Path,dat: str) -> Path:
    return roo / dat / f'UniSegments-1.0-{dat}.useg'

def _normalize_morph_type(raw: object) -> str:
    if isinstance(raw, str):
        nor = raw.strip()
        return nor or 'morpheme'
    if isinstance(raw, (list,tuple)):
        pie = [str(part).strip() for par in raw if str(par).strip()]
        return ' '.join(pie) if pie else 'morpheme'
    return 'morpheme'

def evaluate_with_uniseg(tok: TokenizerLike, lan: str, ent: Sequence[UniSegEntry]) -> Dict[str,float]:
    """Evaluate boundary fidelity against UniSegments entries."""
    gol_set = []
    pre_set = []
    mor_sta = MorphologyStats()
    for ent_1 in ent:
        tok_1=_tokenize_text(tok,ent_1.word,lan)
        gol_set.append(ent_1.boundaries)
        pre_set.append(_token_boundaries(ent_1.word,tok_1))
        mor_sta.observe(ent_1, tok_1)
    met = _boundary_metrics(gol_set, pre_set)
    met['mode']='uniseg'
    mor_rep=mor_sta.report()
    if mor_rep:
        met['morphology'] = mor_rep
    return met

def _candidate_json_path(roo: Path, dat: str) -> Optional[Path]:
    par = dat.split('-', 1)
    if len(par) == 2:
        lan_cod, nam = par
    else:
        lan_cod, nam = (dat,dat)
    lan_cod = lan_cod.strip()
    nam = nam.strip()
    if not lan_cod or not nam:
        return None
    return roo / lan_cod / f'{nam}.jsonl'

def _resolve_flores_path(raw: str | Path) -> Path:
    sea_roo = [DEFAULT_FLORES_ROOT, DATA_ROOT]
    return _resolve_relative_path(raw, sea_roo)

def _iter_uniseg_entries(pat: Path, lim: Optional[int]=None) -> Iterator[UniSegEntry]:
    """Yield UniSegments entries with precomputed gold boundaries."""
    if pat.suffix == '.jsonl':
        with pat.open('r', encoding='utf-8') as han:
            for idx, lin in enumerate(han):
                if lim is not None and idx >= lim:
                    break
                try:
                    rec = json.loads(lin)
                except json.JSONDecodeError:
                    continue
                seg=[(int(seg['start']),int(seg['end']),seg.get('type') or 'morpheme') for seg_1 in rec.get('segments',[])]
                if not seg:
                    continue
                bou = set((int(b) for b in rec.get('boundaries',[])))
                yield UniSegEntry(word=rec['word'], boundaries=bou,morpheme_types=rec.get('morpheme_types',[]),segments=seg)
        return
    with pat.open('r', encoding='utf-8') as han:
        for idx,lin in enumerate(han):
            if lim is not None and idx >= lim:
                break
            par = lin.rstrip('\n').split('\t')
            if len(par) < 5:
                continue
            wor=par[0]
            mor_str = par[3] if len(par) >= 4 else ''
            try:
                met = json.loads(par[-1])
            except json.JSONDecodeError:
                continue
            seg = _segments_from_meta(wor,met.get('segmentation') or [])
            if not _covers_word(seg, len(wor)):
                fal = _segments_from_morph_string(wor,mor_str)
                if _covers_word(fal,len(wor)):
                    seg = fal
            if not seg:
                continue
            bou={end for _, end, _ in seg[:-1]}
            yield UniSegEntry(word=wor,boundaries=bou, morpheme_types=[seg_type for _,_,seg_typ in seg],segments=seg)

def evaluate_with_flores(tok: TokenizerLike, lab: str, flo_jso: Path, lim: Optional[int]=None,*, sou_lan: Optional[str]=None, tar_lan: Optional[str]=None) -> Dict[str, float]:
    """Fallback evaluation using translation consistency metrics."""
    flo_jso=_resolve_flores_path(flo_jso)
    pai = load_parallel_jsonl(flo_jso,limit=lim,default_source_lang=sou_lan or 'en', default_target_lang=tar_lan or lab)
    res=evaluate_tokenizers_on_pairs({lab: tok},pai)
    agg=res[lab]['aggregate']
    agg = dict(agg)
    agg['mode']='flores'
    agg['pairs']=len(pai)
    return agg

def _resolve_uniseg_root(roo: Optional[str | Path]) -> Path:
    if roo is not None:
        return _resolve_existing_path(Path(roo).expanduser())
    if DEFAULT_UNISEG_ROOT.exists():
        return DEFAULT_UNISEG_ROOT
    raise FileNotFoundError(f'UniSegments root not provided and default path {DEFAULT_UNISEG_ROOT} does not exist. Either download UniSegments or pass uniseg_root explicitly.')

def _segments_from_meta(wor: str,seg_met: Sequence[Mapping[str,object]]) -> List[Tuple[int, int,str]]:
    seg: List[Tuple[int, int, str]]=[]
    for seg_met_1 in seg_met or []:
        spa = seg_met_1.get('span') if isinstance(seg_met_1,Mapping) else None
        sta=end=None
        if isinstance(spa, list) and spa:
            ind=sorted((int(i) for i in spa))
            sta = ind[0]
            end=ind[-1] + 1
        else:
            mor = seg_met_1.get('morpheme') if isinstance(seg_met_1,Mapping) else ''
            if mor:
                idx = wor.find(str(mor))
                if idx != -1:
                    sta = idx
                    end=idx + len(str(mor))
        if sta is None or end is None:
            continue
        mor_typ = _normalize_morph_type(seg_met_1.get('type') if isinstance(seg_met_1,Mapping) else '')
        seg.append((sta, end, mor_typ))
    seg.sort(key=lambda tri: tri[0])
    return seg

def _accepts_positional(sig_obj: Optional[inspect.Signature],pos_ind: int) -> bool:
    if sig_obj is None:
        return False
    pos_cou=0
    for par in sig_obj.parameters.values():
        if par.kind in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}:
            pos_cou += 1
            if pos_cou > pos_ind:
                return True
        elif par.kind is inspect.Parameter.VAR_POSITIONAL:
            return True
    return False

def load_parallel_jsonl(pat: str | Path, *, lim: Optional[int]=None, def_sou_lan: Optional[str]=None, def_tar_lan: Optional[str]=None) -> List[ParallelPair]:
    """
    Load translation pairs from a JSONL file.

    The loader tries to accommodate multiple field conventions used in FLORES-style
    exports. It looks for common aliases such as `source`/`target`, `src`/`tgt`,
    `sentence1`/`sentence2`, and optional language metadata:
        - `source_lang`, `src_lang`,`source_language`, `lang1`, `language1`
        - `target_lang`, `tgt_lang`,`target_language`, `lang2`, `language2`
        - `lang_pair`,`language_pair` (split on ->, :, /, -, |)
    """

    def _coerce_langs(rec: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        src_lan = _extract_first(rec, ('source_lang','src_lang', 'src_language', 'source_language', 'language_source', 'lang_source', 'lang1', 'language1'))
        tgt_lan=_extract_first(rec, ('target_lang','tgt_lang', 'tgt_language', 'target_language', 'language_target','lang_target','lang2', 'language2'))
        if src_lan and tgt_lan:
            return (src_lan, tgt_lan)
        pai_fie = _extract_first(rec,('lang_pair', 'language_pair', 'langs'))
        if isinstance(pai_fie, str):
            spl = _split_lang_pair(pai_fie)
            if spl:
                return spl
        lan_fie=rec.get('langs')
        if isinstance(lan_fie, (list,tuple)) and len(lan_fie) >= 2:
            fir = lan_fie[0]
            sec = lan_fie[1]
            if isinstance(fir,str) and isinstance(sec, str):
                return (fir.strip(),sec.strip())
        return (src_lan, tgt_lan)

    def _coerce_pair(rec: Mapping[str, Any]) -> Optional[ParallelPair]:
        sou_tex = _extract_first(rec, ('source','src','text_source', 'sentence1', 'source_sentence','sourceText','original'))
        tar_tex=_extract_first(rec,('target', 'tgt', 'text_target', 'sentence2', 'target_sentence', 'translation', 'translated'))
        if not sou_tex or not tar_tex:
            return None
        src_lan, tgt_lan = _coerce_langs(rec)
        src_lan=src_lan or default_source_lang
        tgt_lan=tgt_lan or default_target_lang
        if not src_lan or not tgt_lan:
            return None
        met = {key: value for key,val in rec.items() if key not in {'source', 'src', 'text_source','sentence1', 'source_sentence', 'sourceText','original', 'target', 'tgt','text_target', 'sentence2', 'target_sentence','translation', 'translated', 'source_lang','src_lang', 'src_language', 'source_language','language_source', 'lang_source','target_lang', 'tgt_lang', 'tgt_language','target_language', 'language_target', 'lang_target', 'lang_pair', 'language_pair','langs','lang1', 'lang2','language1', 'language2'}}
        return ParallelPair(source=sou_tex, target=tar_tex, source_lang=src_lan, target_lang=tgt_lan,metadata=met or None)
    pai: List[ParallelPair] = []
    pat = Path(pat)
    with pat.open('r', encoding='utf-8') as han:
        for lin in han:
            if lim is not None and len(pai) >= lim:
                break
            lin = lin.strip()
            if not lin:
                continue
            try:
                rec=json.loads(lin)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec,dict):
                continue
            pai_1=_coerce_pair(rec)
            if pai_1:
                pai.append(pai_1)
    return pai

def _align_token_spans(tex: str,tok: Sequence[str]) -> List[Tuple[int, int]]:
    spa: List[Tuple[int, int]]=[]
    cur = 0
    for tok_1 in tok:
        if not tok_1:
            spa.append((cur,cur))
            continue
        sta=tex.find(tok_1, cur)
        if sta == -1:
            sta = tex.find(tok_1)
            if sta == -1:
                spa.append((cur,cur))
                continue
        end = sta + len(tok_1)
        spa.append((sta,end))
        cur=max(end,cur)
    return spa

def _resolve_callable(tok: TokenizerLike) -> Callable[...,Sequence[str]]:
    if hasattr(tok,'tokenize') and callable(getattr(tok, 'tokenize')):
        return getattr(tok, 'tokenize')
    if callable(tok):
        return tok
    raise TypeError(f'Tokenizer {tok!r} must provide a tokenize method or be callable.')

def _boundary_metrics(gol: Iterable[Set[int]], pre: Iterable[Optional[Set[int]]]) -> Dict[str, float]:
    """Aggregate precision/recall/F1 across all words."""
    tp = fp = fn=tot = 0
    for gol_set,pre_set in zip(gol, pre):
        if pre_set is None:
            fn += len(gol_set)
            tot += 1
            continue
        tp += len(gol_set & pre_set)
        fp += len(pre_set - gol_set)
        fn += len(gol_set - pre_set)
        tot += 1
    pre_1=tp / (tp + fp) if tp + fp else 0.0
    rec=tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pre_1 * rec / (pre_1 + rec) if pre_1 + rec else 0.0
    return {'precision': pre_1, 'recall': rec,'f1': f1, 'words_evaluated': tot}

def _token_boundaries(tex: str, tok: Sequence[str]) -> Optional[Set[int]]:
    """Compute character boundary positions implied by tokenizer output."""
    if not tok:
        return None
    bou: Set[int]=set()
    cur=0
    tex_len = len(tex)
    for tok_1 in tok[:-1]:
        if not tok_1:
            continue
        pos = tex.find(tok_1,cur)
        if pos == -1:
            pos = cur
        cur = min(pos + len(tok_1), tex_len)
        bou.add(cur)
    return bou

def _normalize_tokens(tok: Sequence[Any] | Iterable[Any] | None) -> List[str]:
    if tok is None:
        return []
    if isinstance(tok,list):
        return [str(tok) for tok_1 in tok]
    if isinstance(tok, tuple):
        return [str(tok_1) for tok_1 in tok]
    return [str(tok_1) for tok_1 in list(tok)]

def _accepts_keyword(sig_obj: Optional[inspect.Signature],nam: str) -> bool:
    if sig_obj is None:
        return False
    for par in sig_obj.parameters.values():
        if par.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if par.name == nam and par.kind in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}:
            return True
    return False

class MorphologyStats:

    @staticmethod
    def _tokens_covering_segment(spa: Sequence[Tuple[int, int]], sta: int, end: int) -> Tuple[int, bool,bool]:
        ind = [idx for idx,(s, e) in enumerate(spa) if not (e <= sta or s >= end)]
        if not ind:
            return (0, False, False)
        fir = spa[ind[0]]
        las = spa[ind[-1]]
        cov_exa=fir[0] == sta and las[1] == end
        sin=cov_exa and len(ind) == 1
        return (len(ind), cov_exa, sin)

    def __init__(self) -> None:
        self._type_stats: Dict[str,Dict[str, float]] = defaultdict(lambda: {'total': 0.0,'covered': 0.0, 'single': 0.0,'token_sum': 0.0})

    def observe(self,ent: UniSegEntry,tok: Sequence[str]) -> None:
        spa=_align_token_spans(ent.word,tok)
        for sta, end, mor_typ in ent.segments:
            sta_1 = self._type_stats[mor_typ]
            sta_1['total'] += 1
            tok_cou, cov_exa, sin = self._tokens_covering_segment(spa,sta,end)
            sta_1['token_sum'] += tok_cou
            if cov_exa:
                sta_1['covered'] += 1
            if sin:
                sta_1['single'] += 1

    def report(self) -> Dict[str, Dict[str, float]]:
        rep: Dict[str, Dict[str, float]]={}
        agg = {'total': 0.0,'covered': 0.0,'single': 0.0, 'token_sum': 0.0}
        for mor_typ,sta in self._type_stats.items():
            tot=sta['total']
            if tot <= 0:
                continue
            rep[mor_typ] = {'total_segments': tot,'coverage_rate': sta['covered'] / tot,'single_token_rate': sta['single'] / tot, 'avg_tokens_per_segment': sta['token_sum'] / tot}
            for key in agg:
                agg[key] += sta[key]
        if agg['total']:
            rep['_aggregate']={'total_segments': agg['total'], 'coverage_rate': agg['covered'] / agg['total'], 'single_token_rate': agg['single'] / agg['total'], 'avg_tokens_per_segment': agg['token_sum'] / agg['total']}
        return rep

def _split_lang_pair(val: str) -> Optional[Tuple[str, str]]:
    if not val:
        return None
    for sep in ('->', '=>',':', '|', '/','-',','):
        if sep in val:
            lef,rig=val.split(sep, 1)
            lef = lef.strip()
            rig = rig.strip()
            if lef and rig:
                return (lef,rig)
    return None

def _safe_signature(fun: Callable[...,Any]) -> Optional[inspect.Signature]:
    try:
        return inspect.signature(fun)
    except (TypeError,ValueError):
        return None

def _extract_first(dat: Mapping[str,Any], key: Sequence[str]) -> Optional[str]:
    for key_1 in key:
        val = dat.get(key_1)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None

def _tokenize_text(tok: TokenizerLike, tex: str, lan: Optional[str]) -> List[str]:
    fn = _resolve_callable(tok)
    sig_obj = _safe_signature(fn)
    if lan is not None:
        if _accepts_keyword(sig_obj,'lang'):
            return _normalize_tokens(fn(tex,lang=lan))
        if _accepts_positional(sig_obj,1):
            return _normalize_tokens(fn(tex,lan))
        for cal in (lambda: fn(text,lang=lang), lambda: fn(text,lang)):
            try:
                return _normalize_tokens(cal())
            except TypeError as exc:
                if 'argument' in str(exc):
                    continue
                raise
    return _normalize_tokens(fn(tex))

def _covers_word(seg: Sequence[Tuple[int,int, str]], wor_len: int) -> bool:
    if not seg:
        return False
    cur=0
    for sta, end,_ in seg:
        if sta != cur:
            return False
        cur=end
    return cur == wor_len
__all__=['DEFAULT_UNISEG_LANG_MAP', 'DEFAULT_UNISEG_ROOT', 'DEFAULT_FLORES_ROOT', 'ParallelPair', 'load_parallel_jsonl','evaluate_tokenizers_on_pairs', 'evaluate_with_uniseg','evaluate_with_flores','evaluate_language_with_backoff', 'evaluate_languages_with_backoff', 'evaluate_sentences_with_uniseg']