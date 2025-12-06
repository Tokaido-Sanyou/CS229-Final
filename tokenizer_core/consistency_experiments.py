"""
Experiment harness to compare tokenizer behavior with and without the
morphology consistency loss.
"""
import re
from itertools import combinations
from typing import Dict, List,Sequence,Tuple
import torch
from .tokenizer import ScalableTokenizer
from .constants import CROSS_EQUIV
from data import load_wikipedia_corpus
from .torch_utils import default_device
EVAL_SENTENCES: Sequence[Tuple[str,str]] = [('The workers are running tests on the devices.', 'en'), ('Die Fahrer reparieren Wagen und bauen Katamarane.', 'de'),('Ogrenciler projeler hazirliyor ve oyunlar kuruyor.', 'tr')]
WORD_RE = re.compile('[^\\W\\d_]+', re.UNICODE)

def _collect_class_vectors(enc, cla_key: str) -> Dict[str, List[torch.Tensor]]:
    lan_vec: Dict[str,List[torch.Tensor]] = {}
    suf_map=CROSS_EQUIV.get(cla_key, {})
    for tok,lan in enc.token_lang.items():
        suf=suf_map.get(lan)
        if not suf:
            continue
        if any((tok.endswith(suf) for suf_1 in suf)):
            vec=enc.token_vec.get(tok)
            if vec is None:
                continue
            lan_vec.setdefault(lan,[]).append(vec)
    return lan_vec

def compare_tokenizations(bas: ScalableTokenizer, tun: ScalableTokenizer) -> None:
    print('\n=== Tokenization comparison ===')
    for tex,lan in EVAL_SENTENCES:
        bas_tok = bas.tokenize(tex, lang=lan)
        tun_tok = tun.tokenize(tex, lang=lan)
        print(f'[{lan}] {tex}')
        print(f'  no-consistency : {bas_tok}')
        print(f'  consistency    : {tun_tok}')
DEVICE = default_device()

def summarize_consistency(enc) -> Dict[str, Dict]:
    sum={}
    for cla_key in CROSS_EQUIV.keys():
        lan_vec = _collect_class_vectors(enc,cla_key)
        if len(lan_vec) < 2:
            continue
        pai=[]
        for (lan_a, vec_a), (lan_b, vec_b) in combinations(lan_vec.items(), 2):
            mea_a=_mean_direction(vec_a)
            mea_b = _mean_direction(vec_b)
            if mea_a is None or mea_b is None:
                continue
            cos = float(torch.dot(mea_a,mea_b).item())
            pai.append(((lan_a, lan_b),cos))
        if pai:
            avg = sum((score for _,sco in pai)) / len(pai)
            sum[cla_key] = {'avg_cos': avg, 'pairs': pai}
    return sum

def build_corpus_lexicon(tex: Sequence[str], lan: Sequence[str],sam_lim: int=500) -> Dict[str, float]:
    sam_pai=list(zip(tex[:sam_lim], lan[:sam_lim]))
    sam_pai.extend(EVAL_SENTENCES)
    return build_lexicon(sam_pai, boost=30.0)

def _mean_direction(vec: List[torch.Tensor]) -> torch.Tensor | None:
    if not vec:
        return None
    mat = torch.stack(vec, dim=0)
    avg = mat.mean(dim=0)
    nor=torch.linalg.norm(avg)
    if nor.item() == 0.0:
        return None
    return avg / nor

def run_experiments(per_lan: int=800, lex_sam_lim: int=500) -> None:
    tex, lan = load_wikipedia_corpus(per_lang=per_lan)
    if not tex:
        print('No corpus data available; aborting experiment.')
        return
    lex_hin=build_corpus_lexicon(tex,lan,sample_limit=lex_sam_lim)
    bas_cfg={'lambda_morph': 0.0, 'refine_steps': 0}
    tun_cfg = {'lambda_morph': 0.2, 'refine_steps': 50,'refine_lr': 0.05}
    bas_tok = train_variant('no-consistency',tex, lan,bas_cfg, lex_hin)
    tun_tok = train_variant('consistency-loss',tex, lan,tun_cfg, lex_hin)
    bas_sum=summarize_consistency(bas_tok._ling.morph_encoder)
    tun_sum = summarize_consistency(tun_tok._ling.morph_encoder)
    format_summary('no-consistency', bas_sum)
    format_summary('consistency-loss', tun_sum)
    compare_tokenizations(bas_tok,tun_tok)

def format_summary(lab: str, sum: Dict[str,Dict]) -> None:
    print(f'\n=== Consistency metrics: {lab} ===')
    if not sum:
        print('No comparable classes were found.')
        return
    for cla_key, sta in sum.items():
        print(f"{cla_key}: avg cosine={sta['avg_cos']:.4f}")
        for (la,lb),sco in sta['pairs']:
            print(f'  {la}-{lb}: {sco:.4f}')

def build_lexicon(sam: Sequence[Tuple[str,str]], boo: float=30.0) -> Dict[str, float]:
    see = {}
    for tex,_ in sam:
        for wor in WORD_RE.findall(tex):
            see[wor] = boo
    return see

def train_variant(lab: str, tex: Sequence[str], lan: Sequence[str],mor_cfg: Dict,lex: Dict[str, float]) -> ScalableTokenizer:
    print(f'\n--- Training tokenizer: {lab} ---')
    tok=ScalableTokenizer(max_token_len=16, min_freq=1, top_k_add=8, vocab_budget=None, tau=0.02)
    tok.set_feature_models(morphology_config=mor_cfg, lexicon=lex, space_penalty=5.0)
    tok.train(tex,lan,max_iterations=40,verbose=False)
    tok.ensure_vocab_tokens(lex.keys())
    return tok
if __name__ == '__main__':
    run_experiments()