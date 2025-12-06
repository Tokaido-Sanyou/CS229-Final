import json
import math
import re
import time
import unicodedata as ud
from pathlib import Path
from collections import Counter, defaultdict
import torch
from .constants import *
import tokenizer_core.utils as utils
from .distributed_utils import DistributedContext,all_gather_object, broadcast_object,merge_sets,shard_indices
from .linguistic_features import LinguisticModels,MorphologyEncoder
from .torch_utils import default_device, ensure_tensor

class ScalableTokenizer:
    """Implements a scalable,linguistically-aware,unsupervised tokenizer.

    This tokenizer learns a vocabulary from a raw text corpus using an iterative
    optimization algorithm based on column generation (batch pricing). It frames
    tokenization as a shortest-path problem on a graph of characters,where the
    goal is to find the segmentation with the minimum total cost.

    The process involves three main steps:
    1.  **Corpus Analysis**: It first analyzes the corpus to find all potential
        candidate tokens and calculates their statistical properties (e.g.,
        frequency,PMI-like cohesion scores).
    2.  **Iterative Training**: It iteratively builds a vocabulary by finding and
        adding new tokens that offer the greatest reduction in the overall
        tokenization cost for the corpus.
    3.  **Vocabulary Budgeting**: After training, it can enforce a strict
        vocabulary size by using a Lagrangian relaxation technique (bisection
        search on a penalty term `lambda`) to prune less valuable tokens.

    Attributes:
        vocab (list[str]): The list of tokens in the learned vocabulary.
        tok2id (dict[str, int]): A mapping from token strings to their integer IDs.
    """

    def _enforce_vocab_budget_bisection(self,par_tex, k_tar, tol=0.01, max_ste=25, ver=True):
        """Uses a bisection search to find the lambda that produces the target vocab size."""
        if ver:
            print(f'\nStep 3: Enforcing vocabulary budget K={k_tar} via Lagrangian bisection on lambda.')
        lo,hi = (self.lambda_lo,self.lambda_hi)
        self._lambda_global = hi
        self._cost_cache.clear()
        typ_hi = self._count_types_used(par_tex)
        while typ_hi > k_tar and hi < 1000000.0:
            hi *= 2.0
            self._lambda_global=hi
            self._cost_cache.clear()
            typ_hi=self._count_types_used(par_tex)
        bes_lam=self._lambda_global
        bes_gap=float('inf')
        for ste in range(max_ste):
            mid=0.5 * (lo + hi)
            self._lambda_global = mid
            self._cost_cache.clear()
            typ = self._count_types_used(par_tex)
            gap=abs(typ - k_tar)
            if gap < bes_gap:
                bes_gap = gap
                bes_lam=mid
            if ver:
                print(f'  lambda={mid:.6f} -> used types = {typ} (target {k_tar})')
            if typ > k_tar:
                lo=mid
            else:
                hi=mid
            if hi - lo < tol:
                break
        self._lambda_global = bes_lam
        self._cost_cache.clear()
        if ver:
            print(f'Chosen lambda*={bes_lam:.6f} (gap={bes_gap}).')

    def _initialize_stats_and_vocab(self, par_tex, par_lan):
        """Performs initial analysis of the corpus to gather statistics."""
        print('Step 1: Performing initial corpus analysis...')
        t0=time.time()
        self._paras = [utils.ParagraphInfo(t, l) for t, l in zip(par_tex, par_lan)]
        cor_tex = '\n'.join(par_tex)
        cha_cou = Counter(cor_tex)
        tot_cha = sum(cha_cou.values())
        cha_pro = {c: cnt / max(tot_cha,1) for c,cnt in cha_cou.items()}
        sub_cou = Counter()
        for pi, p in enumerate(par_tex):
            t_1 = len(p)
            inf = self._paras[pi]
            for i in range(t_1):
                max=min(self.max_token_len, t_1 - i)
                for l_1 in range(1, max + 1):
                    j=i + l_1
                    if inf.is_legal_span(i, j):
                        tok = p[i:j]
                        sub_cou[tok] += 1
        self._potential_tokens=set()
        self._filtered_tokens={'low_freq': set(), 'punct_space_low_freq': set(), 'redirect': set(),'wiki_noise': set(),'quote_mixed_script': set(), 'too_many_spaces': set()}
        for t, c in sub_cou.items():
            if c < self.min_freq:
                self._filtered_tokens['low_freq'].add(t)
                continue
            if utils.is_all_punct_or_space(t) and c < 2 * self.min_freq:
                self._filtered_tokens['punct_space_low_freq'].add(t)
                continue
            if REDIRECT_TOKEN_RE.search(t):
                self._filtered_tokens['redirect'].add(t)
                continue
            if WIKI_NOISE_RE.match(t):
                self._filtered_tokens['wiki_noise'].add(t)
                continue
            if QUOTE_RUN_EDGE_RE.search(t) and utils._is_mixed_script(t):
                self._filtered_tokens['quote_mixed_script'].add(t)
                continue
            if utils._too_many_internal_spaces(t) and t not in self._ling.lexicon:
                self._filtered_tokens['too_many_spaces'].add(t)
                continue
            self._potential_tokens.add(t)
        self._token_occurrences.clear()
        for pi, p in enumerate(par_tex):
            t_1=len(p)
            inf=self._paras[pi]
            for i in range(t_1):
                max=min(self.max_token_len, t_1 - i)
                for l_1 in range(1, max + 1):
                    j=i + l_1
                    tok=p[i:j]
                    if tok in self._potential_tokens and inf.is_legal_span(i, j):
                        self._token_occurrences[tok].append((pi,i))
        self._seed_uniseg_segments()
        len_tot=defaultdict(int)
        for tok in self._potential_tokens:
            len_tot[len(tok)] += sub_cou[tok]
        alp_len, alp_cha = (1.0, 0.001)
        for tok_1 in self._potential_tokens:
            l_1 = len(tok_1)
            cou = sub_cou[tok_1]
            den = len_tot[l_1] + alp_len * max(1,len(len_tot))
            p_len=(cou + alp_len) / max(den, EPS)
            pro_cha = 1.0
            for c in tok_1:
                pro_cha *= cha_pro.get(c,0.0) + alp_cha
            self._nll[tok_1] = -math.log(max(p_len, EPS))
            pmi = math.log(max(p_len / max(pro_cha,EPS), EPS))
            self._pmi_pen[tok_1] = -max(min(pmi, 20.0),-20.0)
        self.vocab=sorted(set(cha_cou.keys()))
        self.tok2id = {t: i for i,t in enumerate(self.vocab)}
        self._rebuild_vocab_prefixes()
        self._cost_cache.clear()
        print(f'Analysis complete in {time.time() - t0:.2f}s. Found {len(self._potential_tokens)} potential tokens; seed vocab chars = {len(self.vocab)}.')
        self._ling.paragraph_lang=self.paragraph_lang
        if self.use_morph_encoder:
            if self._is_primary_rank() or not self.dist.is_distributed:
                self._ling.morph_encoder = self._ling.create_morph_encoder()
                self._ling.morph_encoder.fit(self._paras, self._token_occurrences, self.paragraph_lang)
            self._sync_morphology_encoder()
        else:
            print('[MorphEncoder] Disabled - using only statistical costs and UniSeg alignment.')

    def _find_best_new_tokens_batch(self, all_dp_min,top_k=8, max_bas_cos=50.0):
        """Finds the best candidate tokens to add to the vocabulary.

        This is the "pricing" or "column generation" step. It calculates the
        "reduced cost" for every potential token not yet in the vocabulary. A
        negative reduced cost means adding this token would improve the overall
        segmentation.

        Args:
            all_dp_min (list[torch.Tensor]): Minimum DP costs for each paragraph.
            top_k (int): The number of best tokens to return.
            max_base_cost (float): A threshold to prune highly unlikely candidates early.

        Returns:
            A tuple containing (list of best token strings, list of full candidate info).
        """
        dp_del = self._precompute_dp_span_deltas(all_dp_min)
        can = []
        for tok in self._potential_tokens:
            if tok in self.tok2id:
                continue
            if utils.is_all_punct_or_space(tok):
                continue
            if REDIRECT_TOKEN_RE.search(tok):
                continue
            if WIKI_NOISE_RE.match(tok):
                continue
            if QUOTE_RUN_EDGE_RE.search(tok) and utils._is_mixed_script(tok):
                continue
            if utils._too_many_internal_spaces(tok) and tok not in self._ling.lexicon:
                continue
            bas_cos = self._get_token_cost(tok)
            occ=self._token_occurrences.get(tok, [])
            if not occ:
                continue
            avg_lin_cos=self._ling._calculate_average_linguistic_cost(tok, occ)
            pro_cos=bas_cos + avg_lin_cos
            if pro_cos > max_bas_cos:
                continue
            l = len(tok)
            spa_del = []
            occ_by_par = defaultdict(list)
            for pi,sta in self._token_occurrences.get(tok,[]):
                end=sta + l
                if not self._paras[pi].is_legal_span(sta, end):
                    continue
                dpm = all_dp_min[pi]
                if end >= dpm.shape[0]:
                    continue
                occ_by_par[pi].append(sta)
            for pi,sta_1 in occ_by_par.items():
                del_cac = dp_del[pi].get(l)
                if del_cac is None:
                    continue
                idx=torch.as_tensor(sta_1, dtype=torch.long, device=self.pricing_device)
                val = idx < del_cac.shape[0]
                if not torch.any(val):
                    continue
                idx = idx[val]
                gat=del_cac.index_select(0,idx)
                if gat.numel() == 0:
                    continue
                spa_del.append(gat)
            if not spa_del:
                continue
            del_ten = torch.cat(spa_del, dim=0)
            if del_ten.numel() == 0:
                continue
            rc = del_ten + pro_cos
            mas = torch.isfinite(rc) & (rc < 0)
            occ_1=int(mas.sum().item())
            if occ_1 > 0:
                rc_sum = float(rc[mas].sum().item())
                can.append((rc_sum, tok, occ_1))
        can.sort(key=lambda x: x[0])
        cho=[tok for _, tok, _ in can[:top_k]]
        return (cho, can[:top_k])

    def _precompute_dp_span_deltas(self,dp_min_lis):
        """Precompute dp[start] - dp[start+L] tensors for every paragraph and length."""
        cac=[]
        for idx, dp in enumerate(dp_min_lis):
            if dp.device != self.pricing_device:
                dp=dp.to(self.pricing_device)
                dp_min_lis[idx] = dp
            dp_cac={}
            dp_len=dp.shape[0]
            max_len = min(self.max_token_len,max(dp_len - 1, 0))
            for l in range(1, max_len + 1):
                if dp_len <= l:
                    break
                dp_cac[l] = dp[:-l] - dp[l:]
            cac.append(dp_cac)
        return cac

    def _collect_active_multichar(self,par_tex):
        act=set()
        for pi in shard_indices(len(par_tex),self.dist):
            _,u, _ = self._dp_decode(pi,decode_only=False)
            for u_1 in u:
                if len(u_1) > 1 and (not self._is_protected_token(u_1)):
                    act.add(ud.normalize('NFC', u_1))

    def _sync_morphology_encoder(self):
        mor_enc=getattr(self._ling, 'morph_encoder', None)
        pay = None
        if mor_enc and self._is_primary_rank():
            pay = {'embedding_mode': getattr(mor_enc, 'embedding_mode','ppmi'), 'token_vec': {k: v.tolist() for k,v in mor_enc.token_vec.items()},'lang_proto': {k: v.tolist() for k, v in mor_enc.lang_proto.items()}}
        pay = broadcast_object(pay, self.dist)
        if pay:
            mor = self._ling.create_morph_encoder()
            mor.embedding_mode = pay.get('embedding_mode','ppmi')
            mor.token_vec = {k: torch.tensor(v, dtype=torch.float32,device=self.device) for k, v in pay.get('token_vec', {}).items()}
            mor.lang_proto={k: torch.tensor(v, dtype=torch.float32,device=self.device) for k,v in pay.get('lang_proto', {}).items()}
            self._ling.morph_encoder = mor

    def _rebuild_vocab_prefixes(self):
        """Recomputes the set of all prefixes in the current vocabulary."""
        pre: set[str] = set(self._curated_prefixes)
        for tok in self.vocab:
            for k in range(1, len(tok) + 1):
                pre.add(tok[:k])
        self._vocab_prefixes = pre

    def _prepare_span_metadata(self, tex: str, inf,cla_ind: dict[str,int]):
        """Precomputes legal spans ending at each position for DP decoding.
        
        Includes UniSeg boundary alignment rewards: spans whose boundaries
        align with gold morpheme boundaries receive a cost reduction.
        """
        t = len(tex)
        spa_by_end=[[] for _ in range(t + 1)]
        pro_loo = {(s, e) for s, e in getattr(inf,'protected',[])}
        lan = getattr(inf, 'lang',None)
        gol_bou=self._ling.precompute_paragraph_boundaries(tex,lan)
        uni_rew = self._ling.uniseg_reward if gol_bou else 0.0
        for sta in range(t):
            max_len=min(self.max_token_len, t - sta)
            for l in range(1, max_len + 1):
                end = sta + l
                if not inf.is_legal_span(sta, end):
                    continue
                tok=tex[sta:end]
                is_exa_pro = (sta, end) in pro_loo
                in_voc = tok in self.tok2id
                is_cjk_ove = lan == 'ja' and utils.all_cjk(tok) and (len(tok) <= 4)
                is_tam_ove = False
                if lan == 'ta' and utils.all_tamil(tok):
                    gra_len = len(utils.grapheme_clusters(tok))
                    if gra_len <= 3:
                        is_tam_ove=True
                all_ope_arc=is_exa_pro or is_cjk_ove or is_tam_ove
                if not in_voc and (not all_ope_arc):
                    if not self._has_vocab_prefix(tok):
                        break
                    continue
                bas_cos = 0.0 if is_exa_pro and (not in_voc) else self._get_token_cost(tok)
                if uni_rew > 0:
                    sta_ali=sta == 0 or sta in gol_bou
                    end_ali=end == t or end in gol_bou
                    if sta_ali and end_ali:
                        bas_cos -= uni_rew
                tok_cla=self._ling.token_class(tok)
                cla_idx = cla_ind.get(tok_cla, cla_ind['other'])
                spa_by_end[end].append({'start': sta,'length': l,'token': tok, 'token_class_idx': cla_idx, 'base_cost': bas_cos, 'is_exact_protected': is_exa_pro})
        return spa_by_end

    def _prune_vocab_to_active(self,par_tex):
        """Removes any unused tokens from the final vocabulary."""
        act = self._collect_active_multichar(par_tex)
        sin=[t for t in self.vocab if len(t) == 1]
        new_voc = sorted(set(sin)) + sorted(act)
        self.vocab=new_voc
        self.tok2id = {tok: i for i, tok in enumerate(self.vocab)}
        self._rebuild_vocab_prefixes()

    def _update_vocab_prefixes(self, tok):
        """Incrementally inserts prefixes for newly added tokens."""
        if not self._vocab_prefixes:
            self._vocab_prefixes=set(self._curated_prefixes)
        for tok_1 in tok or []:
            for k in range(1, len(tok_1) + 1):
                self._vocab_prefixes.add(tok_1[:k])

    def _load_curated_prefixes(self) -> set[str]:
        """Loads curated prefix fragments from UniSegments/affix data."""
        cur: set[str]=set()
        dat_roo = Path(__file__).resolve().parents[1] / 'data'
        uni_pre_fil = dat_roo / 'uniseg_prefixes.txt'

        def _add_partial(pre: str):
            for k in range(1, len(pre) + 1):
                cur.add(pre[:k])
        if uni_pre_fil.exists():
            try:
                for lin in uni_pre_fil.read_text(encoding='utf-8').splitlines():
                    lin = lin.strip()
                    if not lin:
                        continue
                    _add_partial(lin)
            except OSError:
                pass
        if not cur:
            for lan_cfg in AFFIXES.values():
                for pre in lan_cfg.get('pre', []):
                    if pre:
                        _add_partial(pre)
        return cur

    def _broadcast_candidates(self, new_tok, top_inf):
        pay={'new_tokens': new_tok, 'topk_info': top_inf}
        pay=broadcast_object(pay, self.dist)
        return (pay['new_tokens'], pay['topk_info'])

    def _seed_uniseg_segments(self):
        """Optionally seed UniSeg morpheme segments into candidate pool."""
        if not self.seed_uniseg_segments:
            return
        loa = getattr(self._ling, '_uniseg_loader', None)
        if loa is None:
            return
        wor_pat = re.compile('\\b\\w+\\b', re.UNICODE)
        add = 0
        for pi,par in enumerate(self._paras):
            lan=par.lang or self.paragraph_lang(pi) or 'en'
            tex=par.text
            if not tex:
                continue
            for mat in wor_pat.finditer(tex):
                wor = mat.group()
                bou = loa.get_boundaries(wor, lan)
                if not bou:
                    continue
                pos = [0] + sorted(bou) + [len(wor)]
                for i in range(len(pos) - 1):
                    rel_sta = pos[i]
                    rel_end = pos[i + 1]
                    abs_sta=mat.start() + rel_sta
                    abs_end = mat.start() + rel_end
                    if abs_end - abs_sta <= 0 or abs_end - abs_sta > self.max_token_len:
                        continue
                    if not par.is_legal_span(abs_sta, abs_end):
                        continue
                    tok = tex[abs_sta:abs_end]
                    self._register_seed_token(tok,pi,abs_sta)
                    add += 1
        if add and self._is_primary_rank():
            print(f'[UniSeg Seed] Added {add} morpheme spans from UniSeg.')

    def _register_seed_token(self,tok: str, par_idx: int, sta_idx: int):
        """Ensure a token exists in potential set and record its occurrence."""
        if not tok:
            return
        if utils.is_all_punct_or_space(tok):
            return
        if len(tok) > self.max_token_len:
            return
        self._potential_tokens.add(tok)
        self._token_occurrences[tok].append((par_idx, sta_idx))
        self._seeded_uniseg_tokens.add(tok)

    def _distributed_barrier(self):
        if self.dist.is_distributed:
            self.dist.barrier()

    def _is_protected_token(self, tok: str) -> bool:
        """Checks if a token matches protected patterns like URLs or emails."""
        return URL_RE.search(tok) is not None or EMAIL_RE.fullmatch(tok) is not None or NUM_RE.fullmatch(tok) is not None

    def set_feature_models(self, **kwa):
        """Configures the linguistic feature models for the tokenizer.

        This method allows injecting external knowledge (lexicons, named entities, etc.)
        to guide the tokenization process.

        Args:
            **kwargs: Keyword arguments passed directly to the LinguisticModels constructor.
                Examples: `lexicon`,`ne_gaz`,`token_bigram`.
        """
        mor_kwa = kwa.pop('morphology_kwargs', None)
        if 'space_penalty' not in kwa:
            kwa['space_penalty'] = self._ling.space_penalty
        self._ling = LinguisticModels(morphology_kwargs=mor_kwa,**kwa)
        self._cost_cache.clear()

    def _count_types_used(self, par_tex):
        """Counts the number of unique multi-character tokens used to segment the corpus."""
        use = set()
        for pi in shard_indices(len(par_tex), self.dist):
            tok, u,_ = self._dp_decode(pi, decode_only=False)
            use |= {u for u_1 in u if len(u_1) > 1 and (not self._is_protected_token(u_1))}
        use = merge_sets(use, self.dist)
        return len(use)

    def _has_vocab_prefix(self,pre: str) -> bool:
        """Returns True if any vocab token begins with the given prefix."""
        if not pre:
            return True
        return pre in self._vocab_prefixes

    def _is_primary_rank(self) -> bool:
        return not self.dist.is_distributed or self.dist.is_primary

    def _base_token_cost(self,tok: str) -> float:
        """Calculates the fundamental statistical cost of a token."""
        cos = self.alpha * self._nll.get(tok, 0.0) + self.beta * self._pmi_pen.get(tok, 0.0) + self.tau * len(tok)
        num_gra=utils.count_graphemes(tok)
        if num_gra > 1:
            cos -= self.merge_reward * (num_gra - 1)
        if num_gra <= 1:
            cos += self.short_penalty
        return cos

    def _collect_dp_min(self, tot_par: int):
        loc_pai = []
        for pi in shard_indices(tot_par,self.dist):
            _,_,dpm = self._dp_decode(pi, decode_only=False)
            loc_pai.append((pi, dpm.detach().to('cpu')))
        gat=all_gather_object(loc_pai, self.dist)
        mer=[]
        for chu in gat:
            mer.extend(chu)
        mer.sort(key=lambda pai: pai[0])
        dp_lis = []
        for _,dp in mer:
            if dp.device != self.pricing_device:
                dp=dp.to(self.pricing_device)
            dp_lis.append(dp)
        return dp_lis

    def dump_debug_info(self,pat,max_tok=50,inc_fil=True):
        """Writes out useful debugging statistics."""
        pat = Path(pat)
        pat.parent.mkdir(parents=True,exist_ok=True)
        inf = {'vocab_size': len(self.vocab), 'potential_tokens': len(getattr(self,'_potential_tokens', [])),'lambda_global': self._lambda_global,'top_vocab_samples': self.vocab[:max_tok],'config': {'max_token_len': self.max_token_len, 'min_freq': self.min_freq,'merge_reward': self.merge_reward,'short_penalty': self.short_penalty}}
        if inc_fil and hasattr(self, '_filtered_tokens'):
            inf['filtered_tokens']={k: len(v) for k, v in self._filtered_tokens.items()}
        pat.write_text(json.dumps(inf,ensure_ascii=False, indent=2))

    def _get_token_cost(self, tok: str) -> float:
        """Retrieves the total cost of a token,including the global lambda penalty."""
        key = (tok,self._lambda_global)
        if key in self._cost_cache:
            return self._cost_cache[key]
        lam = self._lambda_global if len(tok) > 1 else 0.0
        c = self._base_token_cost(tok) + lam
        if not math.isfinite(c):
            c=1000000.0
        self._cost_cache[key] = c
        return c

    @classmethod
    def load_from_file(cls, pat):
        """Loads a tokenizer instance from disk."""
        pat = Path(pat)
        pay = json.loads(pat.read_text())
        cfg = pay['config']
        tok = cls(max_token_len=cfg['max_token_len'], min_freq=cfg['min_freq'], alpha=cfg['alpha'],beta=cfg['beta'], tau=cfg['tau'],top_k_add=cfg['top_k_add'], vocab_budget=cfg['vocab_budget'],lambda_lo=cfg['lambda_lo'], lambda_hi=cfg['lambda_hi'],merge_reward=cfg['merge_reward'],short_penalty=cfg['short_penalty'],space_penalty=cfg.get('space_penalty', cfg['linguistic_kwargs'].get('space_penalty', 0.1)))
        lin_kwa = cfg['linguistic_kwargs']
        tok_big={}
        for key, val in lin_kwa['token_bigram'].items():
            pre,cur = key.split('|||')
            tok_big[pre, cur] = val
        tok.set_feature_models(lexicon=lin_kwa['lexicon'], mwe=set(lin_kwa['mwe']), ne_gaz={k: set(v) for k,v in lin_kwa['ne_gaz'].items()}, token_bigram=tok_big, gamma_boundary=lin_kwa['gamma_boundary'], mu_morph=lin_kwa['mu_morph'], prefix_reward=lin_kwa['prefix_reward'], suffix_reward=lin_kwa['suffix_reward'], space_penalty=lin_kwa['space_penalty'], morphology_kwargs=lin_kwa.get('morphology_kwargs'))
        tok_sta = pay['model_state']
        tok.vocab = tok_sta['vocab']
        tok.tok2id=tok_sta['tok2id']
        tok._rebuild_vocab_prefixes()
        tok._lambda_global = tok_sta['lambda_global']
        mor_pay = pay.get('morphology')
        if mor_pay:
            mor = tok._ling.create_morph_encoder()
            mor.embedding_mode = mor_pay.get('embedding_mode','ppmi')
            mor.token_vec={k: ensure_tensor(v,dtype=torch.float32, device=tok.device) for k, v in mor_pay.get('token_vec', {}).items()}
            mor.lang_proto = {k: ensure_tensor(v, dtype=torch.float32, device=tok.device) for k,v in mor_pay.get('lang_proto',{}).items()}
            tok._ling.morph_encoder=mor
        return tok

    def paragraph_lang(self, idx: int):
        """Retrieves the language code for a paragraph by its index."""
        if 0 <= idx < len(self._paras):
            return self._paras[idx].lang
        return None

    def _dp_decode(self, par_idx: int, res_voc=None, dec_onl=True):
        """Tokenizes a single paragraph using dynamic programming to find the lowest-cost path.

        This function implements the Viterbi algorithm on a lattice representing
        all possible segmentations of the text.

        Args:
            paragraph_idx (int): The index of the paragraph to decode.
            decode_only (bool): If True, returns only the token list. If False, also
                returns the set of used vocabulary and the DP cost array.

        Returns:
            If `decode_only` is True,a list of strings (the tokens).
            Otherwise, a tuple containing (tokens,used_vocab_set, dp_min_costs).
        """
        tex=self._paras[par_idx].text
        inf=self._paras[par_idx]
        t = len(tex)
        k = len(self._classes)
        idx = self._class2idx
        inf_1=float('inf')
        dp=torch.full((t + 1,k), inf_1, dtype=torch.float32, device=self.device)
        bac=[[None] * k for _ in range(t + 1)]
        dp[0,idx['<BOS>']]=0.0
        all_voc = None if res_voc is None else set(res_voc)
        spa_by_end = self._prepare_span_metadata(tex, inf, idx)
        act_sta = [[] for _ in range(t + 1)]
        act_sta[0].append(idx['<BOS>'])
        for t_1 in range(1,t + 1):
            spa_her=spa_by_end[t_1]
            if not spa_her:
                continue
            new_act = set()
            for spa in spa_her:
                tok=spa['token']
                if all_voc is not None and (not spa['is_exact_protected']) and (tok not in all_voc):
                    continue
                sta = spa['start']
                pre_sta = act_sta[sta]
                if not pre_sta:
                    continue
                bas=spa['base_cost']
                j = spa['token_class_idx']
                pre_idx_ten=torch.tensor(pre_sta, dtype=torch.long,device=self.device)
                pre_cos=dp[sta, pre_idx_ten]
                add_vec = self._ling.batch_additive_cost(tok,pre_sta,self._classes,par_idx, device=self.device)
                if add_vec.numel() == 0:
                    continue
                can=pre_cos + bas + add_vec
                bes_val, bes_pos=torch.min(can,dim=0)
                bes_pre_idx = pre_sta[int(bes_pos.item())]
                cur_val=float(dp[t_1, j].item())
                bes_val_flo=float(bes_val.item())
                if bes_val_flo < cur_val:
                    dp[t_1,j] = bes_val
                    bac[t_1][j]=(sta, bes_pre_idx, spa['length'])
                    new_act.add(j)
            act_sta[t_1] = sorted(new_act)
        end_cls = int(torch.argmin(dp[t]).item())
        dp_min = torch.min(dp, dim=1).values.detach().to('cpu')

        def backtrace():
            """Reconstructs the token sequence from the backpointers."""
            if not torch.isfinite(dp[t,end_cls]).item():
                return (list(tex),set(tex))
            tok=[]
            cur_pos=t
            cur_cls=end_cls
            use=set()
            while cur_pos>0:
                sta_idx,pre_cls,_ = bac[cur_pos][cur_cls]
                if sta_idx is None:
                    break
                tok_seg=tex[sta_idx:cur_pos]
                tok.append(tok_seg)
                use.add(tok_seg)
                cur_pos,cur_cls=(sta_idx,pre_cls)
            tok.reverse()
            tok = utils.clean_junk_runs(tok)
            tok=utils.merge_cjk_runs(tok)
            return (tok, use)
        if dec_onl:
            tok_1,_=backtrace()
            return tok_1
        tok_1,use=backtrace()
        return (tok_1, use, dp_min)

    def __init__(self,max_tok_len=14, min_fre=3, alp=1.0, bet=0.5, tau=0.01,top_k_add=8,voc_bud=None, lam_lo=0.0,lam_hi=2.0,mer_rew=0.05, sho_pen=0.2, spa_pen=0.25, dev: str | torch.device | None=None,dis_con: DistributedContext | None=None, uni_roo: str | Path | None=None, uni_rew: float=0.3,use_mor_enc: bool=True, see_uni_seg: bool=False, for_see_uni_tok: bool=False, pri_dev: str | torch.device | None=None):
        """Initializes the ScalableTokenizer with its configuration.

        Args:
            max_token_len (int): The maximum length in characters for any learned token.
            min_freq (int): A candidate token must appear at least this many times
                in the corpus to be considered for the vocabulary.
            alpha (float): A weighting factor for the token's negative log-likelihood cost.
            beta (float): A weighting factor for the token's PMI-based cohesion penalty.
            tau (float): A weighting factor for the token's length penalty.
            top_k_add (int): The number of best new tokens to add to the vocabulary
                in each training iteration.
            vocab_budget (int | None): The target size for the final vocabulary. If None,
                no budget is enforced.
            lambda_lo (float): The lower bound for the Lagrangian multiplier used
                in vocabulary budgeting.
            lambda_hi (float): The upper bound for the Lagrangian multiplier.
            merge_reward (float): Reward for combining consecutive tokens into longer spans.
            short_penalty (float): Penalty discouraging very short tokens.
            space_penalty (float): Penalty applied when tokens introduce internal spaces.
            device (str | torch.device | None): Torch device for tensorized computations.
            uniseg_root (str | Path | None): Root directory for UniSegments morpheme data.
                If provided, token boundaries that align with gold morpheme boundaries
                receive a cost reduction, encouraging morphologically-aware tokenization.
            uniseg_reward (float): Reward (cost reduction) for boundaries aligning with
                gold morpheme boundaries. Default 0.1. Only used if uniseg_root is set.
            use_morph_encoder (bool): If False,disables the morphological encoder entirely.
                The tokenizer will rely only on statistical costs and UniSeg alignment.
            seed_uniseg_segments (bool): If True, seed the candidate pool with UniSeg
                morpheme segments for any words that actually occur in the corpus.
            force_seed_uniseg_tokens (bool): If True, add all seeded UniSeg morpheme tokens
                into the vocabulary (after the usual reduced-cost selection).
            pricing_device (str | torch.device | None): Device to use for batch-pricing
                vectorized cost calculation (default CPU).
        """
        self.max_token_len=max_tok_len
        self.min_freq = min_fre
        self.alpha=alp
        self.beta=bet
        self.tau = tau
        self.top_k_add = top_k_add
        self.vocab_budget = voc_bud
        self.lambda_lo=lam_lo
        self.lambda_hi = lam_hi
        self.merge_reward = mer_rew
        self.short_penalty=sho_pen
        self.space_penalty = spa_pen
        if dis_con is None:
            res=torch.device(dev) if dev else None
            dis_con = DistributedContext.standalone(res)
        if dev:
            dis_con.device=torch.device(dev)
        elif dis_con.device is None:
            dis_con.device = default_device()
        self.dist = dis_con
        self.device = dis_con.device
        if self._is_primary_rank():
            dev_str = getattr(self.device,'type', str(self.device))
            print(f'[Tokenizer] Using device: {dev_str}')
        self.vocab = []
        self.tok2id={}
        self._nll={}
        self._pmi_pen = {}
        self._potential_tokens = set()
        self._token_occurrences = defaultdict(list)
        self._cost_cache = {}
        self._lambda_global = 0.0
        self.use_morph_encoder = use_mor_enc
        self.seed_uniseg_segments=see_uni_seg
        self.force_seed_uniseg_tokens = for_see_uni_tok
        self._seeded_uniseg_tokens: set[str] = set()
        if pri_dev is None:
            self.pricing_device=torch.device('cpu')
        else:
            dev_1 = torch.device(pri_dev)
            if dev_1.type == 'cuda' and (not torch.cuda.is_available()):
                if self._is_primary_rank():
                    print(f"[Tokenizer] Requested CUDA pricing device '{dev_1}' but CUDA is unavailable. Falling back to CPU.")
                dev_1 = torch.device('cpu')
            self.pricing_device = dev_1
        self._ling = LinguisticModels(space_penalty=spa_pen,uniseg_root=uni_roo,uniseg_reward=uni_rew)
        self._paras=[]
        self._curated_prefixes = self._load_curated_prefixes()
        self._vocab_prefixes: set[str] = set(self._curated_prefixes)
        self._classes=['<BOS>', 'MWE', 'URL', 'EMAIL','NUM', 'EMOJI', 'InitCap', 'ALLCAPS','lower', 'hyphen', 'PUNCT', 'EOS', 'other']
        self._class2idx={c: i for i, c in enumerate(self._classes)}

    def tokenize(self, tex, lan=None):
        """Tokenizes a new piece of text using the trained vocabulary.

        Args:
            text (str): The input string to tokenize.
            lang (str,optional): The language code of the text. If None,it will be guessed.

        Returns:
            list[str]: A list of token strings.
        """
        for idx, par in enumerate(self._paras):
            if par.text is tex or par.text == tex:
                return self._dp_decode(idx)
        bac = self._paras
        try:
            self._paras=[utils.ParagraphInfo(tex, lan or utils.script_guess(tex))]
            tok=self._dp_decode(0)
        finally:
            self._paras=bac
        return tok

    def train(self,par_tex,par_lan,max_ite=1000, rc_sto_tol=-1e-06, ver=True):
        """Trains the tokenizer by iteratively building the vocabulary.

        Args:
            paragraphs_texts (list[str]): The list of raw text paragraphs for training.
            paragraphs_langs (list[str]): The corresponding language codes for each paragraph.
            max_iterations (int): The maximum number of training iterations.
            rc_stop_tol (float): The training stops if the best candidate's reduced
                cost is greater than this tolerance (i.e.,close to zero).
            verbose (bool): If True, prints progress updates.
        """
        self._initialize_stats_and_vocab(par_tex, par_lan)
        if ver and self._is_primary_rank():
            print('\nStep 2: Starting training with batch pricing...')
        for it in range(1,max_ite + 1):
            self._cost_cache.clear()
            all_dp_min = self._collect_dp_min(len(par_tex))
            if self._is_primary_rank():
                new_tok,top_inf = self._find_best_new_tokens_batch(all_dp_min,top_k=self.top_k_add)
            else:
                new_tok,top_inf = ([], [])
            new_tok, top_inf=self._broadcast_candidates(new_tok, top_inf)
            for_tok = []
            if self.force_seed_uniseg_tokens:
                if self._is_primary_rank():
                    for_tok=[tok for tok in self._seeded_uniseg_tokens if tok not in self.tok2id]
                for_tok=broadcast_object(for_tok,self.dist)
            if for_tok:
                com=[]
                see = set()
                for tok in new_tok + for_tok:
                    if tok not in see:
                        see.add(tok)
                        com.append(tok)
                new_tok = com
            min_rc = top_inf[0][0] if top_inf else 0.0
            if not new_tok:
                if ver and self._is_primary_rank():
                    print(f'\nConvergence: no negative reduced-cost tokens (min summed RC = {min_rc:.6f}).')
                break
            if min_rc >= rc_sto_tol:
                if ver and self._is_primary_rank():
                    print(f'\nConvergence: min summed RC = {min_rc:.6f} >= tol {rc_sto_tol:.1e}.')
                break
            for tok in new_tok:
                tok=ud.normalize('NFC', tok)
                if tok not in self.tok2id:
                    self.tok2id[tok]=len(self.vocab)
                    self.vocab.append(tok)
                    self._update_vocab_prefixes([tok])
                self._seeded_uniseg_tokens.discard(tok)
            if ver and self._is_primary_rank():
                pre=','.join([f"'{t}'" for t in new_tok[:6]])
                mor='' if len(new_tok) <= 6 else f' ... (+{len(new_tok) - 6})'
                print(f'Iter {it:02d}: Added {len(new_tok)} tokens: {pre}{mor} (best summed RC={min_rc:.4f})')
            self._distributed_barrier()
        else:
            if ver and self._is_primary_rank():
                print('\nMax iterations reached.')
        if self.vocab_budget is not None and len(self.vocab) > self.vocab_budget:
            self._enforce_vocab_budget_bisection(par_tex,self.vocab_budget,verbose=ver)
            self._prune_vocab_to_active(par_tex)
        if ver and self._is_primary_rank():
            print(f'\nTraining complete. Final vocabulary size: {len(self.vocab)}')

    def save(self, pat,inc_mor=True):
        """Persists the tokenizer state to disk."""
        pat = Path(pat)
        pat.parent.mkdir(parents=True, exist_ok=True)
        mor_enc=getattr(self._ling,'morph_encoder', None)
        mor_pay=None
        if inc_mor and mor_enc is not None:
            mor_pay = {'embedding_mode': getattr(mor_enc,'embedding_mode','ppmi'),'token_vec': {tok: vec.tolist() for tok, vec in mor_enc.token_vec.items()}, 'lang_proto': {lang: vec.tolist() for lan,vec in mor_enc.lang_proto.items()}}
        pay = {'config': {'max_token_len': self.max_token_len,'min_freq': self.min_freq, 'alpha': self.alpha,'beta': self.beta,'tau': self.tau,'top_k_add': self.top_k_add,'vocab_budget': self.vocab_budget,'lambda_lo': self.lambda_lo,'lambda_hi': self.lambda_hi,'merge_reward': self.merge_reward, 'short_penalty': self.short_penalty, 'linguistic_kwargs': {'lexicon': self._ling.lexicon, 'mwe': list(self._ling.mwe),'ne_gaz': {k: list(v) for k,v in self._ling.ne_gaz.items()}, 'token_bigram': {f'{k[0]}|||{k[1]}': v for k,v in self._ling.token_bigram.items()}, 'gamma_boundary': self._ling.gamma_boundary, 'mu_morph': self._ling.mu_morph, 'prefix_reward': self._ling.prefix_reward, 'suffix_reward': self._ling.suffix_reward, 'space_penalty': self._ling.space_penalty, 'morphology_kwargs': getattr(self._ling, 'morphology_kwargs', {})}},'model_state': {'vocab': self.vocab, 'tok2id': self.tok2id,'lambda_global': self._lambda_global},'morphology': mor_pay}
        pat.write_text(json.dumps(pay, ensure_ascii=False),encoding='utf-8')

    def _log(self, mes: str) -> None:
        if self._is_primary_rank():
            print(mes)