import re
import math
import time
import unicodedata as ud
from collections import Counter, defaultdict
import torch
from datasets import load_dataset
import regex as reg
from .torch_utils import default_device
PER_LANG = 200
MAX_ITERS = 80
TOP_K_ADD = 20
MIN_FREQ = 5
MAX_BASE_COST = 18.0
EPS = 1e-12
URL_RE = re.compile('(?:https?://|www\\.)\\S+', re.UNICODE)
EMAIL_RE = re.compile('[A-Za-z0-9._%+\\-]+@[A-Za-z0-9.\\-]+\\.[A-Za-z]{2,}', re.UNICODE)
NUM_RE = re.compile('(?:[+\\-]? (?:(?:\\d{1,3}(?:[ ,.\\u00A0]\\d{3})+|\\d+)(?:[.,]\\d+)?|\\d{4}-\\d{2}-\\d{2}))', re.VERBOSE | re.UNICODE)
TRAILING_PUNCT = '.,;:!?)]}›»\'"'
REDIRECT_TOKEN_RE = re.compile('(?i)(redirect|weiterleitung|yönlendirme|перенаправ|تحويل|リダイレクト)')
WIKI_NOISE_RE = re.compile("^(\\*{2,}|'{2,}|`{2,}|={2,}|[:;,#–\\-•··]+)$")

def _strip_trailing_punct_span(tex, s, e):
    while e > s and tex[e - 1] in TRAILING_PUNCT:
        e -= 1
    return (s, e)

def default_allowed_boundaries(tex: str, lan: str | None=None, dev: torch.device | None=None):
    clu = grapheme_clusters(tex)
    b = torch.zeros(len(tex) + 1, dtype=torch.bool, device=dev or default_device())
    b[0] = True
    pos = 0
    for g in clu:
        pos += len(g)
        b[pos] = True
    return b

def span_overlaps_protected(i, j, pro):
    for s, e in pro:
        if i < e and j > s and (not (i == s and j == e)):
            return True
    return False

def find_protected_spans(tex: str):
    spa = []
    for m in URL_RE.finditer(tex):
        s, e = _strip_trailing_punct_span(tex, m.start(), m.end())
        if e > s:
            spa.append((s, e))
    for m in EMAIL_RE.finditer(tex):
        spa.append((m.start(), m.end()))
    for m in NUM_RE.finditer(tex):
        spa.append((m.start(), m.end()))
    spa.sort()
    mer = []
    for s, e in spa:
        if not mer or s > mer[-1][1]:
            mer.append([s, e])
        else:
            mer[-1][1] = max(mer[-1][1], e)
    return [(s, e) for s, e in mer]

def load_wikiann_corpus(cod, per_lan):
    tex, lan = ([], [])
    print('Loading corpus...')
    for cod_1, nam in cod.items():
        dat = load_dataset('wikiann', cod_1, split='train', streaming=True).take(per_lan)
        print(f'  -> Loading {nam} ({cod_1})')
        for ex in dat:
            txt = ' '.join(ex.get('tokens', []))
            if txt.strip() and (not looks_like_redirect(txt)):
                tex.append(txt)
                lan.append(cod_1)
    print('Corpus loaded.\n' + '-' * 50)
    return (tex, lan)

def looks_like_redirect(tex: str) -> bool:
    return bool(REDIRECT_TOKEN_RE.search(tex))

def ta_grapheme_spans(tex: str, max_g=8):
    clu = grapheme_clusters(tex)
    spa, pos, acc = ([], [0], 0)
    for g in clu:
        acc += len(g)
        pos.append(acc)
    for i in range(len(clu)):
        for l in range(1, max_g + 1):
            if i + l <= len(clu):
                spa.append((pos[i], pos[i + l]))
    return spa

def grapheme_clusters(s: str):
    return reg.findall('\\X', s)

def _is_mixed_script(tok: str) -> bool:
    s = set()
    for ch in tok:
        if ch.isalpha():
            nam = ud.name(ch, '')
            if 'HIRAGANA' in nam or 'KATAKANA' in nam or 'CJK' in nam:
                s.add('Jpn')
            elif 'TAMIL' in nam:
                s.add('Tam')
            else:
                s.add('Latin')
    return len(s) >= 2

def is_pure_tamil(s):
    return bool(s) and all((is_tamil_char(c) for c in s))

def is_tamil_char(ch):
    o = ord(ch)
    return 2944 <= o <= 3071

def script_guess(tok: str) -> str:
    for ch in tok:
        if ch.isalpha():
            nam = ud.name(ch, '')
            if 'HIRAGANA' in nam or 'KATAKANA' in nam or 'CJK' in nam:
                return 'ja'
            if 'TAMIL' in nam:
                return 'ta'
            if 'TURKISH' in nam:
                return 'tr'
            return 'en'
    return 'other'

def is_pure_cjk(s):
    return bool(s) and all((is_cjk_char(c) for c in s))

def is_cjk_char(ch):
    o = ord(ch)
    return 19968 <= o <= 40959 or 12352 <= o <= 12447 or 12448 <= o <= 12543
AFFIXES = {'en': {'pre': ['re', 'un', 'in', 'dis'], 'suf': ['ing', 'ed', 'ly', 'ness', 'tion', 's']}, 'de': {'pre': ['ur', 'ver', 'be', 'ent'], 'suf': ['ung', 'en', 'isch', 'heit', 'keit', 'e']}, 'ja': {'pre': [], 'suf': ['は', 'が', 'を', 'に', 'へ', 'で', 'と', 'も', 'の', 'から', 'まで', 'ます', 'ました', 'ません', 'でした', 'です', 'でした', 'ない', 'た', 'て']}, 'ta': {'pre': [], 'suf': ['ன்', 'க்கு', 'கள்', 'த்', 'டு', 'ம்', 'ஆக', 'உம்', 'ாமல்', 'தாக', 'கின்ற', 'ப்படும்']}, 'fr': {'pre': ['re', 'dé', 'pré'], 'suf': ['ment', 'tion', 'sion', 'able', 'age', 'isme', 'iste']}, 'tr': {'pre': [], 'suf': ['lar', 'ler', 'de', 'da', 'den', 'dan', 'lı', 'li', 'lık', 'lik']}}

class LinguisticModels:

    def additive_cost(self, tok: str, pre_cla: str, par_idx: int=None) -> float:
        c = 0.0
        if tok in self.lexicon:
            c += -1.0 * self.lexicon.get(tok, 0.0)
        tc = self.token_class(tok)
        c += self.token_bigram.get((pre_cla, tc), 0.0)
        lan = self.paragraph_lang(par_idx) if self.paragraph_lang else None
        if lan:
            c += self._affix_bias(tok, lan)
        if pre_cla is not None and pre_cla != tc:
            c += self.gamma_boundary
        return c

    def _affix_bias(self, tok: str, lan: str) -> float:
        suf = AFFIXES.get(lan, {}).get('suf', [])
        pre = AFFIXES.get(lan, {}).get('pre', [])
        b = 0.0
        if any((tok.endswith(a) for a in suf)):
            b -= self.rho_group
        if any((tok.startswith(a) for a in pre)):
            b -= 0.5 * self.rho_group
        return b

    @staticmethod
    def token_class(tok: str) -> str:
        if URL_RE.search(tok):
            return 'URL'
        if NUM_RE.fullmatch(tok):
            return 'NUM'
        if tok.istitle():
            return 'InitCap'
        if tok.isupper():
            return 'ALLCAPS'
        if tok.islower():
            return 'lower'
        return 'other'

    def __init__(self, **kwa):
        self.lexicon = kwa.get('lexicon', {})
        self.token_bigram = kwa.get('token_bigram', {})
        self.paragraph_lang = kwa.get('paragraph_lang', None)
        self.gamma_boundary = kwa.get('gamma_boundary', 0.05)
        self.rho_group = kwa.get('rho_group', 0.08)

class ParagraphInfo:

    def is_legal_span(self, i: int, j: int) -> bool:
        if not 0 <= i < j <= len(self.text):
            return False
        if not (self.boundary_ok[i].item() and self.boundary_ok[j].item()):
            return False
        if span_overlaps_protected(i, j, self.protected):
            return False
        return True

    def __init__(self, tex: str, lan: str=None):
        self.text = tex
        self.lang = lan or script_guess(tex)
        self.boundary_ok = default_allowed_boundaries(tex, self.lang)
        self.protected = find_protected_spans(tex)

class ScalableTokenizer:

    def _initialize_stats_and_vocab(self, par_tex, par_lan):
        print('Step 1: Performing initial corpus analysis...')
        t0 = time.time()
        self._paras = [ParagraphInfo(t, l) for t, l in zip(par_tex, par_lan)]
        glo_sub_cou = Counter()
        for pi, p in enumerate(par_tex):
            inf = self._paras[pi]
            for i in range(len(p)):
                for l_1 in range(1, min(self.max_token_len, len(p) - i) + 1):
                    if inf.is_legal_span(i, i + l_1):
                        glo_sub_cou[p[i:i + l_1]] += 1
        cjk_see, ta_see = (set(), set())
        for pi, p in enumerate(par_tex):
            if self._paras[pi].lang == 'ja':
                for i in range(len(p)):
                    for l_1 in range(1, 5):
                        if i + l_1 <= len(p) and is_pure_cjk(p[i:i + l_1]):
                            cjk_see.add(p[i:i + l_1])
            if self._paras[pi].lang == 'ta':
                for s, e in ta_grapheme_spans(p):
                    ta_see.add(p[s:e])
        self._potential_tokens = {tok for tok, c in glo_sub_cou.items() if (c >= self.min_freq or tok in cjk_see or tok in ta_see) and (not WIKI_NOISE_RE.match(tok))}
        for pi, p in enumerate(par_tex):
            inf = self._paras[pi]
            for i in range(len(p)):
                for l_1 in range(1, min(self.max_token_len, len(p) - i) + 1):
                    tok = p[i:i + l_1]
                    if tok in self._potential_tokens and inf.is_legal_span(i, i + l_1):
                        self._token_occurrences[tok].append((pi, i))
        cor_tex = ''.join(par_tex)
        cha_cou = Counter(cor_tex)
        tot_cha = sum(cha_cou.values())
        cha_pro = {c: count / tot_cha for c, cou in cha_cou.items()}
        for tok in self._potential_tokens:
            p_tok = glo_sub_cou[tok] / tot_cha
            p_cha = math.prod((cha_pro.get(c, 1 / tot_cha) for c in tok))
            self._nll[tok] = -math.log(max(p_tok, EPS))
            self._pmi_pen[tok] = -math.log(max(p_tok, EPS) / max(p_cha, EPS))
        self.vocab = sorted(list(cha_cou.keys()))
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        print(f'Analysis complete in {time.time() - t0:.2f}s. Found {len(self._potential_tokens)} potential tokens.')

    def _find_best_new_tokens_batch(self, all_dp_cos, top_k):
        can = defaultdict(float)
        for tok in self._potential_tokens:
            if tok in self.tok2id or len(tok) < self._len_floor:
                continue
            bas_cos = self._get_token_cost(tok)
            if bas_cos > MAX_BASE_COST:
                continue
            pro_cos = bas_cos + self._proposer_bonus(tok)
            for par_idx, sta_pos in self._token_occurrences.get(tok, []):
                end_pos = sta_pos + len(tok)
                dp = all_dp_cos[par_idx]
                if end_pos >= dp.shape[0]:
                    continue
                bas_cos_1 = float(torch.min(dp[end_pos, :]).item())
                if not math.isfinite(bas_cos_1):
                    continue
                bes_pre_cos = float('inf')
                for si in range(len(self._classes)):
                    add_cos = self._ling.additive_cost(tok, self._classes[si], par_idx)
                    pre_val = float(dp[sta_pos, si].item())
                    cos = pre_val + pro_cos + add_cos
                    if cos < bes_pre_cos:
                        bes_pre_cos = cos
                red_cos = bes_pre_cos - bas_cos_1
                if red_cos < 0:
                    can[tok] += red_cos
        sor_can = sorted(can.items(), key=lambda ite: ite[1])
        return [tok for tok, sco in sor_can[:top_k]]

    def set_feature_models(self, **kwa):
        self._ling = LinguisticModels(**kwa)

    def _base_token_cost(self, tok: str) -> float:
        c = self.alpha * self._nll.get(tok, 25.0) + self.beta * self._pmi_pen.get(tok, 0.0) + self.tau * len(tok)
        l = len(grapheme_clusters(tok))
        if l > 1:
            c -= self.merge_reward * (l - 1)
        if l <= 1:
            c += self.short_penalty
        return c

    def _proposer_bonus(self, tok: str) -> float:
        del_var = 0.0
        if _has_space(tok):
            del_var += self.proposer_space_penalty
        if _is_mixed_script(tok):
            del_var += 0.5
        return del_var

    def _get_token_cost(self, tok):
        return self._cost_cache.setdefault(tok, self._base_token_cost(tok))

    def paragraph_lang(self, idx: int):
        return self._paras[idx].lang if 0 <= idx < len(self._paras) else None

    def _dp_costs(self, par_idx):
        tex, inf = (self._paras[par_idx].text, self._paras[par_idx])
        t, k, idx = (len(tex), len(self._classes), self._class2idx)
        dp = torch.full((t + 1, k), float('inf'), dtype=torch.float32, device=self.device)
        dp[0, idx['<BOS>']] = 0.0
        for t_1 in range(1, t + 1):
            for l in range(1, min(self.max_token_len, t_1) + 1):
                i = t_1 - l
                if not inf.is_legal_span(i, t_1):
                    continue
                tok = tex[i:t_1]
                bas_cos = float('inf')
                if tok in self.tok2id:
                    bas_cos = self._get_token_cost(tok)
                elif inf.lang == 'ja' and is_pure_cjk(tok) and (len(tok) <= 4):
                    bas_cos = self._get_token_cost(tok)
                elif inf.lang == 'ta' and is_pure_tamil(tok) and (len(grapheme_clusters(tok)) <= 3):
                    bas_cos = self._get_token_cost(tok)
                if not math.isfinite(bas_cos):
                    continue
                tc = self._ling.token_class(tok)
                j = idx.get(tc, idx['other'])
                for si in range(k):
                    pre_cos = float(dp[i, si].item())
                    if not math.isfinite(pre_cos):
                        continue
                    pre_cla = self._classes[si]
                    add_cos = self._ling.additive_cost(tok, pre_cla, par_idx)
                    cos = pre_cos + bas_cos + add_cos
                    cur = float(dp[t_1, j].item())
                    if cos < cur:
                        dp[t_1, j] = cos
        return dp.detach().to('cpu')

    def __init__(self, **kwa):
        self.max_token_len = kwa.get('max_token_len', 32)
        self.min_freq = kwa.get('min_freq', 5)
        self.alpha = kwa.get('alpha', 1.0)
        self.beta = kwa.get('beta', 0.5)
        self.tau = kwa.get('tau', 0.01)
        self.top_k_add = kwa.get('top_k_add', 20)
        self.merge_reward = kwa.get('merge_reward', 0.05)
        self.short_penalty = kwa.get('short_penalty', 1.2)
        self.proposer_space_penalty = kwa.get('proposer_space_penalty', 3.0)
        self.device = torch.device(kwa.get('device')) if kwa.get('device') else default_device()
        self.vocab, self.tok2id = ([], {})
        self._nll, self._pmi_pen = ({}, {})
        self._potential_tokens, self._token_occurrences = (set(), defaultdict(list))
        self._cost_cache, self._paras = ({}, [])
        self._ling = LinguisticModels()
        self._classes = ['<BOS>', 'URL', 'NUM', 'InitCap', 'ALLCAPS', 'lower', 'other']
        self._class2idx = {c: i for i, c in enumerate(self._classes)}
        self._len_floor = 2

    def tokenize(self, tex, lan=None):
        lan = lan or script_guess(tex)
        tem_par = self._paras
        self._paras = [ParagraphInfo(tex, lan)]
        t, k, idx = (len(tex), len(self._classes), self._class2idx)
        dp = torch.full((t + 1, k), float('inf'), dtype=torch.float32, device=self.device)
        bac = [[None] * k for _ in range(t + 1)]
        dp[0, idx['<BOS>']] = 0.0
        for t_1 in range(1, t + 1):
            for l in range(1, min(self.max_token_len, t_1) + 1):
                i = t_1 - l
                tok = tex[i:t_1]
                bas_cos = float('inf')
                if tok in self.tok2id:
                    bas_cos = self._get_token_cost(tok)
                elif lan == 'ja' and is_pure_cjk(tok) and (len(tok) <= 4):
                    bas_cos = self._get_token_cost(tok)
                elif lan == 'ta' and is_pure_tamil(tok) and (len(grapheme_clusters(tok)) <= 3):
                    bas_cos = self._get_token_cost(tok)
                if not math.isfinite(bas_cos):
                    continue
                j = idx.get(self._ling.token_class(tok), idx['other'])
                for si in range(k):
                    pre_cos = float(dp[i, si].item())
                    if not math.isfinite(pre_cos):
                        continue
                    add_cos = self._ling.additive_cost(tok, self._classes[si], 0)
                    cos = pre_cos + bas_cos + add_cos
                    cur = float(dp[t_1, j].item())
                    if cos < cur:
                        dp[t_1, j] = cos
                        bac[t_1][j] = (i, si)
        tok_1, t_1, c_idx = ([], t, int(torch.argmin(dp[t, :]).item()))
        while t_1 > 0:
            if bac[t_1][c_idx] is None:
                t_1 -= 1
                tok_1.append(tex[t_1:t_1 + 1])
                continue
            i, pre_c_idx = bac[t_1][c_idx]
            tok_1.append(tex[i:t_1])
            t_1, c_idx = (i, pre_c_idx)
        self._paras = tem_par
        return list(reversed(tok_1))

    def train(self, tex, lan, max_ite):
        self._initialize_stats_and_vocab(tex, lan)
        self._ling.paragraph_lang = self.paragraph_lang
        print('\nStep 2: Starting training with full DP pricing...')
        for it in range(1, max_ite + 1):
            self._cost_cache.clear()
            all_dp_cos = [self._dp_costs(i) for i in range(len(tex))]
            new_tok = self._find_best_new_tokens_batch(all_dp_cos, self.top_k_add)
            if not new_tok:
                print(f'\nConvergence reached at iteration {it}.')
                break
            for tok in new_tok:
                self.tok2id[tok] = len(self.vocab)
                self.vocab.append(tok)
            pre = ', '.join([f"'{t}'" for t in new_tok[:4]])
            print(f'Iter {it:02d}: Added {len(new_tok)} (Vocab: {len(self.vocab)}): {pre}...')
        print(f'\nTraining complete. Final vocabulary size: {len(self.vocab)}')

def _has_space(s: str) -> bool:
    return any((ch.isspace() for ch in s))

def main():
    lan_cod = {'en': 'English', 'de': 'German', 'ja': 'Japanese', 'ta': 'Tamil', 'tr': 'Turkish', 'fr': 'French'}
    tex, lan = load_wikiann_corpus(lan_cod, per_lang=PER_LANG)
    tok = ScalableTokenizer(short_penalty=1.2)
    tok.set_feature_models(lexicon={'東京都': 1.5, 'Los Angeles': 1.5, 'Île-de-France': 1.5})
    tok.train(tex, lan, max_iterations=MAX_ITERS)
    print('\n--- Tokenization Examples ---')
    tes_sen = [('東京都の研究チームは評価指標を再定義し、提案した。', 'ja'), ('இந்த ஆய்வில், குழு அளவுகோல்களை மறுஅர்த்தமளித்தது.', 'ta'), ('Die Bundesrepublik Deutschland veröffentlichte die Ergebnisse.', 'de'), ('Afternoon in Los Angeles.', 'en'), ("Türkiye'deki araştırmacılar yeni yöntemler deniyorlar.", 'tr'), ('Les chercheurs en Île-de-France ont proposé une nouvelle approche.', 'fr')]
    for sen, lan_1 in tes_sen:
        tok_1 = tok.tokenize(sen, lang=lan_1)
        print(f'\n[{lan_1}] {sen}\n-> {tok_1}\n')
if __name__ == '__main__':
    main()