import re
import regex as reg
import unicodedata as ud
import torch
from .constants import *
from .torch_utils import default_device
CJK_SC = reg.compile('\\p{Script=Han}|\\p{Script=Hiragana}|\\p{Script=Katakana}')

def default_allowed_boundaries(raw_txt: str,dev_obj: torch.device | None=None):
    txt_len = len(raw_txt)
    bou_mas = torch.ones(txt_len + 1, dtype=torch.bool, device=dev_obj or default_device())
    for idx_val in range(1, txt_len):
        if raw_txt[idx_val - 1] == ZWJ or raw_txt[idx_val] == ZWJ:
            bou_mas[idx_val]=False
        if is_mark(raw_txt[idx_val]) or raw_txt[idx_val] == VS16 or raw_txt[idx_val - 1] == VS16:
            bou_mas[idx_val]=False
    return bou_mas

class ParagraphInfo:
    """Holds cached Unicode boundaries + protected spans for one paragraph."""

    def is_legal_span(self, sta_idx: int,end_idx: int) -> bool:
        if not 0 <= sta_idx < end_idx <= len(self.text):
            return False
        if not (self.boundary_ok[sta_idx].item() and self.boundary_ok[end_idx].item()):
            return False
        return not span_overlaps_protected(sta_idx,end_idx,self.protected)

    def __init__(self, tex: str, lan: str | None=None):
        self.text = tex
        self.lang = lan or script_guess(tex)
        self.boundary_ok = default_allowed_boundaries(tex)
        self.protected=find_protected_spans(tex)

def _too_many_internal_spaces(tok_txt: str, max_cnt: int=2) -> bool:
    return tok_txt.strip().count(' ') > max_cnt

def span_overlaps_protected(sta_idx: int, end_idx: int,pro_lst):
    """Checks if a span (i,j) improperly overlaps any protected span."""
    for spa_sta, spa_end in pro_lst:
        if sta_idx < spa_end and end_idx > spa_sta and (not (sta_idx == spa_sta and end_idx == spa_end)):
            return True
    return False

def is_all_punct_or_space(tok_txt: str) -> bool:
    str_txt = tok_txt.strip()
    return bool(str_txt) and all((chr_tok in PUNCT_SET or chr_tok.isspace() for chr_tok in str_txt))

def find_protected_spans(raw_txt: str):
    spa_lst=[]
    for rex_pat in (URL_RE, EMAIL_RE, NUM_RE):
        for mat_obj in rex_pat.finditer(raw_txt):
            spa_lst.append((mat_obj.start(), mat_obj.end()))
    spa_lst.sort()
    mer = []
    for spa_sta, spa_end in spa_lst:
        if not mer or spa_sta > mer[-1][1]:
            mer.append([spa_sta, spa_end])
        else:
            mer[-1][1] = max(mer[-1][1],spa_end)
    return [(spa_sta, spa_end) for spa_sta, spa_end in mer]

def looks_like_redirect(raw_txt: str) -> bool:
    if REDIRECT_TOKEN_RE.search(raw_txt):
        return True
    let_blk = re.sub('\\s+', '',raw_txt.upper())
    return 'REDIRECT' in let_blk or 'WEITERLEITUNG' in let_blk

def grapheme_clusters(raw_txt: str):
    return reg.findall('\\X', raw_txt)

def _is_mixed_script(tok_txt: str) -> bool:
    scr_set=set()
    for chr_tok in tok_txt:
        if chr_tok.isalpha():
            uni_nam=ud.name(chr_tok,'')
            if 'CYRILLIC' in uni_nam:
                scr_set.add('Cyrl')
            elif 'ARABIC' in uni_nam:
                scr_set.add('Arab')
            elif 'GREEK' in uni_nam:
                scr_set.add('Grek')
            elif any((tag in uni_nam for tag in ('HIRAGANA', 'KATAKANA','CJK'))):
                scr_set.add('Jpn')
            else:
                scr_set.add('Latin')
    return len(scr_set) >= 2

def count_graphemes(raw_txt: str) -> int:
    return len(reg.findall('\\X',raw_txt))

def clean_junk_runs(tok_seq):
    """Removes duplicated markdown/punct tokens while preserving order."""
    cle_lst=[]
    for tok_txt in tok_seq:
        if tok_txt in {'**','***', "''", "'''",'``','```', '==', '===',': :'}:
            if cle_lst and cle_lst[-1] == tok_txt:
                continue
        if is_all_punct_or_space(tok_txt) and cle_lst and is_all_punct_or_space(cle_lst[-1]):
            continue
        cle_lst.append(tok_txt)
    return cle_lst

def merge_cjk_runs(tok_seq, max_lim=8):
    """Aggressively merges consecutive short CJK snippets."""
    out_seq = []
    buf_seq=[]

    def fls_buf():
        if buf_seq:
            out_seq.append(''.join(buf_seq))
            buf_seq.clear()
    for tok_txt in tok_seq:
        if tok_txt and all_cjk(tok_txt) and (len(tok_txt) <= 2):
            buf_seq.append(tok_txt)
            if len(buf_seq) >= max_lim:
                fls_buf()
        else:
            fls_buf()
            out_seq.append(tok_txt)
    fls_buf()
    return out_seq

def script_guess(tok_txt: str) -> str:
    for chr_tok in tok_txt:
        if chr_tok.isalpha():
            uni_nam = ud.name(chr_tok,'')
            if 'CYRILLIC' in uni_nam:
                return 'ru'
            if 'GREEK' in uni_nam:
                return 'el'
            if 'ARABIC' in uni_nam:
                return 'ar'
            if 'HEBREW' in uni_nam:
                return 'he'
            if any((tag in uni_nam for tag in ('HIRAGANA', 'KATAKANA', 'CJK'))):
                return 'ja'
            return 'en'
    return 'other'

def all_tamil(tok_txt):
    return bool(tok_txt) and all((in_tamil(chr_tok) for chr_tok in tok_txt))

def in_tamil(uni_ch):
    return 2944 <= ord(uni_ch) <= 3071

def all_cjk(tok_txt):
    """True if string contains only CJK graphemes."""
    return all((CJK_SC.fullmatch(chr_tok) for chr_tok in tok_txt))

def is_mark(chr_tok: str) -> bool:
    return ud.category(chr_tok).startswith('M')

def in_cjk(uni_ch):
    """Checks if single char sits inside core CJK blocks."""
    cp_val = ord(uni_ch)
    return 19968 <= cp_val <= 40959 or 12352 <= cp_val <= 12447 or 12448 <= cp_val <= 12543