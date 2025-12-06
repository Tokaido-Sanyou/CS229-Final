import re
import string
import unicodedata as ud
EPS = 1e-12
ZWJ = '\u200d'
VS16 = '️'
URL_RE = re.compile('(?:https?://|www\\.)\\S+', re.UNICODE)
EMAIL_RE = re.compile('[A-Za-z0-9._%+\\-]+@[A-Za-z0-9.\\-]+\\.[A-Za-z]{2,}', re.UNICODE)
NUM_RE = re.compile('\n(?:\n  [+\\-]?\n  (?:\n    (?:\\d{1,3}(?:[ ,.\\u00A0]\\d{3})+|\\d+)\n    (?:[.,]\\d+)?\n  )\n  |\n  \\d{4}-\\d{2}-\\d{2}\n)\n', re.UNICODE | re.VERBOSE)
EMOJI_RE = re.compile('[\\U0001F300-\\U0001FAFF\\U00002700-\\U000027BF\\U00002600-\\U000026FF]', re.UNICODE)

def _spaced_letters(wor: str) -> str:
    return '\\s*'.join(list(wor))
REDIRECT_WORDS_ASCII = ['redirect', 'redirection', 'weiterleitung', 'yönlendirme', 'yönlendir']
REDIRECT_SPACED_ASCII = [_spaced_letters(w) for w in ['REDIRECT', 'WEITERLEITUNG']]
REDIRECT_WORDS_OTHER = ['перенаправ', 'إعادةتوجيه', '転送', 'umleiten']
REDIRECT_TOKEN_RE = re.compile('(?i)(' + '|'.join(REDIRECT_WORDS_ASCII + REDIRECT_WORDS_OTHER + REDIRECT_SPACED_ASCII) + ')')
WIKI_NOISE_RE = re.compile("^(\\*{2,}|'{2,}|`{2,}|={2,}|[:;,#\\-\\u3000\\s]+)$")
QUOTE_RUN_EDGE_RE = re.compile("(\\s''+|''+\\s|^''+|''+$)")
import string
PUNCT_SET = set(string.punctuation) | {'«', '»', '„', '“', '”', '—', '–', '…', '·', '：', '；', '！', '？', '。', '、', '「', '」', '『', '』', '‹', '›', '‚', '‟', '–', '—', '―', '•', '‣', '§', '¶', '°', '′', '″', '¿', '¡', '’', '”', '„', '—', '–', '＞', '＜', '，', '．', '！', '？', '；', '：', '（', '）', '［', '］', '【', '】', '｛', '｝', '﹁', '﹂', '﹃', '﹄', 'ー', '※', '،', '؛', '؟', 'ـ', '«', '»', '।', '॥', '।', '௹', '௳', '௴', '௵', '௶', '௷', '†', '‡', '※', '⸺', '⸻', '〃', '〜', '〝', '〞', '〟', '﹏'}
AFFIXES = {'en': {'pre': ['re', 'un', 'in', 'im', 'dis', 'mis', 'non', 'over', 'under', 'pre', 'post', 'anti'], 'suf': ['ing', 'ed', 't', 'er', 'ers', 'ly', 'ness', 'ment', 'tion', 'sion', 'ous', 'able', 'less', 'ful', 'hood', 'ity', 'ive', 's', 'es', 'est', 'or', 'ist', 'let', 'ling']}, 'de': {'pre': ['be', 'ge', 'ent', 'ver', 'zer', 'er', 'ur', 'miss', 'un', 'in'], 'suf': ['ung', 'en', 'er', 'heit', 'keit', 'isch', 'lich', 'erei', 'lein', 'chen', 'schaft', 'st', 'er', 'mehr', 't', 'te']}, 'tr': {'pre': [], 'suf': ['ler', 'lar', 'lık', 'lik', 'luk', 'lük', 'cı', 'ci', 'cu', 'cü', 'sız', 'siz', 'suz', 'süz', 'dan', 'den', 'tan', 'ten', 'yor', 'ıyor', 'iyor', 'uyor', 'üyor', 'dı', 'di', 'du', 'dü', 'tı', 'ti', 'tu', 'tü', 'muş', 'miş', 'müş', 'muş', 'acak', 'ecek', 'daha']}, 'ru': {'pre': ['по', 'про', 'не', 'без', 'раз', 'под', 'пред', 'над', 'сверх', 'вы', 'за', 'со', 'при'], 'suf': ['ник', 'чик', 'щик', 'ость', 'ение', 'ание', 'ский', 'оват', 'ивать', 'ывать', 'тель', 'изм', 'ция', 'к', 'ушк', 'еньк', 'ейш', 'ее', 'ше', 'л', 'ла', 'ло', 'ли', 'тель', 'щик', 'ик', 'о']}, 'ar': {'pre': ['ال', 'ب', 'ك', 'س', 'ف', 'م', 'و', 'لا', 'غير', 'عدم', 'ما'], 'suf': ['ات', 'ون', 'ين', 'ة', 'تان', 'تين', 'كما', 'هما', 'ياً', 'ية', 'ان', 'ت', 'وا']}, 'ja': {'pre': ['お', 'ご'], 'suf': ['さん', 'ちゃん', 'くん', 'さま', 'たち', '達', '的', '性', '風', '型', 'ら', 'ている', 'てる', '最', '一番', '者', '家', '不', '非', 'に', 'く', 'た']}, 'ta': {'pre': [], 'suf': ['கள்', 'ங்கள்', 'ர்', 'ம்', 'ஆல்', 'இல்', 'க்கு', 'த்தல்', 'மாக', 'படு', 'கொண்டிருக்க', 'இருக்கிற', 'இல்லா', 'ட்ட', 'ந்த', 'து']}, 'tk': {'pre': [], 'suf': ['lar', 'ler', 'yň', 'niň', 'syz', 'siz', 'ly', 'li', 'lyk', 'lik', 'şyk', 'çy', 'daş', 'jak', 'jek', 'ýar', 'ýär', 'dy', 'di', 'ty', 'ti']}, 'zh': {'pre': ['第', '老', '超', '可', '微', '反', '将', '會', '未'], 'suf': ['们', '化', '性', '儿', '家', '者', '式', '度', '系', '地', '了', '過', '过', '最', '更']}, 'pl': {'pre': ['nie', 'prze', 'bez', 'roz', 'pod', 'współ', 'nad', 'między', 'naj', 'będ'], 'suf': ['anie', 'enie', 'owy', 'owa', 'ek', 'ka', 'ę', 'ko', 'arz', 'nik', 'owiec', 'nia', 'ność', 'sko', 'stwo', 'acz', 'y', 'i', 'e', 'owie', 'ami', 'szy', 'bardziej', 'ł', 'ła', 'li', 'ły', 'naj']}, 'ne': {'pre': ['अति', 'अन', 'उप', 'वि', 'पुन', 'पर', 'न'], 'suf': ['हरु', 'पन', 'वाद', 'वादी', 'पन्यता', 'करण', 'इयाँ', 'हरूको', 'दै', 'यो', 'एँ', 'यौ', 'ए', 'ला', 'को']}, 'bn': {'pre': ['অ', 'অন', 'অতি', 'অধি', 'উপ', 'দুর', 'অপ', 'নির', 'সু', 'অধো', 'প্রতি', 'পুনঃ'], 'suf': ['রা', 'গুলি', 'গুলো', 'তা', 'ত্ব', 'শালী', 'বাদ', 'বৎ', 'কারী', 'ওয়ালা', 'চ্ছি', 'চ্ছ', 'ছে', 'লাম', 'লেন', 'লে', 'লো', 'বে', 'র', 'এর', 'দের', 'ভাবে']}, 'es': {'pre': ['in', 'im', 'ir', 'i', 'des', 're', 'pre', 'pos', 'anti'], 'suf': ['s', 'es', 'ito', 'ita', 'illo', 'illa', 'ísimo', 'mente', 'dor', 'dora', 'ero', 'era', 'ista', 'ando', 'iendo', 'é', 'ó', 'aste', 'aron', 'í', 'ió', 'iste', 'ieron', 'ré', 'rás', 'rá', 'remos', 'réis', 'rán', 'más']}}
CROSS_EQUIV = {'PL': {'en': {'s', 'es'}, 'tr': {'lar', 'ler'}, 'de': {'e', 'er', 'en', 'n', 's'}, 'ru': {'ы', 'и', 'а', 'я'}, 'ar': {'ات', 'ون', 'ين'}, 'ja': {'たち', '達'}, 'ta': {'கள்'}, 'tk': {'lar', 'ler'}, 'zh': {'们'}, 'pl': {'y', 'i', 'e', 'owie', 'ami'}, 'ne': {'हरु'}, 'es': {'s', 'es'}, 'bn': {'রা', 'গুলি', 'গুলো'}}, 'NEG': {'en': {'un', 'in', 'im', 'ir', 'il', 'non'}, 'de': {'un', 'in'}, 'pl': {'nie'}, 'ru': {'не'}, 'tr': {'ma', 'me'}, 'ta': {'இல்லா'}, 'tk': {'däl'}, 'zh': {'不', '沒', '没', '無', '无', '未'}, 'ne': {'न'}, 'ja': {'不', '非', 'ない', 'じゃない', 'ぬ'}, 'es': {'in', 'im', 'ir', 'i', 'des', 'a'}, 'ar': {'لا', 'غير', 'عدم', 'ما'}, 'bn': {'অ', 'অন', 'নি', 'নির'}}, 'FUT': {'ar': {'س', 'سوف'}, 'tr': {'acak', 'ecek'}, 'ru': {'буд'}, 'tk': {'jak', 'jek'}, 'pl': {'będ'}, 'ne': {'ला'}, 'zh': {'将', '會', '将'}, 'bn': {'বে'}}, 'PAST': {'de': {'ge'}}, 'SUPER': {'en': {'est'}, 'de': {'st'}, 'pl': {'naj'}, 'ru': {'ейш'}, 'zh': {'最'}, 'tr': {'en'}, 'ja': {'最', '一番'}, 'es': {'ísimo'}, 'tk': {'iň'}, 'ta': {'மிகவும்', 'அதிகம்'}}, 'COMP': {'en': {'er', 'more'}, 'de': {'er', 'mehr'}, 'pl': {'szy', 'bardziej'}, 'ru': {'ее', 'ше'}, 'tr': {'daha'}, 'zh': {'更'}, 'tk': {'rak', 'rek'}, 'ja': {'もっと'}, 'es': {'más'}, 'ta': {'மேலும்'}}, 'DIM': {'en': {'let', 'ling'}, 'tr': {'cık', 'cik', 'cuk', 'cük'}, 'ru': {'ик', 'ок', 'очка', 'еньк', 'ушк'}, 'pl': {'ek', 'ka', 'ę', 'ko'}, 'es': {'ito', 'ita', 'illo', 'illa'}, 'zh': {'小'}, 'de': {'chen', 'lein'}, 'ja': {'ちゃん', 'こ'}}, 'PROG': {'en': {'ing'}, 'tr': {'yor', 'ıyor', 'iyor', 'uyor', 'üyor'}, 'ta': {'கொண்டிருக்க', 'இருக்கிற'}, 'tk': {'ýar', 'ýär'}, 'ja': {'ている', 'てる'}, 'zh': {'着'}, 'ne': {'दै'}, 'es': {'ando', 'iendo'}, 'bn': {'ছে', 'চ্ছি', 'চ্ছ'}}, 'PAST_{SFX}': {'en': {'ed', 't'}, 'tr': {'dı', 'di', 'du', 'dü', 'tı', 'ti', 'tu', 'tü'}, 'de': {'t', 'en', 'te'}, 'ru': {'л', 'ла', 'ло', 'ли'}, 'ar': {'ت', 'وا'}, 'ja': {'た'}, 'ta': {'ட்ட', 'ந்த', 'து'}, 'tk': {'dy', 'di', 'ty', 'ti'}, 'zh': {'了', '過', '过'}, 'pl': {'ł', 'ła', 'li', 'ły'}, 'ne': {'यो', 'एँ', 'यौ', 'ए'}, 'es': {'é', 'ó', 'aste', 'aron', 'í', 'ió', 'iste', 'ieron'}, 'bn': {'লাম', 'লেন', 'লে', 'লো'}}, 'FUT_{SFX}': {'tr': {'acak', 'ecek'}, 'tk': {'jak', 'jek'}, 'zh': {'將', '将'}, 'pl': {'będzie'}, 'ne': {'ला'}, 'es': {'ré', 'rás', 'rá', 'remos', 'réis', 'rán'}, 'bn': {'বে'}}, 'POSS': {'en': {"'s"}, 'tr': {'ım', 'im', 'um', 'üm', 'ımız', 'imiz', 'umuz', 'ümüz', 'ları', 'leri'}, 'tk': {'ym', 'im', 'um', 'üm', 'nyň', 'niň'}, 'ru': {'его', 'ее', 'их', 'ин', 'ов', 'ев', 'ын'}, 'pl': {'jego', 'jej'}, 'ne': {'को'}, 'zh': {'的'}, 'de': {'s'}, 'ja': {'の'}, 'es': {'de'}, 'ar': {'ه', 'ها', 'هم', 'هن', 'كما', 'كم', 'كن', 'نا', 'ي'}, 'bn': {'র', 'এর', 'দের'}}, 'AGENT': {'en': {'er', 'or', 'ist'}, 'de': {'er', 'erin'}, 'ru': {'тель', 'щик', 'ик'}, 'pl': {'arz', 'nik', 'owiec'}, 'tr': {'cı', 'ci', 'çu', 'cü'}, 'tk': {'çy'}, 'zh': {'者', '家'}, 'ja': {'者', '家'}, 'es': {'dor', 'dora', 'ero', 'era', 'ista'}, 'ar': {'م'}, 'bn': {'কারী', 'ওয়ালা'}}, 'ADVERB': {'en': {'ly'}, 'de': {'erweise', 'lich'}, 'pl': {'nie'}, 'ru': {'о'}, 'tr': {'ce', 'ça'}, 'zh': {'地'}, 'ja': {'に', 'く'}, 'es': {'mente'}, 'ar': {'اً'}, 'ta': {'ஆக'}, 'bn': {'ভাবে'}}}
from pathlib import Path
import json
_PACKAGE_DIR = Path(__file__).resolve().parent
_DATA_DIR = _PACKAGE_DIR / 'data'
if not _DATA_DIR.exists():
    _DATA_DIR = _PACKAGE_DIR.parent / 'data'
_UNISEG_AFFIXES = _DATA_DIR / 'uniseg_affixes.json'
_UNISEG_CROSS = _DATA_DIR / 'uniseg_cross_equiv.json'
if _UNISEG_AFFIXES.exists():
    data = json.loads(_UNISEG_AFFIXES.read_text(encoding='utf-8'))
    for lang, buckets in data.items():
        pre = buckets.get('pre', [])
        suf = buckets.get('suf', [])
        AFFIXES[lang] = {'pre': pre, 'suf': suf}
if _UNISEG_CROSS.exists():
    data = json.loads(_UNISEG_CROSS.read_text(encoding='utf-8'))
    for morph_type, lang_map in data.items():
        if morph_type not in CROSS_EQUIV:
            CROSS_EQUIV[morph_type] = {}
        target = CROSS_EQUIV[morph_type]
        for lang, items in lang_map.items():
            target[lang] = set(items)