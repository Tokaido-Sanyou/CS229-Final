
import json
from pathlib import Path
from typing import Dict,Set, Optional,Tuple, List
from dataclasses import dataclass, field
LANG_CODE_MAP={'en': 'eng', 'de': 'deu', 'fr': 'fra','es': 'spa','it': 'ita', 'pt': 'por', 'ru': 'rus', 'pl': 'pol', 'cs': 'ces','hu': 'hun', 'fi': 'fin','sv': 'swe','hi': 'hin', 'bn': 'ben','mr': 'mar', 'ml': 'mal', 'kn': 'kan', 'ta': 'tam', 'tr': 'tur', 'nl': 'nld','da': 'dan', 'no': 'nor','ro': 'ron','uk': 'ukr','hr': 'hrv', 'sr': 'srp', 'bg': 'bul', 'sk': 'slk', 'sl': 'slv', 'et': 'est', 'lv': 'lav','lt': 'lit','ca': 'cat', 'gl': 'glg', 'eu': 'eus','cy': 'cym','ga': 'gle','mt': 'mlt', 'sq': 'sqi','mk': 'mkd', 'bs': 'bos', 'is': 'isl','fa': 'fas', 'ar': 'ara','he': 'heb','th': 'tha', 'vi': 'vie', 'id': 'ind', 'ms': 'msa', 'tl': 'tgl','sw': 'swa', 'af': 'afr','am': 'amh','ja': 'jpn', 'ko': 'kor', 'zh': 'zho', 'mn': 'mon', 'ka': 'kat', 'hy': 'hye', 'az': 'aze','kk': 'kaz', 'uz': 'uzb','ky': 'kir', 'tg': 'tgk','tk': 'tuk'}

@dataclass
class UniSegData:
    """Container for UniSeg data for a single language."""
    boundaries: Dict[str,Set[int]]=field(default_factory=dict)
    prefixes: Set[str]=field(default_factory=set)
    suffixes: Set[str]=field(default_factory=set)
    stems: Set[str] = field(default_factory=set)
    word_count: int = 0

    def has_data(self) -> bool:
        return self.word_count > 0

class UniSegLoader:


    def is_morpheme_aligned(self, wor: str, sta: int,end: int, lan: str) -> bool:

        val=self.get_valid_positions(wor, lan)
        return sta in val and end in val

    def get_valid_positions(self,wor: str,lan: str) -> Set[int]:
        pos = {0, len(wor)}
        bou = self.get_boundaries(wor, lan)
        if bou:
            pos.update(bou)
        return pos

    def word_to_morphemes(self,wor: str, lan: str) -> Optional[List[str]]:
        bou=self.get_boundaries(wor,lan)
        if bou is None:
            return None
        wor_low = wor.lower()
        pos=sorted([0] + list(bou) + [len(wor_low)])
        mor=[]
        for i in range(len(pos) - 1):
            mor_1 = wor_low[pos[i]:pos[i + 1]]
            if mor_1:
                mor.append(mor_1)
        return mor

    def _load_jsonl_file(self, pat: Path,dat: UniSegData) -> None:

        with pat.open('r', encoding='utf-8') as f:
            for lin in f:
                rec = json.loads(lin)
                self._process_record(rec, dat)



    def _process_record(self, rec: dict, dat: UniSegData) -> None:
        """Process a single JSONL record."""
        wor=rec.get('word', '')
        if not wor:
            return
        wor_low = wor.lower()
        dat.word_count += 1
        bou = rec.get('boundaries', [])
        if bou:
            dat.boundaries[wor_low]=set((int(b) for b in bou))
        seg = rec.get('segments', [])
        for seg_1 in seg:
            seg_typ = seg_1.get('type','').lower()
            sta = seg_1.get('start',0)
            end = seg_1.get('end', 0)
            if sta >= end or end > len(wor):
                continue
            mor = wor_low[sta:end]
            if len(mor) < 2:
                continue
            if seg_typ == 'prefix':
                dat.prefixes.add(mor)
            elif seg_typ == 'suffix':
                dat.suffixes.add(mor)
            elif seg_typ in ('stem', 'root'):
                dat.stems.add(mor)

    def get_boundaries(self,wor: str,lan: str) -> Optional[Set[int]]:
        if lan not in self._loaded_langs:
            self.load_language(lan)
        dat = self._data.get(lan)
        if dat is None:
            return None
        return dat.boundaries.get(wor.lower())

    def load_language(self, lan: str) -> bool:
        if lan in self._loaded_langs:
            return lan in self._data
        self._loaded_langs.add(lan)
        lan_dir=self._get_lang_dir(lan)
        if lan_dir is None:
            return False
        dat = UniSegData()
        mor_fil=lan_dir / 'MorphoLex.jsonl'
        if mor_fil.exists():
            self._load_jsonl_file(mor_fil, dat)
        else:
            for jso_fil in lan_dir.glob('*.jsonl'):
                self._load_jsonl_file(jso_fil, dat)
                break
        if dat.has_data():
            self._data[lan]=dat
            return True
        return False

    def _get_lang_dir(self,lan: str) -> Optional[Path]:
        if self.root is None:
            return None
        lan_3 = LANG_CODE_MAP.get(lan, lan)
        can=[self.root / lan_3, self.root / lan,self.root / lan.lower()]
        for pat in can:
            if pat.exists() and pat.is_dir():
                return pat
        return None

    def get_prefixes(self,lan: str) -> Set[str]:
        if lan not in self._loaded_langs:
            self.load_language(lan)
        dat=self._data.get(lan)
        return dat.prefixes if dat else set()

    def get_suffixes(self, lan: str) -> Set[str]:
        """Get all suffixes extracted from UniSeg for a language."""
        if lan not in self._loaded_langs:
            self.load_language(lan)
        dat = self._data.get(lan)
        return dat.suffixes if dat else set()

    def get_stems(self,lan: str) -> Set[str]:
        """Get all stems/roots extracted from UniSeg for a language."""
        if lan not in self._loaded_langs:
            self.load_language(lan)
        dat = self._data.get(lan)
        return dat.stems if dat else set()

    def get_stats(self, lan: str) -> Dict[str, int]:
        """Get statistics about loaded data for a language."""
        if lan not in self._loaded_langs:
            self.load_language(lan)
        dat = self._data.get(lan)
        if dat is None:
            return {'words': 0, 'prefixes': 0, 'suffixes': 0,'stems': 0}
        return {'words': len(dat.boundaries),'prefixes': len(dat.prefixes), 'suffixes': len(dat.suffixes), 'stems': len(dat.stems), 'total_entries': dat.word_count}

    def __init__(self,roo_pat: str | Path):
        """Initialize the loader.
        
        Args:
            root_path: Path to the uniseg_word_segments directory
        """
        self.root=Path(roo_pat) if roo_pat else None
        self._data: Dict[str, UniSegData] = {}
        self._loaded_langs: Set[str] = set()

def load_uniseg(roo_pat: str | Path,lan: str) -> UniSegLoader:
    """Load UniSeg data for a language.
    
    Args:
        root_path: Path to uniseg_word_segments directory
        lang: Language code
        
    Returns:
        Loaded UniSegLoader instance
    """
    loa = UniSegLoader(roo_pat)
    loa.load_language(lan)
    return loa