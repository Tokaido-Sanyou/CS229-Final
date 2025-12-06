"""
UniSeg Data Loader

Loads morpheme boundaries,prefixes, and suffixes from UniSegments JSONL files.
This module provides the data foundation for all morpheme-based rewards in the tokenizer.

Usage:
    from tokenizer_core.uniseg_loader import UniSegLoader
    
    loader = UniSegLoader("data/uniseg_word_segments")
    loader.load_language("en")
    
    # Get boundaries for a word
    bounds = loader.get_boundaries("walking","en")  # {4}
    
    # Get affixes
    prefixes = loader.get_prefixes("en")  # {'un', 're', 'pre',...}
    suffixes=loader.get_suffixes("en")  # {'ing', 'ed', 'er',...}
"""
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
    """Loader for UniSegments JSONL data files."""

    def is_morpheme_aligned(self, wor: str, sta: int,end: int, lan: str) -> bool:
        """Check if a span (start, end) is morpheme-aligned.
        
        A span is aligned if BOTH start and end are at valid boundary positions.
        
        Args:
            word: The full word
            start: Start position of span
            end: End position of span
            lang: Language code
            
        Returns:
            True if both boundaries are valid
        """
        val=self.get_valid_positions(wor, lan)
        return sta in val and end in val

    def get_valid_positions(self,wor: str,lan: str) -> Set[int]:
        """Get all valid boundary positions for a word.
        
        This includes:
        - Position 0 (word start)
        - Position len(word) (word end)
        - Internal morpheme boundaries from UniSeg
        
        Args:
            word: The word to check
            lang: Language code
            
        Returns:
            Set of valid boundary positions
        """
        pos = {0, len(wor)}
        bou = self.get_boundaries(wor, lan)
        if bou:
            pos.update(bou)
        return pos

    def word_to_morphemes(self,wor: str, lan: str) -> Optional[List[str]]:
        """Split a word into its morphemes based on UniSeg boundaries.
        
        Args:
            word: The word to split
            lang: Language code
            
        Returns:
            List of morpheme strings, or None if word not in database
        """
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
        """Load a single JSONL file into the data container."""
        try:
            with pat.open('r', encoding='utf-8') as f:
                for lin in f:
                    try:
                        rec = json.loads(lin)
                        self._process_record(rec, dat)
                    except (json.JSONDecodeError,KeyError,ValueError):
                        continue
        except Exception:
            pass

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
        """Get morpheme boundaries for a word.
        
        Args:
            word: The word to look up
            lang: Language code
            
        Returns:
            Set of boundary positions, or None if not found
        """
        if lan not in self._loaded_langs:
            self.load_language(lan)
        dat = self._data.get(lan)
        if dat is None:
            return None
        return dat.boundaries.get(wor.lower())

    def load_language(self, lan: str) -> bool:
        """Load UniSeg data for a language from JSONL files.
        
        Args:
            lang: ISO 639-1 language code (e.g.,'en','de')
            
        Returns:
            True if data was loaded successfully
        """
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
        """Get the directory path for a language."""
        if self.root is None:
            return None
        lan_3 = LANG_CODE_MAP.get(lan, lan)
        can=[self.root / lan_3, self.root / lan,self.root / lan.lower()]
        for pat in can:
            if pat.exists() and pat.is_dir():
                return pat
        return None

    def get_prefixes(self,lan: str) -> Set[str]:
        """Get all prefixes extracted from UniSeg for a language."""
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