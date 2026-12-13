import os
import re
import json
from typing import List, Dict, Union

ARABIC_LETTERS = "ءؤئابتثجحخدذرزسشصضطظعغفقكلمنهويڤڨ"
DIGITS_ARABIC = "٠١٢٣٤٥٦٧٨٩"
DIGITS_WESTERN = "0123456789"
PUNCTUATION = " .,،؛؟-:()!/\"'"
ALLOWED_CHARS = set(ARABIC_LETTERS + DIGITS_ARABIC + DIGITS_WESTERN + PUNCTUATION)

def clean_arabic_text(text: str) -> str:
    """
    Normalizes Arabic handwriting annotations:
    1. Replaces control chars (\\t, \\n) with space.
    2. Strips diacritics / tashkeel (ً ٌ ٍ َ ُ ِ ّ ْ) and tatweel (ـ).
    3. Unifies Alef variants ([إأآٱ] -> ا).
    4. Unifies Taa Marbuta (ة -> ه) and Alef Maqsura (ى -> ي).
    5. Filters out non-Arabic / rare symbols.
    6. Collapses multiple spaces.
    """
    if not text:
        return ""
    text = text.replace('\t', ' ').replace('\n', ' ')
    text = re.sub(r'[\u064B-\u0652\u0670\u0640]', '', text)
    text = re.sub(r'[إأآٱ]', 'ا', text)
    text = re.sub(r'ة', 'ه', text)
    text = re.sub(r'ى', 'ي', text)
    text = ''.join(c for c in text if c in ALLOWED_CHARS)
    return re.sub(r'\s+', ' ', text).strip()

class CharVocab:
    """
    Character-level vocabulary for CTC-based Arabic Handwritten Text Recognition.
    
    Index 0 is strictly reserved for the CTC blank token '<blank>'.
    """
    BLANK_TOKEN = "<blank>"
    BLANK_IDX = 0
    UNK_TOKEN = "<unk>"

    def __init__(self, chars: List[str] = None):
        self.idx2char: Dict[int, str] = {self.BLANK_IDX: self.BLANK_TOKEN}
        self.char2idx: Dict[str, int] = {self.BLANK_TOKEN: self.BLANK_IDX}
        
        if chars:
            self._build_vocab(chars)

    def _build_vocab(self, chars: List[str]):
        """Populate vocabulary from a sorted list of unique characters."""
        # Ensure unique and sorted for deterministic mapping
        unique_chars = sorted(list(set(c for c in chars if c != self.BLANK_TOKEN)))
        
        # Add unknown token at index 1
        self.char2idx[self.UNK_TOKEN] = 1
        self.idx2char[1] = self.UNK_TOKEN
        
        for idx, char in enumerate(unique_chars, start=2):
            self.char2idx[char] = idx
            self.idx2char[idx] = char

    @classmethod
    def from_annotations(cls, annotations_path: str) -> "CharVocab":
        """Builds clean vocabulary by scanning normalized text transcriptions in annotations.json."""
        if not os.path.exists(annotations_path):
            raise FileNotFoundError(f"Annotations file not found: {annotations_path}")
            
        with open(annotations_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        unique_chars = set()
        for split_name in ["train", "val", "test"]:
            for page in data.get(split_name, []):
                for line in page.get("lines", []):
                    text = clean_arabic_text(line.get("text", ""))
                    if text:
                        unique_chars.update(text)
                    
        vocab = cls(sorted(list(unique_chars)))
        return vocab

    def encode(self, text: str) -> List[int]:
        """Convert a text string to a list of token indices."""
        unk_idx = self.char2idx.get(self.UNK_TOKEN, self.BLANK_IDX)
        return [self.char2idx.get(char, unk_idx) for char in text]

    def decode(self, indices: List[int]) -> str:
        """Simple index-to-char conversion ignoring blank and unk tokens."""
        chars = []
        for idx in indices:
            if idx in (self.BLANK_IDX, self.char2idx.get(self.UNK_TOKEN, -1)):
                continue
            chars.append(self.idx2char.get(idx, ""))
        return "".join(chars)

    def ctc_decode(self, indices: List[int]) -> str:
        """
        Greedy CTC decoding:
        1. Collapse consecutive identical tokens.
        2. Remove blank tokens (index 0).
        3. Convert remaining indices to string.
        """
        collapsed = []
        prev = None
        for idx in indices:
            if idx != prev:
                collapsed.append(idx)
                prev = idx
                
        # Remove blank and unk
        unk_idx = self.char2idx.get(self.UNK_TOKEN, -1)
        chars = [
            self.idx2char.get(idx, "")
            for idx in collapsed
            if idx != self.BLANK_IDX and idx != unk_idx
        ]
        return "".join(chars)

    def save(self, filepath: str):
        """Save vocabulary mapping to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = {
            "blank_idx": self.BLANK_IDX,
            "blank_token": self.BLANK_TOKEN,
            "unk_token": self.UNK_TOKEN,
            "vocab_size": len(self),
            "char2idx": self.char2idx,
            "idx2char": {str(k): v for k, v in self.idx2char.items()}
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "CharVocab":
        """Load vocabulary mapping from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        vocab = cls()
        vocab.char2idx = {k: int(v) for k, v in data["char2idx"].items()}
        vocab.idx2char = {int(k): v for k, v in data["idx2char"].items()}
        return vocab

    def __len__(self) -> int:
        return len(self.char2idx)

    def __repr__(self) -> str:
        return f"CharVocab(size={len(self)}, blank_idx={self.BLANK_IDX})"
