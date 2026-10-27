from typing import List, Tuple, Dict, Any

try:
    from rapidfuzz.distance import Levenshtein
    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False

def _levenshtein_distance_fallback(seq1, seq2) -> int:
    """Pure-Python Levenshtein distance fallback implementation."""
    size_x = len(seq1) + 1
    size_y = len(seq2) + 1
    matrix = [[0] * size_y for _ in range(size_x)]
    for x in range(size_x):
        matrix[x][0] = x
    for y in range(size_y):
        matrix[0][y] = y

    for x in range(1, size_x):
        for y in range(1, size_y):
            if seq1[x - 1] == seq2[y - 1]:
                matrix[x][y] = matrix[x - 1][y - 1]
            else:
                matrix[x][y] = min(
                    matrix[x - 1][y] + 1,      # deletion
                    matrix[x][y - 1] + 1,      # insertion
                    matrix[x - 1][y - 1] + 1   # substitution
                )
    return matrix[size_x - 1][size_y - 1]

def edit_distance(seq1, seq2) -> int:
    """Calculates Levenshtein distance between two sequences (chars or word tokens)."""
    if _HAS_RAPIDFUZZ:
        return Levenshtein.distance(seq1, seq2)
    return _levenshtein_distance_fallback(seq1, seq2)

def compute_cer(pred: str, target: str) -> float:
    """Character Error Rate for an individual sample."""
    target_len = len(target)
    if target_len == 0:
        return 0.0 if len(pred) == 0 else 1.0
    dist = edit_distance(pred, target)
    return dist / target_len

def compute_wer(pred: str, target: str) -> float:
    """Word Error Rate for an individual sample."""
    pred_words = pred.strip().split()
    target_words = target.strip().split()
    target_len = len(target_words)
    if target_len == 0:
        return 0.0 if len(pred_words) == 0 else 1.0
    dist = edit_distance(pred_words, target_words)
    return dist / target_len

def compute_exact_match(pred: str, target: str) -> float:
    """Exact match accuracy: 1.0 if identical (ignoring leading/trailing whitespace), else 0.0."""
    return 1.0 if pred.strip() == target.strip() else 0.0

class MetricTracker:
    """
    Tracks and accumulates loss, CER, WER, and Exact Match across batches.
    Provides running averages during training/eval, as well as final dataset totals.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.total_loss = 0.0
        self.total_loss_batches = 0
        
        self.total_char_edits = 0
        self.total_chars_gt = 0
        
        self.total_word_edits = 0
        self.total_words_gt = 0
        
        self.total_exact_matches = 0
        self.total_samples = 0

    def update(self, loss: float = None, preds: List[str] = None, targets: List[str] = None):
        """Update tracker with batch loss and/or predictions."""
        if loss is not None:
            self.total_loss += float(loss)
            self.total_loss_batches += 1

        if preds is not None and targets is not None:
            for pred, target in zip(preds, targets):
                self.total_samples += 1
                
                # CER accumulator
                char_dist = edit_distance(pred, target)
                self.total_char_edits += char_dist
                self.total_chars_gt += len(target)
                
                # WER accumulator
                pred_words = pred.strip().split()
                target_words = target.strip().split()
                word_dist = edit_distance(pred_words, target_words)
                self.total_word_edits += word_dist
                self.total_words_gt += len(target_words)
                
                # Exact match
                if pred.strip() == target.strip():
                    self.total_exact_matches += 1

    @property
    def avg_loss(self) -> float:
        return self.total_loss / max(1, self.total_loss_batches)

    @property
    def cer(self) -> float:
        if self.total_chars_gt == 0:
            return 0.0
        return self.total_char_edits / self.total_chars_gt

    @property
    def wer(self) -> float:
        if self.total_words_gt == 0:
            return 0.0
        return self.total_word_edits / self.total_words_gt

    @property
    def exact_match(self) -> float:
        if self.total_samples == 0:
            return 0.0
        return self.total_exact_matches / self.total_samples

    def get_summary(self) -> Dict[str, float]:
        """Returns rounded summary metrics as dictionary."""
        return {
            "loss": round(self.avg_loss, 4),
            "cer": round(self.cer, 4),
            "cer_percent": round(self.cer * 100, 2),
            "wer": round(self.wer, 4),
            "wer_percent": round(self.wer * 100, 2),
            "exact_match": round(self.exact_match, 4),
            "exact_match_percent": round(self.exact_match * 100, 2),
            "total_samples": self.total_samples
        }
