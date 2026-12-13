import torch
import torch.nn as nn
from typing import Dict, Any, List

class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network (CRNN) for Arabic Handwritten Text Recognition.
    
    Architecture Overview:
    1. CNN Feature Extractor: 
       - Multi-layer 2D Convolutions with Batch Normalization and Max-Pooling.
       - Extracts visual patterns, cursive strokes, diacritics, and subwords.
       - Downsamples height from 32 to 4 (8x reduction) and width by 4x.
    2. Map-to-Sequence:
       - Reshapes CNN feature maps into a 1D temporal sequence representation across width.
    3. 2-Layer Bidirectional LSTM:
       - Captures sequence dependencies and contextual transitions in both reading directions.
    4. Linear Classifier:
       - Projects recurrent hidden states to character class logits (including CTC blank at 0).
    """
    def __init__(self, vocab_size: int, img_height: int = 64, hidden_size: int = 256):
        super(CRNN, self).__init__()
        self.vocab_size = vocab_size
        self.img_height = img_height
        self.hidden_size = hidden_size
        
        # 1. 7-Layer VGG-Style CNN Visual Feature Extractor
        self.cnn = nn.Sequential(
            # Stage 1: (B, 1, H, W) -> (B, 64, H/2, W/2)
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Stage 2: (B, 64, H/2, W/2) -> (B, 128, H/4, W/4)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Stage 3: (B, 128, H/4, W/4) -> (B, 256, H/8, W/4) - Asymmetric pooling preserves sequence width
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            
            # Stage 4: (B, 256, H/8, W/4) -> (B, 512, H/16, W/4)
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        )
        
        # Calculate feature dimension entering the RNN
        # For img_height=64: 64 // 16 = 4. Channels = 512. Input size = 512 * 4 = 2048
        cnn_out_height = max(1, img_height // 16)
        cnn_out_channels = 512
        rnn_input_size = cnn_out_channels * cnn_out_height
        
        # 2. 2-Layer BiLSTM for Sequence Modeling
        self.rnn = nn.LSTM(
            input_size=rnn_input_size,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.2
        )
        
        # 3. Linear Character Classifier
        # Bidirectional doubles hidden units (256 * 2 = 512)
        self.linear = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor of shape (batch_size, 1, height=32, width)
        Returns:
            logits: Output logits of shape (batch_size, seq_len, vocab_size)
        """
        # Feature extraction
        conv = self.cnn(x) # (B, 256, 4, W')
        
        b, c, h, w = conv.size()
        # Reshape to sequence: flatten channels and height -> (B, C*H, W')
        conv = conv.view(b, c * h, w)
        # Permute to (B, seq_len=W', features=C*H)
        conv = conv.permute(0, 2, 1)
        
        # Sequence modeling
        rnn_out, _ = self.rnn(conv) # (B, seq_len, 512)
        
        # Classification
        logits = self.linear(rnn_out) # (B, seq_len, vocab_size)
        return logits

    def decode_greedy(self, logits: torch.Tensor, vocab) -> List[str]:
        """
        Greedy CTC decoding for a batch of logits.
        Args:
            logits: Tensor of shape (B, T, C)
            vocab: CharVocab instance
        Returns:
            List of decoded text strings.
        """
        preds = torch.argmax(logits, dim=-1).detach().cpu().numpy()
        decoded_texts = []
        for seq in preds:
            decoded_texts.append(vocab.ctc_decode(seq.tolist()))
        return decoded_texts

    def get_model_summary(self) -> Dict[str, Any]:
        """Calculates parameter counts and model size."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        non_trainable_params = total_params - trainable_params
        param_size_mb = sum(p.numel() * p.element_size() for p in self.parameters()) / (1024 * 1024)
        
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "non_trainable_params": non_trainable_params,
            "param_size_mb": round(param_size_mb, 2),
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "img_height": self.img_height
        }

    def print_summary(self):
        """Prints a clean, concise model overview."""
        info = self.get_model_summary()
        print("+" + "-" * 52 + "+")
        print("|{:^52}|".format("CRNN Architecture Summary"))
        print("+" + "-" * 52 + "+")
        print(f"|  Input Dimensions:     (1, {self.img_height}, W)                     |")
        print(f"|  CNN Feature Layers:   Conv2d + BatchNorm2d + MaxPool  |")
        print(f"|  Sequence Model:       2-Layer BiLSTM (hidden={self.hidden_size})     |")
        print(f"|  Vocab / Classes:      {self.vocab_size:<32}|")
        print(f"|  Total Parameters:     {info['total_params']:,} trainable".ljust(53) + "|")
        print(f"|  Trainable Parameters: {info['trainable_params']:,}".ljust(53) + "|")
        print(f"|  Model Memory Footprint: {info['param_size_mb']} MB".ljust(53) + "|")
        print("+" + "-" * 52 + "+")
