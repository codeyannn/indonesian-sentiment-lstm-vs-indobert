"""LSTM classification architecture with packed sequences and explicit dropout."""

# Import PyTorch neural network modules and packed sequence helpers
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class LSTMClassifier(nn.Module):
    """Single-layer (or multi-layer) LSTM classifier using packed sequences and explicit dropout."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_classes: int = 2,
        dropout: float = 0.3,
        padding_idx: int = 0,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # Trainable embedding lookup layer initialized from scratch
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)

        # Explicit dropout after embedding (ensures dropout works even for 1-layer LSTM)
        self.embed_dropout = nn.Dropout(p=dropout)

        # Core LSTM recurrent layer
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )

        # Explicit dropout before final linear classification head
        self.head_dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_dim * self.num_directions, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # Lookup embeddings: [batch_size, seq_len, embed_dim]
        embeds = self.embed_dropout(self.embedding(input_ids))

        # Pack padded sequences so <pad> tokens never update LSTM cell/hidden states
        packed = pack_padded_sequence(
            embeds,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (h_n, _) = self.lstm(packed)

        # Extract final hidden state from the last layer
        if self.bidirectional:
            # Concatenate final forward and backward hidden states
            final_hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            final_hidden = h_n[-1]

        # Apply head dropout and project to class logits
        logits = self.fc(self.head_dropout(final_hidden))
        return logits


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for any PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}
