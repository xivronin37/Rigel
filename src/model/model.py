
import os
import math

import torch
import torch.nn as nn

VOCAB_SIZE = 4099

EMBED_DIM = 384
NUM_HEADS = 6
NUM_LAYERS = 16
HIDDEN_DIM = 1536
MAX_SEQ_LEN = 512

BOS_ID = 4096
EOS_ID = 4097
PAD_ID = 4098


class TokenEmbedding(nn.Module):
    def __init__(
        self,
        vocabSize=VOCAB_SIZE,
        embedDim=EMBED_DIM,
        maxLen=MAX_SEQ_LEN
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocabSize,
            embedDim,
            padding_idx=PAD_ID
        )

        self.posEmbed = nn.Embedding(maxLen, embedDim)

    def forward(self, tokens):
        B, T = tokens.shape

        positions = torch.arange(T, device=tokens.device)

        return (
            self.embedding(tokens)
            + self.posEmbed(positions).unsqueeze(0)
        )

class SelfAttention(nn.Module):
    def __init__(
        self,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS
    ):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by number of heads."
            )

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.output = nn.Linear(embed_dim, embed_dim)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x):
        B, T, D = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / self.scale

        mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool),
            diagonal=1
        )

        scores = scores.masked_fill(mask, float("-inf"))

        attentionWeights = torch.softmax(scores, dim=-1)

        output = attentionWeights @ V

        output = output.transpose(1, 2).contiguous()
        output = output.view(B, T, D)

        return self.output(output)

class FeedForward(nn.Module):
    def __init__(
        self,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim)
        )

    def forward(self, x):
        return self.network(x)

class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_heads=NUM_HEADS
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = SelfAttention(
            embed_dim,
            num_heads
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.feedForward = FeedForward(
            embed_dim,
            hidden_dim
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.feedForward(self.norm2(x))

        return x


class Rigel(nn.Module):
    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        max_seq_len=MAX_SEQ_LEN,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS
    ):
        super().__init__()

        self.max_seq_len = max_seq_len

        self.embeddings = TokenEmbedding(
            vocab_size,
            embed_dim,
            max_seq_len
        )

        self.blocks = nn.Sequential(*[
            TransformerBlock(
                embed_dim,
                hidden_dim,
                num_heads
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embed_dim)

        self.output = nn.Linear(
            embed_dim,
            vocab_size
        )

    def forward(self, tokens):
        if tokens.size(1) > self.max_seq_len:
            raise ValueError("Input exceeds maximum sequence length.")

        x = self.embeddings(tokens)
        x = self.blocks(x)
        x = self.final_norm(x)

        return self.output(x)

    def loadModel(self, path, device="cpu"):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Checkpoint does not exist: {path}"
            )

        print("Loading progress...")

        state = torch.load(
            path,
            map_location=device,
            weights_only=True
        )

        self.load_state_dict(state)

        print("Loaded.")


@torch.no_grad()
def generate(
    model,
    tokens,
    maxNewTokens=100,
    temperature=1.0,
    eos=EOS_ID,
    argmax=False,
    top_k=None
):
    if temperature <= 0: raise ValueError("Temperature must be positive.")

    model.eval()

    for _ in range(maxNewTokens):
        context = tokens[:, -model.max_seq_len:]

        logits = model(context)
        logits = logits[:, -1, :]
        logits = logits / temperature

        logits[:, BOS_ID] = float("-inf")
        logits[:, PAD_ID] = float("-inf")

        if top_k is not None:
            k = min(top_k, logits.size(-1))

            if k < 1:
                raise ValueError("top_k must be positive.")

            values, _ = torch.topk(logits, k, dim=-1)
            threshold = values[:, -1].unsqueeze(-1)

            logits[logits < threshold] = float("-inf")

        if argmax:
            next_token = torch.argmax(
                logits, dim=-1, keepdim=True
            )
        else:
            probabilities = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(
                probabilities, num_samples=1
            )

        tokens = torch.cat([tokens, next_token], dim=1)

        if next_token.item() == eos: break

    return tokens
