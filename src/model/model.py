import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

BASE_VOCAB_SIZE = 8192
ACTUAL_VOCAB_SIZE = BASE_VOCAB_SIZE + 3
PADDED_VOCAB_SIZE = 8256
VOCAB_SIZE = ACTUAL_VOCAB_SIZE

EMBED_DIM = 768
NUM_HEADS = 12
NUM_LAYERS = 16
HIDDEN_DIM = 2048
MAX_SEQ_LEN = 1024

BOS_ID = BASE_VOCAB_SIZE
EOS_ID = BASE_VOCAB_SIZE + 1
PAD_ID = BASE_VOCAB_SIZE + 2

def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    cos = torch.cos(angles).repeat_interleave(2, dim=-1)
    sin = torch.sin(angles).repeat_interleave(2, dim=-1)
    return cos, sin

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0) -> torch.Tensor:
    # x: (B, num_heads, T, head_dim)
    T = x.size(2)
    cos = cos[offset : offset + T].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    sin = sin[offset : offset + T].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)

    x1 = x[..., 0::2]
    x2 = x[..., 1::2]

    rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return x * cos + rotated * sin

class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, num_heads=NUM_HEADS):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("Embedding dimension must be divisible by number of heads.")

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.output = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, D = x.shape

        qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim)
        Q, K, V = qkv.unbind(dim=2)

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        offset = 0 if kv_cache is None else kv_cache[0].size(2)
        Q = apply_rope(Q, cos, sin, offset=offset)
        K = apply_rope(K, cos, sin, offset=offset)

        if kv_cache is not None:
            K = torch.cat([kv_cache[0], K], dim=2)
            V = torch.cat([kv_cache[1], V], dim=2)
        new_cache = (K, V)


        if x.device.type == "cuda":
            if offset == 0:
                out = F.scaled_dot_product_attention(
                    Q,
                    K,
                    V,
                    is_causal=True
                )
            elif T == 1:
                out = F.scaled_dot_product_attention(
                    Q,
                    K,
                    V,
                    is_causal=False
                )
            else:
                causal_mask = torch.ones(
                    (T, K.size(2)),
                    device=x.device,
                    dtype=torch.bool
                ).tril(diagonal=offset)
                out = F.scaled_dot_product_attention(
                    Q,
                    K,
                    V,
                    attn_mask=causal_mask
                )
        else:
            scores = (Q @ K.transpose(-2, -1)) / self.scale
            if T > 1:
                S = K.size(2)
                mask = torch.ones(
                    (T, S),
                    device=x.device,
                    dtype=torch.bool
                ).triu(diagonal=S - T + 1)
                scores = scores.masked_fill(mask, float("-inf"))
            attn_weights = torch.softmax(scores, dim=-1)
            out = attn_weights @ V

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.output(out), new_cache

class SwiGLUFeedForward(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.gate_up = nn.Linear(embed_dim, 2 * hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, embed_dim, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS):
        super().__init__()
        self.norm1 = nn.RMSNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.RMSNorm(embed_dim)
        self.feedForward = SwiGLUFeedForward(embed_dim, hidden_dim)

    def forward(self, x, cos, sin, kv_cache=None):
        attn_out, new_cache = self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.feedForward(self.norm2(x))
        return x, new_cache

class Rigel(nn.Module):
    def __init__(
        self,
        vocab_size=ACTUAL_VOCAB_SIZE,
        padded_vocab_size=PADDED_VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        max_seq_len=MAX_SEQ_LEN,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS
    ):
        super().__init__()
        if vocab_size > padded_vocab_size:
            raise ValueError("Padded vocabulary must cover the actual vocabulary.")
        if PAD_ID >= vocab_size:
            raise ValueError("Actual vocabulary must contain the special tokens.")

        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.padded_vocab_size = padded_vocab_size

        self.embeddings = nn.Embedding(
            padded_vocab_size,
            embed_dim,
            padding_idx=PAD_ID
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, hidden_dim, num_heads)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.RMSNorm(embed_dim)
        self.output = nn.Linear(embed_dim, padded_vocab_size, bias=False)

        cos, sin = precompute_rope_freqs(
            embed_dim // num_heads, max_seq_len
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        self.output.weight = self.embeddings.weight

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(self, tokens, kv_caches=None):
        past_len = (
            0
            if not kv_caches or kv_caches[0] is None
            else kv_caches[0][0].size(2)
        )
        if past_len + tokens.size(1) > self.max_seq_len:
            raise ValueError("Input exceeds maximum sequence length.")

        x = self.embeddings(tokens)
        new_caches = [] if kv_caches is not None else None

        for i, block in enumerate(self.blocks):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x, updated_cache = block(
                x,
                self.rope_cos,
                self.rope_sin,
                kv_cache=layer_cache
            )
            if new_caches is not None:
                new_caches.append(updated_cache)

        x = self.final_norm(x)
        logits = self.output(x)
        if self.vocab_size < self.padded_vocab_size:
            logits[..., self.vocab_size:] = float("-inf")

        if new_caches is not None:
            return logits, new_caches
        return logits
    
    def loadModel(self, path, device="cpu"):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")

        print("Loading progress...")
        state = torch.load(path, map_location=device, weights_only=True)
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
    top_k=None,
    repetition_penalty=1.15,
    penalty_window=128
):
    if temperature <= 0: raise ValueError("Temperature must be positive.")
    if repetition_penalty <= 0: raise ValueError("Repetition penalty must be positive.")
    if tokens.size(0) != 1: raise ValueError("Generation currently supports batch size 1.")

    model.eval()
    device_type = tokens.device.type

    with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=device_type in ("cuda", "xpu")):
        context = tokens[:, -model.max_seq_len:]
        logits, kv_caches = model(context, kv_caches=[None] * len(model.blocks))

        for _ in range(maxNewTokens):
            step_logits = logits[:, -1, :].clone()

            if repetition_penalty != 1.0:
                recent_tokens = tokens[:, -penalty_window:]
                score = torch.gather(step_logits, 1, recent_tokens)
                score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
                step_logits.scatter_(1, recent_tokens, score)

            step_logits = step_logits / temperature
            step_logits[:, BOS_ID] = float("-inf")
            step_logits[:, PAD_ID] = float("-inf")

            if top_k is not None:
                k = min(top_k, step_logits.size(-1))
                if k < 1:
                    raise ValueError("top_k must be positive.")
                values, _ = torch.topk(step_logits, k, dim=-1)
                threshold = values[:, -1].unsqueeze(-1)
                step_logits[step_logits < threshold] = float("-inf")

            if argmax:
                next_token = torch.argmax(step_logits, dim=-1, keepdim=True)
            else:
                probabilities = torch.softmax(step_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)

            tokens = torch.cat([tokens, next_token], dim=1)

            if next_token.item() == eos: break

            if kv_caches[0][0].size(2) >= model.max_seq_len:
                context = tokens[:, -(model.max_seq_len - 128):]
                logits, kv_caches = model(
                    context,
                    kv_caches=[None] * len(model.blocks)
                )
            else:
                logits, kv_caches = model(
                    next_token,
                    kv_caches=kv_caches
                )

    return tokens
