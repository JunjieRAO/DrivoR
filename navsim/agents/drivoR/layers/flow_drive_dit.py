import math
import torch
import torch.nn as nn


def modulate(x, shift, scale, only_first=False):
    if only_first:
        x_first, x_rest = x[:, :1], x[:, 1:]
        x = torch.cat(
            [x_first * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), x_rest], dim=1
        )
    else:
        x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    return x


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


def modulate_per_token(x, shift, scale):
    return x * (1 + scale) + shift


class DiTBlock(nn.Module):
    """
    Mode-isolated DiT block for flattened trajectory tokens:
    each trajectory token is conditioned on its own per-token embedding (time + ego + goal)
    and attends to shared visual scene memory via adaLN residual Cross-Attention,
    without cross-candidate Self-Attention (eliminating multi-query noise averaging/collapse).
    """

    def __init__(self, dim=192, heads=6, dropout=0.1, mlp_ratio=4.0):
        super().__init__()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.mlp1 = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, dim),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 9 * dim, bias=True)
        )
        self.norm3 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.norm4 = nn.LayerNorm(dim)
        self.mlp2 = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, dim),
        )

    def forward(self, x, cross_c, token_cond, key_padding_mask):
        # x: (B, K, D) - K isolated flattened trajectory tokens (K=1 in FM training/NFT, K=64 in rollout)
        # cross_c: (B, N, D) - shared visual scene memory
        # token_cond: (B, K, D) - per-token conditioning (timestep + ego + goal)
        # key_padding_mask: (B, N) - mask for cross attention

        mask = ~key_padding_mask.unsqueeze(-1)
        valid_counts = mask.sum(dim=1).clamp(min=1)
        mean_valid = (cross_c * mask).sum(dim=1) / valid_counts  # (B, D)
        c_final = token_cond + mean_valid[:, None, :]  # (B, K, D)

        (
            shift_mlp1,
            scale_mlp1,
            gate_mlp1,
            shift_ca,
            scale_ca,
            gate_ca,
            shift_mlp2,
            scale_mlp2,
            gate_mlp2,
        ) = self.adaLN_modulation(c_final).chunk(9, dim=-1)

        modulated_x = modulate_per_token(self.norm1(x), shift_mlp1, scale_mlp1)
        x = x + gate_mlp1 * self.mlp1(modulated_x)

        modulated_x = modulate_per_token(self.norm3(x), shift_ca, scale_ca)
        x = (
            x
            + gate_ca
            * self.cross_attn(
                modulated_x, cross_c, cross_c, key_padding_mask=key_padding_mask
            )[0]
        )

        modulated_x = modulate_per_token(self.norm4(x), shift_mlp2, scale_mlp2)
        x = x + gate_mlp2 * self.mlp2(modulated_x)
        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT with per-token adaLN modulation.
    """

    def __init__(self, hidden_size, output_size):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size)
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 4, bias=True),
            nn.GELU(approximate="tanh"),
            nn.LayerNorm(hidden_size * 4),
            nn.Linear(hidden_size * 4, output_size, bias=True),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, token_cond):
        shift, scale = self.adaLN_modulation(token_cond).chunk(2, dim=-1)
        x = modulate_per_token(self.norm_final(x), shift, scale)
        x = self.proj(x)
        return x


class DiT(nn.Module):
    def __init__(
        self,
        n_blocks,
        input_dim,
        hidden_dim=256,
        heads=8,
        dropout=0.1,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.preproj = nn.Sequential(
            nn.Linear(input_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_dim, heads, dropout, mlp_ratio) for i in range(n_blocks)]
        )
        self.final_layer = FinalLayer(hidden_dim, input_dim)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

    def forward(self, sample, timestep, global_cond, ego_cond, goal_cond):
        """
        Forward pass of goal-conditioned mode-isolated flattened DiT.
        sample: (B, K, input_dim) -> K flattened noisy trajectories per scene (any K >= 1)
        timestep: (B,) or (B, K)
        global_cond: {"encoding": (B, N, D), "mask": (B, N)} -> shared visual memory
        ego_cond: (B, D) -> ego kinematics + driving command embedding
        goal_cond: (B, K, D) -> per-candidate 4s goal pose embedding
        """
        B, K, _ = sample.shape
        if goal_cond.shape[:2] != (B, K):
            raise ValueError(
                f"Expected goal_cond shape ({B}, {K}, D), received {tuple(goal_cond.shape)}"
            )

        x = self.preproj(sample) + ego_cond[:, None, :] + goal_cond  # (B, K, D)

        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor(
                [timesteps], dtype=torch.long, device=sample.device
            )
        elif torch.is_tensor(timesteps) and timesteps.ndim == 0:
            timesteps = timesteps[None].to(sample.device)
        if timesteps.ndim == 1:
            time_emb = self.t_embedder(timesteps.expand(B).reshape(B))[:, None, :]
        elif timesteps.ndim == 2:
            time_emb = self.t_embedder(timesteps.expand(B, K).reshape(B * K)).reshape(B, K, -1)
        else:
            raise ValueError(f"Unexpected timestep shape {tuple(timesteps.shape)}")

        token_cond = time_emb + ego_cond[:, None, :] + goal_cond  # (B, K, D)

        for block in self.blocks:
            x = block(x, global_cond["encoding"], token_cond, global_cond["mask"])

        x = self.final_layer(x, token_cond)
        return x
