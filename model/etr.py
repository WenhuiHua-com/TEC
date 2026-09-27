# Adapted from MAGE (MIT); see THIRD_PARTY.md.
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import Mlp


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, return_attention=False):
        bsz, length, channels = x.shape
        qkv = self.qkv(x).reshape(bsz, length, 3, self.num_heads, channels // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        with torch.cuda.amp.autocast(enabled=False):
            attn = (q.float() @ k.float().transpose(-2, -1)) * self.scale
        attn = attn - torch.max(attn, dim=-1, keepdim=True)[0]
        attn = self.attn_drop(attn.softmax(dim=-1))
        if return_attention:
            return attn
        x = (attn @ v).transpose(1, 2).reshape(bsz, length, channels)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads, qkv_bias, qk_scale, attn_drop, drop)
        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x, return_attention=False):
        if return_attention:
            return self.attn(self.norm1(x), return_attention=True)
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class BertEmbeddings(nn.Module):
    def __init__(self, vocab_size, hidden_size, max_position_embeddings, dropout=0.1):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("position_ids", torch.arange(max_position_embeddings).expand((1, -1)))
        nn.init.normal_(self.word_embeddings.weight, std=0.02)
        nn.init.normal_(self.position_embeddings.weight, std=0.02)

    def forward(self, input_ids):
        return self.forward_from_word_embeddings(self.word_embeddings(input_ids))

    def forward_from_word_embeddings(self, word_embeddings):
        """Share position, normalization and dropout for index and joint paths."""
        seq_length = word_embeddings.size(1)
        if seq_length > self.position_ids.size(1):
            raise ValueError("Sequence exceeds positional embedding capacity")
        embeddings = word_embeddings + self.position_embeddings(self.position_ids[:, :seq_length])
        return self.dropout(self.LayerNorm(embeddings))


class MlmLayer(nn.Module):
    def __init__(self, feat_emb_dim, word_emb_dim, vocab_size):
        super().__init__()
        self.fc = nn.Linear(feat_emb_dim, word_emb_dim)
        self.gelu = nn.GELU()
        self.ln = nn.LayerNorm(word_emb_dim)
        self.bias = nn.Parameter(torch.zeros(1, 1, vocab_size))

    def forward(self, x, word_embeddings):
        hidden = self.ln(self.gelu(self.fc(x)))
        return torch.matmul(hidden, word_embeddings.transpose(0, 1)) + self.bias


class ErasureTokenRecoveryTransformer(nn.Module):
    """Transformer for erasure-aware semantic token recovery.

    Attribute names are kept checkpoint-compatible with the original training
    code. Public methods use ETR task terminology.
    """

    def __init__(
        self,
        tokenizer,
        img_size=256,
        patch_size=16,
        codebook_size=1024,
        embed_dim=768,
        depth=12,
        num_heads=12,
        decoder_embed_dim=768,
        decoder_depth=8,
        decoder_num_heads=16,
        mlp_ratio=4.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        semantic_seq_len=256,
    ):
        super().__init__()
        self.vqgan = tokenizer
        self.codebook_size = int(codebook_size)
        vocab_size = self.codebook_size + 1000 + 1
        self.fake_class_label = self.codebook_size + 1100 - 1024
        self.mask_token_label = vocab_size - 1
        self.semantic_seq_len = int(semantic_seq_len)
        num_patches = self.semantic_seq_len
        dropout_rate = 0.1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)
        self.token_emb = BertEmbeddings(vocab_size, embed_dim, num_patches + 1, dropout=dropout_rate)
        self.blocks = nn.ModuleList(
            [
                Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer, drop=dropout_rate, attn_drop=dropout_rate)
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.pad_with_cls_token = True
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)
        self.decoder_pos_embed_learned = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList(
            [
                Block(
                    decoder_embed_dim,
                    decoder_num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                    drop=dropout_rate,
                    attn_drop=dropout_rate,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * 3, bias=True)
        self.mlm_layer = MlmLayer(decoder_embed_dim, embed_dim, vocab_size)
        self.initialize_weights()

    def initialize_weights(self):
        pos_grid = int((self.pos_embed.shape[1] - 1) ** 0.5)
        self.pos_embed.data.copy_(torch.from_numpy(get_2d_sincos_pos_embed(self.pos_embed.shape[-1], pos_grid, cls_token=True)).float().unsqueeze(0))
        self.decoder_pos_embed.data.copy_(
            torch.from_numpy(get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], pos_grid, cls_token=True)).float().unsqueeze(0)
        )
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.decoder_pos_embed_learned, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def forward_decoder(self, x, token_drop_mask, token_all_mask):
        x = self.decoder_embed(x)
        if self.pad_with_cls_token:
            mask_tokens = x[:, 0:1].repeat(1, token_all_mask.shape[1], 1)
        else:
            mask_tokens = self.mask_token.repeat(token_all_mask.shape[0], token_all_mask.shape[1], 1)
        x_after_pad = mask_tokens.clone()
        x_after_pad[(1 - token_drop_mask).nonzero(as_tuple=True)] = x.reshape(x.shape[0] * x.shape[1], x.shape[2])
        x_after_pad = torch.where(token_all_mask.unsqueeze(-1).bool(), mask_tokens, x_after_pad)
        x = x_after_pad + self.decoder_pos_embed_learned
        for block in self.decoder_blocks:
            x = block(x)
        x = self.decoder_norm(x)
        return self.mlm_layer(x, self.token_emb.word_embeddings.weight.data.detach())

    def predict_missing_tokens(self, token_indices, token_all_mask):
        bsz = token_indices.size(0)
        token_indices_input = torch.cat([torch.zeros(bsz, 1, device=token_indices.device), token_indices], dim=1)
        token_indices_input[:, 0] = self.fake_class_label
        token_indices_input = token_indices_input.long()
        token_drop_mask = token_indices_input == self.mask_token_label
        token_all_mask = torch.cat([torch.zeros(bsz, 1, device=token_indices.device).bool(), token_all_mask.bool()], dim=1)
        input_embeddings = self.token_emb(token_indices_input)
        keep = 1 - token_drop_mask.float()
        x = input_embeddings[keep.nonzero(as_tuple=True)].reshape(bsz, -1, input_embeddings.shape[-1])
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.forward_decoder(x, token_drop_mask.float(), token_all_mask.float())

    def predict_from_token_embeddings(self, token_embeddings, erasure_mask):
        """Differentiable counterpart of the same masked-index inference path."""
        bsz, seq_len, emb_dim = token_embeddings.shape
        if erasure_mask.shape != (bsz, seq_len) or erasure_mask.dtype != torch.bool:
            raise ValueError("Expected a matching boolean erasure mask")
        counts = erasure_mask.sum(1)
        if not torch.equal(counts, counts[:1].expand_as(counts)):
            raise ValueError("Each batch item must have the same number of erased tokens")
        class_ids = torch.full((bsz, 1), self.fake_class_label,
                               dtype=torch.long, device=token_embeddings.device)
        cls_embedding = self.token_emb.word_embeddings(class_ids)
        mask_ids = torch.full((bsz, seq_len), self.mask_token_label,
                              dtype=torch.long, device=token_embeddings.device)
        mask_embeddings = self.token_emb.word_embeddings(mask_ids)
        inputs = torch.where(erasure_mask[..., None], mask_embeddings, token_embeddings)
        inputs = self.token_emb.forward_from_word_embeddings(torch.cat([cls_embedding, inputs], 1))
        mask = torch.cat([torch.zeros(bsz, 1, device=inputs.device), erasure_mask.float()], 1)
        x = inputs[(1 - mask).nonzero(as_tuple=True)].reshape(bsz, -1, emb_dim)
        for block in self.blocks:
            x = block(x)
        return self.forward_decoder(self.norm(x), mask, mask)

    def sample_erasure_mask(self, batch_size, seq_len, device):
        # Training protocol: one shared rate per batch, exact ceil(N * pe) erasures.
        drop_rate = float(np.random.choice([0.4, 0.6, 0.8]))
        num_dropped = int(np.ceil(seq_len * drop_rate))
        while True:
            noise = torch.rand(batch_size, seq_len, device=device)
            sorted_noise, _ = torch.sort(noise, dim=1)
            erased = noise <= sorted_noise[:, num_dropped - 1:num_dropped]
            if erased.sum() == batch_size * num_dropped:
                return erased
