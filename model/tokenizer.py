"""Native 16 x 16 DGDR tokenizer. No initialization checkpoint is required."""
import torch
from torch import nn
import torch.nn.functional as F
from .backbone import Encoder, Decoder


class DGDRTokenizer(nn.Module):
    grid = 16
    token_count = 256
    codebook_size = 1024
    embed_dim = 256

    def __init__(self):
        super().__init__()
        config = dict(double_z=False, z_channels=256, resolution=256,
                      in_channels=3, out_ch=3, ch=128,
                      ch_mult=[1, 1, 2, 2, 4], num_res_blocks=2,
                      attn_resolutions=[16], dropout=0.0)
        self.encoder = Encoder(**config)
        self.decoder = Decoder(**config)
        self.embed = nn.Embedding(self.codebook_size, self.embed_dim)
        self.proj = nn.Conv2d(self.embed_dim, self.codebook_size, 1)

    def differentiable_tokenize(self, images):
        """Hard Gumbel codewords in the forward pass; soft surrogate gradients."""
        logits = self.proj(self.encoder(images))
        one_hot = F.gumbel_softmax(logits, tau=0.9, dim=1, hard=True)
        quantized = torch.einsum("b n h w, n d -> b d h w", one_hot, self.embed.weight)
        probs = F.softmax(logits, dim=1).mean(dim=(0, 2, 3))
        cdp_raw = torch.sum(probs * torch.log(probs * self.codebook_size + 1e-10))
        return {
            "indices": one_hot.argmax(1).reshape(images.shape[0], -1),
            "one_hot": one_hot.flatten(2).transpose(1, 2).contiguous(),
            "token_latents": quantized.flatten(2).transpose(1, 2).contiguous(),
            "cdp_raw": cdp_raw,
        }

    def decode_token_latents(self, token_latents):
        # Training must not pass through the no_grad inference methods below.
        if token_latents.shape[1:] != (self.token_count, self.embed_dim):
            raise ValueError("Expected [B,256,256] codebook vectors")
        z = token_latents.transpose(1, 2).reshape(-1, self.embed_dim, self.grid, self.grid)
        return self.decoder(z.contiguous())

    @torch.no_grad()
    def encode_indices(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, 256, 256):
            raise ValueError("Expected RGB images shaped [B,3,256,256]")
        return self.proj(self.encoder(images)).argmax(1).reshape(images.shape[0], 256)

    @torch.no_grad()
    def decode_indices(self, indices):
        if indices.ndim != 2 or indices.shape[1] != self.token_count:
            raise ValueError("Expected [B,256] token IDs")
        if torch.any(indices < 0) or torch.any(indices >= self.codebook_size):
            raise ValueError("Cannot decode MASK or out-of-codebook IDs")
        quantized = self.embed(indices.long()).view(-1, 16, 16, 256)
        return self.decoder(quantized.permute(0, 3, 1, 2).contiguous())

    @torch.no_grad()
    def forward(self, images):
        return self.decode_indices(self.encode_indices(images)).clamp(0, 1)
