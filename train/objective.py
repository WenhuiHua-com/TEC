"""Single recovery pass; hard discrete forward and straight-through gradients."""
import torch
import torch.nn.functional as F


def recover_assignments(logits, assignment, erased):
    """Forward: one codeword per position. Backward: softmax surrogate only.

    Received assignments are preserved; only erased positions are predicted.
    This is not soft-codebook decoding and does not unroll APIR.
    """
    if logits.shape != assignment.shape or erased.shape != logits.shape[:2]:
        raise ValueError('Logits, assignments and erasure mask must align')
    if erased.dtype != torch.bool:
        raise ValueError('Erasure mask must be boolean')
    predicted = logits.argmax(-1)
    probs = logits.softmax(-1)
    hard = F.one_hot(predicted, logits.shape[-1]).to(probs.dtype)
    recovered = hard + (probs - probs.detach())
    return torch.where(erased[..., None], recovered, assignment), predicted


def distortion(reconstruction, images, metric):
    # Both image tensors are RGB in [0, 1]; LPIPS expects [-1, 1].
    return F.l1_loss(reconstruction, images) + 0.5 * metric(
        reconstruction, images, normalize=True
    ).mean()


def blur_reference(images):
    coords = torch.arange(-2, 3, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-0.5 * coords.square())
    kernel = kernel / kernel.sum()
    kernel = (kernel[:, None] * kernel[None, :]).expand(3, 1, 5, 5)
    return F.conv2d(F.pad(images, (2, 2, 2, 2), mode='reflect'), kernel, groups=3)


def forward_losses(model, images, metric, erasure_mask=None):
    tokenized = model.vqgan.differentiable_tokenize(images)
    ids = tokenized['indices']
    assignment = tokenized['one_hot']
    b, n = ids.shape
    erased = model.sample_erasure_mask(b, n, images.device) if erasure_mask is None else erasure_mask
    if erased.dtype != torch.bool or erased.shape != ids.shape or not erased.any():
        raise ValueError('Invalid erasure mask')

    context = assignment @ model.token_emb.word_embeddings.weight[:model.codebook_size]
    logits = model.predict_from_token_embeddings(context, erased)[:, 1:, :model.codebook_size]
    mixed, predicted = recover_assignments(logits, assignment, erased)
    recovery = model.vqgan.decode_token_latents(mixed @ model.vqgan.embed.weight).clamp(0, 1)
    ce = F.cross_entropy(logits[erased], ids.detach()[erased])
    rec_distortion = distortion(recovery, images, metric)
    receiver = rec_distortion + ce

    clean = model.vqgan.decode_token_latents(tokenized['token_latents']).clamp(0, 1)
    clean_distortion = distortion(clean, images, metric)
    numerator = (clean - images).abs().flatten(1).sum(1)
    denominator = (clean - blur_reference(images)).abs().flatten(1).sum(1)
    gcr = (numerator / (denominator + 1e-5)).mean()
    cdp_raw = tokenized['cdp_raw']
    source = clean_distortion + 0.1 * gcr + 5e-4 * cdp_raw
    return {
        'total': source + receiver, 'source': source, 'receiver': receiver,
        'clean_distortion': clean_distortion, 'recovery_distortion': rec_distortion,
        'token_ce': ce, 'gcr': gcr, 'cdp_raw': cdp_raw,
        'ids': ids, 'predicted': predicted, 'erased': erased,
        'recovery': recovery, 'mixed': mixed,
    }
