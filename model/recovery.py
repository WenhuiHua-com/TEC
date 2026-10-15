"""Locked fixed-decision recovery and APIR inference rules. Batch size: one image."""
import math
import numpy as np
import torch
import torch.nn.functional as F

def mask_by_random_topk(mask_len, probs, temperature=1.0):
    mask_len = mask_len.squeeze()
    confidence = torch.log(probs) + torch.tensor(
        temperature * np.random.gumbel(size=probs.shape),
        device=probs.device,
        dtype=probs.dtype,
    )
    sorted_confidence, _ = torch.sort(confidence, dim=-1)
    cutoff = sorted_confidence[:, mask_len.long() - 1 : mask_len.long()]
    return confidence <= cutoff



@torch.no_grad()
def recover_classic(model,indices,num_erased,num_iter=5,choice_temperature=4.5):
    if num_erased==0:return indices.clone()
    token_indices=indices.clone()
    for step in range(int(num_iter)):
        current=token_indices.clone()
        unknown=current==model.mask_token_label
        logits=model.predict_missing_tokens(token_indices,unknown)[:,1:,:model.codebook_size]
        sampled=torch.distributions.Categorical(logits=logits).sample()
        sampled=torch.where(unknown,sampled,current)
        # Last model prediction is the output, not the next-iteration input mask.
        if step==int(num_iter)-1:return sampled
        ratio=float(step+1)/float(num_iter)
        probs=F.softmax(logits,dim=-1)
        selected=probs.gather(-1,sampled.unsqueeze(-1)).squeeze(-1)
        selected=torch.where(unknown,selected.double(),float('inf')).float()
        remaining=unknown.sum(dim=-1,keepdim=True).float()
        length=torch.floor(torch.tensor(num_erased*np.cos(math.pi/2*ratio),device=probs.device))
        length=torch.maximum(torch.tensor(1.,device=probs.device),torch.minimum(remaining-1,length))
        masking=mask_by_random_topk(length[0],selected,choice_temperature*(1-ratio))
        token_indices=torch.where(masking,model.mask_token_label,sampled)
    raise RuntimeError('Invalid iteration count')

def recover_apir(model, erased_indices, num_erased, num_iter=5,
                                eta=0.5, temperature=1.0):
    """Fixed-parameter APIR used to test a minimal paper formulation.

    The procedure retains the three mechanisms that distinguish APIR from
    fixed-decision recovery: soft beliefs over every initially erased position, provisional
    context that never becomes a fixed decoder decision, and one final MAP
    decision.  It deliberately removes AFEIR's adaptive temperature and
    stochastic exploration so that the whole rule is specified by fixed
    ``eta`` and ``temperature``.

    Args:
        model: ETR exposing predict_missing_tokens / mask_token_label /
            codebook_size.
        erased_indices: [B, L] with erased positions set to mask_token_label.
        num_erased: number of erased positions per sample.
        num_iter: number of ETR forward passes.
        eta: fixed previous-belief/evidence fusion weight for rounds 2..T.
        temperature: fixed logit temperature for all rounds.
    """
    if num_erased == 0:
        return erased_indices
    if int(num_iter) < 1:
        raise ValueError("num_iter must be at least 1")
    if not 0.0 < float(eta) <= 1.0:
        raise ValueError("eta must be in (0, 1]")
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be positive")

    device = erased_indices.device
    B, L = erased_indices.shape
    K = int(model.codebook_size)
    mask_id = int(model.mask_token_label)
    log_K = math.log(K)

    # Received tokens remain immutable. Every initially erased position keeps
    # a full, revisable belief until the final MAP decision.
    received = erased_indices != mask_id
    erased = ~received
    log_q = torch.full((B, L, K), -log_K, device=device, dtype=torch.float32)
    safe_ids = erased_indices.clamp(max=K - 1)
    log_q_received = torch.full((B, L, K), float("-inf"), device=device)
    log_q_received.scatter_(-1, safe_ids.unsqueeze(-1), 0.0)
    log_q = torch.where(received.unsqueeze(-1), log_q_received, log_q)

    for step in range(int(num_iter)):
        # Context fraction: 0, 40%, 60%, 80%, 100% for T=5.  It is selected
        # from q but is never removed from the decoder prediction mask.
        # Round 1 has no previous prediction, including when T=1.
        # For T>1 the final ratio is already 1, so all positions are eligible.
        ratio = float(step + 1) / float(num_iter)
        n_ctx = 0 if step == 0 else int(math.ceil(num_erased * ratio))
        n_ctx = max(0, min(n_ctx, num_erased))

        log_q_max, provisional_ids = log_q.max(dim=-1)
        confidence = log_q_max.exp()
        if n_ctx > 0:
            erased_confidence = torch.where(
                erased, confidence, torch.tensor(-1.0, device=device)
            )
            _, context_indices = erased_confidence.topk(n_ctx, dim=-1)
            context_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
            context_mask.scatter_(1, context_indices, True)
            context_mask = context_mask & erased
        else:
            context_mask = torch.zeros(B, L, dtype=torch.bool, device=device)

        etr_input = torch.where(
            received,
            erased_indices,
            torch.where(
                context_mask,
                provisional_ids,
                torch.full_like(erased_indices, mask_id),
            ),
        )
        logits = model.predict_missing_tokens(etr_input, erased)[:, 1:, :K]
        log_r = F.log_softmax(logits / float(temperature), dim=-1)

        # Round 1 initializes q from evidence. Subsequent rounds use the
        # fixed log-domain geometric fusion q <- q^(1-eta) r^eta.
        if step == 0:
            log_q = torch.where(erased.unsqueeze(-1), log_r, log_q)
        else:
            log_q_new = (1.0 - float(eta)) * log_q + float(eta) * log_r
            log_q_new = log_q_new - torch.logsumexp(log_q_new, dim=-1, keepdim=True)
            log_q = torch.where(erased.unsqueeze(-1), log_q_new, log_q)

    _, result = log_q.max(dim=-1)
    result = torch.where(received, erased_indices, result)
    result[result == mask_id] = 0
    return result
