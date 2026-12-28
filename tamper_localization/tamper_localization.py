"""Spatial tamper localization utilities."""

import torch
import torch.nn.functional as F

def video_tensor_split_for_tamper(video_tensor, local_copy_f, local_copy_hw):
    """Split a video tensor into temporal and spatial blocks."""
    B, C, F, H, W = video_tensor.shape
    f_ch = C

    split_dim1 = torch.cat(
        torch.split(video_tensor, [f_ch] * (C // f_ch) if C % f_ch == 0 else [C], dim=1),
        dim=0
    )
    # (B*C, 1, F, H, W)

    split_dim1_list = split_dim1.reshape(
        f_ch * B,
        1,
        F // local_copy_f,
        local_copy_f,
        H,
        W
    ).chunk(local_copy_f, dim=3)
    split_dim1_list = [t.squeeze(3) for t in split_dim1_list]

    split_dim2 = torch.cat(split_dim1_list, dim=0)
    # (B*C*loc_f, 1, F//loc_f, H, W)

    split_dim2_list = split_dim2.reshape(
        f_ch * B * local_copy_f,
        1,
        F // local_copy_f,
        H // local_copy_hw,
        local_copy_hw,
        W
    ).chunk(local_copy_hw, dim=4)
    split_dim2_list = [t.squeeze(4) for t in split_dim2_list]

    split_dim3 = torch.cat(split_dim2_list, dim=0)
    # (B*C*loc_f*loc_hw, 1, F//loc_f, H//loc_hw, W)

    split_dim3_list = split_dim3.reshape(
        f_ch * B * local_copy_f * local_copy_hw,
        1,
        F // local_copy_f,
        H // local_copy_hw,
        W // local_copy_hw,
        local_copy_hw
    ).chunk(local_copy_hw, dim=5)
    split_dim3_list = [t.squeeze(5) for t in split_dim3_list]

    split_dim4 = torch.cat(split_dim3_list, dim=0)
    # (B*C*loc_f*loc_hw*loc_hw, 1, F//loc_f, H//loc_hw, W//loc_hw)

    return split_dim4

def tamper_localization(
    inverted_bits,
    template_bits,
    loc_threshold,
    hierarchical_level=3,
):
    """Create a hierarchical tamper mask from inverted and template bits."""
    B, C, F, H, W = inverted_bits.shape
    device = inverted_bits.device

    cmp_bits = (inverted_bits == template_bits).float()  # (B, C, F, H, W)

    video_mask_hierarchical = []
    loc_info = {}
    hierarchical_base = 2 ** (hierarchical_level - 1)  # = 4 when L=3

    for i in range(hierarchical_level):
        local_copy_now = hierarchical_base // (2 ** i)  # 4, 2, 1
        local_copy_f = local_copy_now
        local_copy_hw = local_copy_now

        # Pool agreement scores from coarse blocks toward full resolution.
        mga = torch.nn.functional.avg_pool3d(
            cmp_bits.mean(dim=1, keepdim=True),  # (B, 1, F, H, W)
            kernel_size=local_copy_f,
            stride=local_copy_f,
        )  # (B, 1, F//loc_f, H//loc_hw, W//loc_hw)
        mga = mga.squeeze(0).squeeze(0)  # (F//loc_f, H//loc_hw, W//loc_hw)

        loc_key = f'loc{local_copy_now}'
        loc_info[loc_key] = mga.clone()

        low = loc_threshold[loc_key][0]   # t_orig
        high = loc_threshold[loc_key][1]  # t_wm

        mga_ptb = mga.clone()
        # Preserve uncertain scores so finer hierarchy levels can vote on them.
        mga_ptb[mga < low] = 0.0
        mga_ptb[mga > high] = 1.0

        # mga_ptb: (F//loc_f, H//loc_hw, W//loc_hw)
        # Broadcast each block score back to its covered latent cells.
        mga_ptb = mga_ptb.reshape(
            F // local_copy_f, 1,
            H // local_copy_hw, 1,
            W // local_copy_hw, 1,
        ).expand(
            F // local_copy_f, local_copy_f,
            H // local_copy_hw, local_copy_hw,
            W // local_copy_hw, local_copy_hw,
        ).reshape(F, H, W).unsqueeze(0)  # (1, F, H, W)

        video_mask_hierarchical.append(mga_ptb)

    D = torch.stack(video_mask_hierarchical, dim=0).mean(dim=0)
    D = (D > 0.5).float()
    # (1, F, H, W)

    D = D.unsqueeze(0).expand(B, 1, F, H, W)

    return D, loc_info

def hstr_ptb_from_cmp(cmp, thresholds, hierarchical_level=3, hard_bin=True):
    """Create a hierarchical tamper mask from a comparison tensor."""
    B, C, nF, nH, nW = cmp.shape
    hbase = 2 ** (hierarchical_level - 1)
    masks = []
    loc_info = {}

    for i in range(hierarchical_level):
        loc = hbase // (2 ** i)
        key = f'loc{loc}'

        mga = F.avg_pool3d(cmp.mean(dim=1, keepdim=True), kernel_size=loc, stride=loc)
        mga = mga.squeeze(0).squeeze(0)  # (F//loc, H//loc, W//loc)
        loc_info[key] = mga.clone()

        low, high = thresholds[key]
        mga_ptb = mga.clone()
        mga_ptb[mga < low] = 0.0
        mga_ptb[mga > high] = 1.0

        mga_ptb = mga_ptb.reshape(
            nF // loc, 1, nH // loc, 1, nW // loc, 1
        ).expand(
            nF // loc, loc, nH // loc, loc, nW // loc, loc
        ).reshape(nF, nH, nW).unsqueeze(0)

        masks.append(mga_ptb)

    D = torch.stack(masks, dim=0).mean(dim=0)
    if hard_bin:
        D = (D > 0.5).float()
    return D.squeeze(0), loc_info

def _gaussian_kernel_3d(kernel_size=5, sigma=1.5, temporal=True, device='cuda'):
    """Build a normalized Gaussian convolution kernel."""
    xs = torch.arange(kernel_size, dtype=torch.float32, device=device) - (kernel_size - 1) / 2
    g1d_s = torch.exp(-0.5 * (xs / sigma) ** 2)
    g1d_s /= g1d_s.sum()

    if temporal:
        xt = torch.arange(kernel_size, dtype=torch.float32, device=device) - (kernel_size - 1) / 2
        g1d_t = torch.exp(-0.5 * (xt / sigma) ** 2)
        g1d_t /= g1d_t.sum()
        g3d = torch.einsum('i,j,k->ijk', g1d_t, g1d_s, g1d_s)
        g3d /= g3d.sum()
        return g3d.view(1, 1, kernel_size, kernel_size, kernel_size)
    else:
        g2d = torch.einsum('i,j->ij', g1d_s, g1d_s)
        g2d /= g2d.sum()
        return g2d.view(1, 1, 1, kernel_size, kernel_size)

def _gmm_threshold(tensor, max_iter=50, tol=1e-4):
    """Estimate a threshold with a two-component Gaussian mixture."""
    import math
    data = tensor.flatten()
    n = len(data)
    if n < 2:
        return float(data.median())

    median = data.median()
    low_mask = data < median
    if low_mask.sum() < 10:
        return float(median)

    w = torch.tensor([0.5, 0.5], device=tensor.device)
    mu = torch.tensor([
        float(data[low_mask].mean()),
        float(data[~low_mask].quantile(0.8)),
    ], device=tensor.device)
    var = torch.tensor([
        max(float(data[low_mask].var()), 1e-6),
        max(float(data[~low_mask].var()), 1e-6),
    ], device=tensor.device)

    log_two_pi = math.log(2 * math.pi)
    for _ in range(max_iter):
        log_var = torch.log(var)
        diff0 = (data - mu[0]) ** 2 / var[0]
        diff1 = (data - mu[1]) ** 2 / var[1]
        log_r0 = torch.log(w[0] + 1e-10) - 0.5 * (log_var[0] + diff0 + log_two_pi)
        log_r1 = torch.log(w[1] + 1e-10) - 0.5 * (log_var[1] + diff1 + log_two_pi)
        log_sum = torch.logaddexp(log_r0, log_r1)
        r0 = torch.exp(log_r0 - log_sum)
        r1 = 1.0 - r0

        n0, n1 = r0.sum(), r1.sum()
        if n0 < 10 or n1 < 10:
            break
        w_new = torch.tensor([n0, n1], device=tensor.device) / n
        mu_new = torch.tensor([
            (r0 * data).sum() / n0,
            (r1 * data).sum() / n1,
        ], device=tensor.device)
        var_new = torch.tensor([
            max((r0 * (data - mu_new[0]) ** 2).sum() / n0, 1e-6),
            max((r1 * (data - mu_new[1]) ** 2).sum() / n1, 1e-6),
        ], device=tensor.device)

        if (mu - mu_new).abs().max() < tol:
            mu, var, w = mu_new, var_new, w_new
            break
        mu, var, w = mu_new, var_new, w_new

    x0, x1 = float(mu.min()), float(mu.max())
    xs = torch.linspace(x0 - 0.02, x1 + 0.02, 500, device=tensor.device)
    diff0 = (xs - mu[0]) ** 2 / var[0]
    diff1 = (xs - mu[1]) ** 2 / var[1]
    log_pdf0 = torch.log(w[0]) - 0.5 * (torch.log(var[0]) + diff0)
    log_pdf1 = torch.log(w[1]) - 0.5 * (torch.log(var[1]) + diff1)
    pdf_ratio = torch.exp(log_pdf0) - torch.exp(log_pdf1)
    crossings = torch.where(torch.diff(torch.sign(pdf_ratio)))[0]
    if len(crossings) > 0:
        threshold = float(xs[crossings[0]])
    else:
        threshold = float((mu[0] + mu[1]) / 2)

    lo, hi = float(mu.min()), float(mu.max())
    if threshold <= lo or threshold >= hi:
        threshold = (lo + hi) / 2
    return threshold

def soft_tamper_localization(inverted_latents, template_bits,
                             kernel_size=5, sigma=1.5):
    """Create a soft-score tamper mask from inverted latents."""
    B, C, nF, nH, nW = inverted_latents.shape
    device = inverted_latents.device

    polarity = template_bits.float() * 2 - 1     # 0→-1, 1→+1
    soft_score = polarity * inverted_latents      # (B, C, F, H, W)

    # Repeated watermark channels contribute to a single evidence map.
    soft_score = soft_score.mean(dim=1, keepdim=True)  # (B, 1, F, H, W)

    kernel = _gaussian_kernel_3d(kernel_size, sigma, temporal=False, device=device)
    pad = kernel_size // 2
    soft_score = F.pad(soft_score, (pad, pad, pad, pad, 0, 0), mode='reflect')
    soft_smooth = F.conv3d(soft_score, kernel)  # (B, 1, F, H, W)

    soft_smooth = soft_smooth.squeeze(0).squeeze(0)  # (F, H, W)

    threshold = _gmm_threshold(soft_smooth)
    loc_info = {'soft_score': soft_smooth.clone(), 'threshold': threshold}

    mask = (soft_smooth > threshold).float()
    mask = mask.unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1, -1)

    return mask, loc_info
