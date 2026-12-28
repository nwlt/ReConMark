"""Adaptive threshold methods for tamper localization."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

def baseline_gmm(data, max_iter=50, tol=1e-4):
    """Estimate a threshold with a two-component Gaussian mixture."""
    n = len(data)
    if n < 2:
        return float(np.median(data))

    median = float(np.median(data))
    low_mask = data < median
    if low_mask.sum() < 10:
        return median

    w = np.array([0.5, 0.5])
    mu = np.array([
        float(data[low_mask].mean()),
        float(np.quantile(data[~low_mask], 0.8)),
    ])
    var = np.array([
        max(float(data[low_mask].var()), 1e-6),
        max(float(data[~low_mask].var()), 1e-6),
    ])

    for _ in range(max_iter):
        # E-step
        log_var = np.log(var)
        diff0 = (data - mu[0]) ** 2 / var[0]
        diff1 = (data - mu[1]) ** 2 / var[1]
        log_r0 = np.log(w[0] + 1e-10) - 0.5 * (log_var[0] + diff0)
        log_r1 = np.log(w[1] + 1e-10) - 0.5 * (log_var[1] + diff1)
        log_sum = np.logaddexp(log_r0, log_r1)
        r0 = np.exp(log_r0 - log_sum)
        r1 = 1.0 - r0

        # M-step
        n0, n1 = r0.sum(), r1.sum()
        if n0 < 10 or n1 < 10:
            break
        w_new = np.array([n0, n1]) / n
        mu_new = np.array([
            (r0 * data).sum() / n0,
            (r1 * data).sum() / n1,
        ])
        var_new = np.array([
            max((r0 * (data - mu_new[0]) ** 2).sum() / n0, 1e-6),
            max((r1 * (data - mu_new[1]) ** 2).sum() / n1, 1e-6),
        ])

        if np.abs(mu - mu_new).max() < tol:
            mu, var, w = mu_new, var_new, w_new
            break
        mu, var, w = mu_new, var_new, w_new

    x0, x1 = float(mu.min()), float(mu.max())
    xs = np.linspace(x0 - 0.02, x1 + 0.02, 500)
    log_pdf0 = -0.5 * ((xs - mu[0]) ** 2 / var[0] + np.log(var[0]))
    log_pdf1 = -0.5 * ((xs - mu[1]) ** 2 / var[1] + np.log(var[1]))
    pdf0 = w[0] * np.exp(log_pdf0)
    pdf1 = w[1] * np.exp(log_pdf1)

    crossings = np.where(np.diff(np.sign(pdf0 - pdf1)))[0]
    if len(crossings) > 0:
        threshold = float(xs[crossings[0]])
    else:
        threshold = (x0 + x1) / 2

    lo, hi = float(mu.min()), float(mu.max())
    if threshold <= lo or threshold >= hi:
        threshold = (lo + hi) / 2

    return threshold

def elbow_percentile(data):
    """Find a low-density histogram bin between percentile bounds."""
    v = data.flatten()
    lo_val = np.percentile(v, 10)
    hi_val = np.percentile(v, 60)

    hist, edges = np.histogram(
        v, bins=100,
        range=(max(0.0, lo_val - 0.02), hi_val + 0.05)
    )
    bin_centers = (edges[:-1] + edges[1:]) / 2

    lo_idx = max(0, np.searchsorted(bin_centers, lo_val) - 1)
    hi_idx = min(len(hist), np.searchsorted(bin_centers, hi_val) + 1)

    if hi_idx - lo_idx < 2:
        return float(np.percentile(v, 25))

    sub_hist = hist[lo_idx:hi_idx + 1]
    valley_idx = lo_idx + np.argmin(sub_hist)
    return float(bin_centers[valley_idx])

def two_peak_valley(data, smooth_sigma=2.0):
    """Find the valley separating two dominant histogram peaks."""
    v = data.flatten()
    p1, p99 = np.percentile(v, 1), np.percentile(v, 99)

    hist, edges = np.histogram(v, bins=100, range=(p1, p99))
    bc = (edges[:-1] + edges[1:]) / 2
    hist_s = gaussian_filter1d(hist.astype(float), smooth_sigma)

    peaks = []
    for i in range(1, len(hist_s) - 1):
        if hist_s[i] > hist_s[i - 1] and hist_s[i] > hist_s[i + 1]:
            peaks.append({'idx': i, 'height': hist_s[i], 'center': bc[i]})

    valleys = []
    for i in range(1, len(hist_s) - 1):
        if hist_s[i] < hist_s[i - 1] and hist_s[i] < hist_s[i + 1]:
            valleys.append({'idx': i, 'depth': hist_s[i], 'center': bc[i]})

    if len(peaks) >= 2:
        peaks.sort(key=lambda x: x['center'])

        near_zero = [p for p in peaks if abs(p['center']) < 0.08]
        positive_peaks = [p for p in peaks if p['center'] > 0.05]

        if near_zero and positive_peaks:
            p0 = near_zero[0]
            p1 = positive_peaks[0]
            candidates = [v for v in valleys
                          if p0['idx'] < v['idx'] < p1['idx']]
            if candidates:
                return float(min(candidates, key=lambda x: x['depth'])['center'])

        p0, p1 = peaks[0], peaks[-1]
        candidates = [v for v in valleys
                      if p0['idx'] < v['idx'] < p1['idx']]
        if candidates:
            return float(min(candidates, key=lambda x: x['depth'])['center'])

    if peaks:
        main_peak = max(peaks, key=lambda x: x['height'])
        peak_center = main_peak['center']
    else:
        peak_center = float(np.median(v))

    if peak_center < 0.05:
        half_max = main_peak['height'] / 2
        for i in range(main_peak['idx'], len(hist_s)):
            if hist_s[i] < half_max:
                return float(bc[i])
        return peak_center + 2.0 * float(np.std(v[v < np.median(v)]))

    else:
        tenth_max = main_peak['height'] / 10
        for i in range(main_peak['idx'], -1, -1):
            if hist_s[i] < tenth_max:
                candidates = [v for v in valleys
                              if v['idx'] < main_peak['idx']]
                if candidates:
                    return float(min(candidates, key=lambda x: x['depth'])['center'])
                return float(bc[i])

        lo = v[v < np.percentile(v, 30)]
        mu_lo = float(np.mean(lo))
        sigma_lo = max(float(np.std(lo)), 1e-6)
        return mu_lo + 2.0 * sigma_lo

def sigma_adaptive(data, low_pct=30):
    """Derive a threshold from the lower-tail mean and variance."""
    v = data.flatten()
    cutoff = np.percentile(v, low_pct)
    low_vals = v[v <= cutoff]

    mu_low = float(np.mean(low_vals))
    sigma_low = max(float(np.std(low_vals)), 1e-6)

    hi_cutoff = np.percentile(v, 80)
    hi_vals = v[v >= hi_cutoff]
    mu_hi = float(np.mean(hi_vals))
    separation = (mu_hi - mu_low) / sigma_low

    k = max(1.8, min(3.5, separation / 3.0))
    return mu_low + k * sigma_low

def independent_fit(data):
    """Fit low and high score distributions independently."""
    v = data.flatten()
    n = len(v)

    lo_cut = np.percentile(v, 30)
    lo_vals = v[v <= lo_cut]
    mu0 = float(np.mean(lo_vals))
    var0 = max(float(np.var(lo_vals)), 1e-6)

    hi_cut = np.percentile(v, 70)
    hi_vals = v[v >= hi_cut]
    mu1 = float(np.mean(hi_vals))
    var1 = max(float(np.var(hi_vals)), 1e-6)

    hist, edges = np.histogram(v, bins=100)
    bc = (edges[:-1] + edges[1:]) / 2
    idx0 = np.argmin(np.abs(bc - mu0))
    peak0 = hist[max(0, idx0 - 3):min(len(hist), idx0 + 4)].max()
    idx1 = np.argmin(np.abs(bc - mu1))
    peak1 = hist[max(0, idx1 - 3):min(len(hist), idx1 + 4)].max()

    w0 = peak0 / (peak0 + peak1 + 1e-8)
    w1 = 1.0 - w0

    xs = np.linspace(mu0, mu1, 500)
    log_pdf0 = -0.5 * ((xs - mu0) ** 2 / var0 + np.log(var0))
    log_pdf1 = -0.5 * ((xs - mu1) ** 2 / var1 + np.log(var1))
    pdf0 = w0 * np.exp(log_pdf0)
    pdf1 = w1 * np.exp(log_pdf1)

    crossings = np.where(np.diff(np.sign(pdf0 - pdf1)))[0]
    if len(crossings) > 0:
        th = float(xs[crossings[0]])
    else:
        th = (mu0 + mu1) / 2

    return max(mu0 + 0.01, min(mu1 - 0.01, th))

def fixed_mu0_gmm(data, max_iter=80, tol=1e-4):
    """Fit a Gaussian mixture with the lower mean fixed at zero."""
    n = len(data)
    median = float(np.median(data))
    low_mask = data < median
    if low_mask.sum() < 10:
        return median

    w = np.array([0.5, 0.5])
    mu = np.array([0.0, float(data[~low_mask].mean())])
    var = np.array([
        max(float(data[low_mask].var()), 1e-6),
        max(float(data[~low_mask].var()), 1e-6),
    ])

    for _ in range(max_iter):
        # E-step
        log_var = np.log(var)
        diff0 = (data - mu[0]) ** 2 / var[0]
        diff1 = (data - mu[1]) ** 2 / var[1]
        log_r0 = np.log(w[0] + 1e-10) - 0.5 * (log_var[0] + diff0)
        log_r1 = np.log(w[1] + 1e-10) - 0.5 * (log_var[1] + diff1)
        log_sum = np.logaddexp(log_r0, log_r1)
        r0 = np.exp(log_r0 - log_sum)
        r1 = 1.0 - r0

        n0, n1 = r0.sum(), r1.sum()
        if n0 < 10 or n1 < 10:
            break
        w_new = np.array([n0, n1]) / n
        mu_new = np.array([0.0, (r1 * data).sum() / n1])
        var_new = np.array([
            max((r0 * (data - mu_new[0]) ** 2).sum() / n0, 1e-6),
            max((r1 * (data - mu_new[1]) ** 2).sum() / n1, 1e-6),
        ])

        if abs(mu[1] - mu_new[1]) < tol:
            mu, var, w = mu_new, var_new, w_new
            break
        mu, var, w = mu_new, var_new, w_new

    x0, x1 = 0.0, mu[1]
    if x1 <= x0:
        return (x0 + x1) / 2
    xs = np.linspace(x0 - 0.02, x1 + 0.02, 500)
    log_pdf0 = -0.5 * ((xs - mu[0]) ** 2 / var[0] + np.log(var[0]))
    log_pdf1 = -0.5 * ((xs - mu[1]) ** 2 / var[1] + np.log(var[1]))
    pdf0 = w[0] * np.exp(log_pdf0)
    pdf1 = w[1] * np.exp(log_pdf1)
    crossings = np.where(np.diff(np.sign(pdf0 - pdf1)))[0]
    threshold = float(xs[crossings[0]]) if len(crossings) > 0 else (x0 + x1) / 2
    return max(x0 + 0.01, min(x1 - 0.01, threshold))

def low_fraction_gmm(data, fraction=0.40, max_iter=50, tol=1e-4):
    """Fit a Gaussian mixture to the lowest-scoring fraction."""
    cutoff = np.percentile(data, fraction * 100)
    subset = data[data <= cutoff]
    if len(subset) < 20:
        return float(np.median(subset))
    return baseline_gmm(subset, max_iter, tol)

def morphological_open_postprocess(mask_latent, kernel_size=3):
    """Remove small mask regions with morphological opening."""
    import cv2
    cleaned = np.zeros_like(mask_latent)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (kernel_size, kernel_size))
    for f in range(mask_latent.shape[0]):
        frame = mask_latent[f].astype(np.uint8)
        opened = cv2.morphologyEx(frame, cv2.MORPH_OPEN, kernel)
        cleaned[f] = opened > 0
    return cleaned
