"""Frame deletion and insertion alignment utilities."""

import numpy as np

def compute_frame_diffs(frames):
    """Return the mean squared difference between adjacent frames."""
    diffs = []
    for i in range(len(frames) - 1):
        f1 = np.asarray(frames[i], dtype=np.float32)
        f2 = np.asarray(frames[i + 1], dtype=np.float32)
        mse = float(((f1 - f2) ** 2).mean())
        diffs.append(mse)
    return diffs

def detect_breaks(diffs, threshold_factor=5.0):
    """Return indices of significant discontinuities."""
    if len(diffs) == 0:
        return []

    median_diff = float(np.median(diffs))
    threshold = max(median_diff * threshold_factor, 10.0)

    breaks = [i for i, d in enumerate(diffs) if d > threshold]
    merged = []
    for b in breaks:
        if not merged or b - merged[-1] > 2:
            merged.append(b)
    return merged

def find_best_alignment(frames, expected_n=65):
    """Pad or trim a frame sequence to the expected length."""
    n = len(frames)
    if n == expected_n:
        return frames, 0

    num_missing = expected_n - n

    if num_missing > 0:
        diffs = compute_frame_diffs(frames)
        breaks = detect_breaks(diffs)

        filled = _fill_at_breaks(frames, breaks, num_missing)
        return filled, num_missing
    else:
        diffs = compute_frame_diffs(frames)
        breaks = detect_breaks(diffs)

        trimmed = _trim_at_breaks(frames, breaks, -num_missing)
        return trimmed, num_missing

def _fill_at_breaks(frames, breaks, num_missing):
    """Insert copies near detected discontinuities."""
    n = len(frames)

    if not breaks:
        fill_per_pos = [num_missing // n] * n
        for i in range(num_missing % n):
            fill_per_pos[i * n // (num_missing % n)] += 1
        breaks = list(range(n - 1))

    quota = [0] * (len(breaks) + 1)
    base = num_missing // (len(breaks) + 1)
    rem = num_missing % (len(breaks) + 1)
    for i in range(len(breaks)):
        quota[i] = base + (1 if i < rem else 0)
    quota[-1] = base + (1 if len(breaks) < rem else 0)

    if quota[-1] > 0 and len(breaks) > 0:
        pass

    result = list(frames)
    for idx in reversed(range(len(breaks))):
        b = breaks[idx]
        fill_n = quota[idx]
        if fill_n > 0:
            pad_frame = result[b].copy()
            for _ in range(fill_n):
                result.insert(b + 1, pad_frame.copy())

    tail_fill = quota[-1] if len(breaks) > 0 else num_missing
    if tail_fill > 0 and len(result) < 65:
        pad_frame = result[-1].copy()
        for _ in range(tail_fill):
            result.append(pad_frame.copy())

    while len(result) < 65:
        result.append(result[-1].copy())

    return result[:65]

def _trim_at_breaks(frames, breaks, num_extra):
    """Remove excess frames near a detected discontinuity."""
    n = len(frames)
    result = list(frames)

    if breaks and num_extra > 0:
        b = breaks[0]
        start = max(0, b - 2)
        end = min(n, b + num_extra + 2)
        candidates = list(range(start, end))
        for _ in range(min(num_extra, len(candidates))):
            pos = min(b + 1, len(result) - 1)
            if pos < len(result):
                result.pop(pos)

    while len(result) > 65:
        result.pop()

    return result[:65]
