from .tamper_localization import (tamper_localization, hstr_ptb_from_cmp,
                                    soft_tamper_localization)
from .frame_alignment import compute_frame_diffs, detect_breaks, find_best_alignment

def run_tamper_localization():
    """Run the single-video tamper-localization command."""
    from .run_tamper_localization import main
    return main()

def calibrate_ptb_thresholds():
    """Run threshold calibration without importing heavy dependencies eagerly."""
    from .calibrate_ptb_thresholds import main
    return main()
