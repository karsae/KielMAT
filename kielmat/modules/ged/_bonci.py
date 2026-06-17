import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from typing import Optional
from kielmat.utils import preprocessing


class BonciGaitEventDetection:
    """
    Detects initial contacts (IC) from optical motion capture data using
    the Bonci et al. (2022) method.

    The algorithm computes the anterior-posterior (AP) position of each heel
    marker relative to a pelvis reference (mid-PSIS). Initial contacts are
    identified as positive peaks in the heel-pelvis relative signal where
    velocity transitions from positive to negative. Marker data is filtered
    with a 2nd-order zero-phase Butterworth low-pass filter prior to detection.

    Start/stop cone markers are intentionally ignored; detection runs over
    the full recording. The caller is responsible for any spatial gating.

    The results are stored in the 'initial_contacts_' attribute as a pandas
    DataFrame in BIDS-compatible format.

    Methods:
        detect(data, sampling_freq_Hz, cutoff_freq_Hz, mm_to_m):
            Detects initial contacts in the provided marker data.

    Examples:
        >>> ged = BonciGaitEventDetection()
        >>> ged.detect(data=marker_df, sampling_freq_Hz=200)
        >>> print(ged.initial_contacts_)
               onset  duration           event_type
        0        312         0  initial_contact_left
        1        401         0  initial_contact_right

    References:
        Bonci et al. (2022). An Algorithm for Accurate Marker-Based Gait
        Event Detection in Healthy and Pathological Populations During
        Complex Motor Tasks. Front. Bioeng. Biotechnol.
        https://doi.org/10.3389/fbioe.2022.868928
    """

    def __init__(self):
        self.initial_contacts_ = None

    def detect(
        self,
        data: pd.DataFrame,
        sampling_freq_Hz: float,
        cutoff_freq_Hz: float = 7.0,
        mm_to_m: bool = True,
        tracking_system: Optional[str] = None,
    ) -> "BonciGaitEventDetection":
        """
        Detects initial contacts from heel and pelvis marker trajectories.

        Args:
            data (pd.DataFrame): Marker data with columns named following the
                pattern <marker>_POS_x/y/z. Required markers: l_heel, r_heel.
                Optional but recommended: l_psis, r_psis (pelvis reference).
            sampling_freq_Hz (float): Sampling frequency of the data in Hz.
            cutoff_freq_Hz (float): Low-pass filter cutoff frequency in Hz.
                Default is 7.0 Hz, following Bonci et al. (2022).
            mm_to_m (bool): If True, converts marker positions from mm to m
                before processing. Default is True.
            tracking_system (str, optional): Name of the tracking system, stored
                in the output DataFrame. Default is None.

        Returns:
            BonciGaitEventDetection: Returns self for method chaining.
        """
        # ── Input validation ────────────────────────────────────────────────
        if not isinstance(data, pd.DataFrame):
            raise ValueError("data must be a pandas DataFrame.")
        if not isinstance(sampling_freq_Hz, (int, float)) or sampling_freq_Hz <= 0:
            raise ValueError("sampling_freq_Hz must be a positive number.")
        if not isinstance(cutoff_freq_Hz, (int, float)) or cutoff_freq_Hz <= 0:
            raise ValueError("cutoff_freq_Hz must be a positive number.")
        if tracking_system is not None and not isinstance(tracking_system, str):
            raise ValueError("tracking_system must be a string.")

        N = len(data)

        # ── Pelvis AP reference ─────────────────────────────────────────────
        pelvis_x = self._compute_pelvis_ap(data, mm_to_m)

        # ── Per-side IC detection ───────────────────────────────────────────
        rows = []
        for side, prefix in [("left", "l"), ("right", "r")]:
            heel_cols = [
                f"{prefix}_heel_POS_x",
                f"{prefix}_heel_POS_y",
                f"{prefix}_heel_POS_z",
            ]
            if not all(c in data.columns for c in heel_cols):
                print(f"WARNING: heel columns missing for {side} — skipping.")
                continue

            heel_x = self._filter_marker_ap(
                data[heel_cols[0]].values.astype(float),
                sampling_freq_Hz,
                cutoff_freq_Hz,
                mm_to_m,
            )

            # Fall back to mean heel position if no pelvis markers present
            if pelvis_x is None:
                ref_x = np.full(N, np.nanmean(heel_x))
            else:
                ref_x = pelvis_x

            IC = self._detect_ic(heel_x, ref_x, sampling_freq_Hz)

            for idx in IC:
                rows.append(
                    {
                        "onset": int(idx),
                        "duration": 0,
                        "event_type": f"initial_contact_{side}",
                        "tracking_system": tracking_system,
                    }
                )

        if rows:
            self.initial_contacts_ = (
                pd.DataFrame(rows)
                .sort_values("onset")
                .reset_index(drop=True)
            )
        else:
            self.initial_contacts_ = pd.DataFrame(
                columns=["onset", "duration", "event_type", "tracking_system"]
            )

        return self

    # ── Private helpers ──────────────────────────────────────────────────────

    def _filter_marker_ap(
        self,
        signal: np.ndarray,
        fs: float,
        fc: float,
        mm_to_m: bool,
        ) -> np.ndarray:
        """
        Convert units (optional) and low-pass filter a single AP marker channel.
        Filters each continuous non-NaN segment independently.
        Uses sosfiltfilt for numerical stability with low-frequency marker signals.
        """
        from scipy.signal import butter, sosfiltfilt

        signal = signal.copy().astype(float)
        if mm_to_m:
            signal /= 1000.0

        nan_mask = np.isnan(signal)
        if nan_mask.all():
            return signal

        sos = butter(N=4, Wn=fc / (fs / 2), btype="low", analog=False, output="sos")

        out = signal.copy()
        changes = np.where(np.diff(nan_mask.astype(int)))[0] + 1
        segments = np.split(np.arange(len(signal)), changes)

        for seg in segments:
            if len(seg) < 1 or nan_mask[seg[0]]:
                continue
            if len(seg) > 50:
                out[seg] = sosfiltfilt(sos, signal[seg])

        return out

    def _compute_pelvis_ap(
        self, data: pd.DataFrame, mm_to_m: bool
    ) -> Optional[np.ndarray]:
        """
        Compute mid-PSIS AP (x) position as the pelvis reference.
        Returns None if PSIS columns are absent.
        NaN gaps are filled by linear interpolation.
        """
        required = ["l_psis_POS_x", "r_psis_POS_x"]
        if not all(c in data.columns for c in required):
            return None

        mid = (
            data["l_psis_POS_x"].values + data["r_psis_POS_x"].values
        ) / 2.0
        mid = mid.astype(float)
        if mm_to_m:
            mid /= 1000.0

        return pd.Series(mid).interpolate(
            method="linear", limit_direction="both"
        ).values

    def _detect_ic(
        self,
        heel_x: np.ndarray,
        pelvis_x: np.ndarray,
        fs: float,
    ) -> np.ndarray:
        """
        Detect initial contacts using the Bonci et al. (2022) method.

        ICs are positive peaks of (heel_x - pelvis_x) where velocity
        transitions from positive to negative across the peak.
        """
        rel = heel_x - pelvis_x
        peaks, _ = find_peaks(rel, prominence=np.nanstd(rel) * 0.3)
        vel = np.diff(rel) * fs

        IC = []
        for p in peaks:
            if p == 0 or p >= len(vel):
                continue
            if vel[p - 1] > 0 and vel[p] < 0:
                IC.append(p)

        return np.array(IC, dtype=int)