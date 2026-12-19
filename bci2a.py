"""BCI Competition IV dataset 2a loader (scipy only, no MNE/MOABB needed).

Dataset: 9 subjects, 22 EEG + 3 EOG channels, 250 Hz, 4-class motor imagery
(left hand, right hand, feet, tongue). Two sessions per subject recorded on
different days: "T" (training) and "E" (evaluation), 6 runs x 48 trials = 288
trials each. Reference: Brunner, Leeb, Mueller-Putz, Schloegl, Pfurtscheller,
"BCI Competition 2008 - Graz data set A", 2008.

Files used: the BNCI Horizon 2020 release (``A0sT.mat`` / ``A0sE.mat``, the
same files MOABB's ``BNCI2014_001`` downloads). These include the true labels
of the evaluation session. The signal field ``X`` is in microvolts.

Trial timing (from the dataset description): fixation cross at t = 0 s, cue at
t = 2 s, motor imagery until t = 6 s. ``tmin``/``tmax`` here are relative to
the cue, so the default window [0, 4] s is 2-6 s after trial onset, the
interval MOABB uses.

Preprocessing (in this order, on each continuous run): select the 22 EEG
channels, zero-phase Butterworth band-pass, optional polyphase resampling, then
epoching. Output stays in microvolts; standardisation is done inside the model
(see ``eegnex.ChannelStandardizer``) so attack budgets keep physical units.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import urllib.request
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt

SUBJECTS = tuple(range(1, 10))
SESSIONS = ("T", "E")
SFREQ = 250.0
EEG_CHANNELS = (
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
)
CLASSES = ("left_hand", "right_hand", "feet", "tongue")
CUE_OFFSET_S = 2.0

# Tried in order. bnci-horizon-2020.eu is often unreachable; lampx.tugraz.at
# hosts the same files (plain HTTP only).
MIRRORS = (
    "http://lampx.tugraz.at/~bci/database/001-2014/",
    "http://bnci-horizon-2020.eu/database/data-sets/001-2014/",
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "bci_iv_2a"


@dataclass(frozen=True)
class PreprocessConfig:
    l_freq: Optional[float] = 4.0     # Hz; None disables the high-pass edge
    h_freq: Optional[float] = 40.0    # Hz; None disables the low-pass edge
    filter_order: int = 4             # Butterworth order (doubled by filtfilt)
    resample: Optional[float] = None  # Hz; None keeps 250 Hz
    tmin: float = 0.0                 # s, relative to cue onset
    tmax: float = 4.0                 # s, relative to cue onset (exclusive)

    @property
    def sfreq(self) -> float:
        return self.resample or SFREQ

    @property
    def n_times(self) -> int:
        return int(round((self.tmax - self.tmin) * self.sfreq))

    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:10]


@dataclass
class Epochs:
    X: np.ndarray          # (n_trials, 22, n_times) float32, microvolts
    y: np.ndarray          # (n_trials,) int64 in 0..3, order = CLASSES
    artifact: np.ndarray   # (n_trials,) bool, expert artifact marking
    run: np.ndarray        # (n_trials,) int, run index within the session
    subject: int
    session: str
    sfreq: float

    def __len__(self) -> int:
        return len(self.y)


# ---------------------------------------------------------------------- #
# Download
# ---------------------------------------------------------------------- #
def raw_path(subject: int, session: str, data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    _check(subject, session)
    return Path(data_dir) / f"A{subject:02d}{session}.mat"


def download(subject: int, session: str, data_dir: Path = DEFAULT_DATA_DIR,
             timeout: float = 120.0, retries: int = 4) -> Path:
    """Download one session file if it is not already present.

    Each mirror is tried ``retries`` times with increasing waits, because the
    TU Graz server sometimes resets long transfers.
    """
    path = raw_path(subject, session, data_dir)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for base in MIRRORS:
        url = base + path.name
        tmp = path.with_suffix(".mat.part")
        for attempt in range(1, retries + 1):
            try:
                print(f"Downloading {url} (attempt {attempt}/{retries})", flush=True)
                with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
                loadmat(tmp, variable_names=["data"])  # fails on a truncated/HTML file
                tmp.replace(path)
                _log_sha256(path)
                return path
            except Exception as exc:
                errors.append(f"{url} (attempt {attempt}): {exc}")
                tmp.unlink(missing_ok=True)
                if attempt < retries:
                    time.sleep(10 * attempt)
    raise RuntimeError(
        f"Could not download {path.name}. Place the file in {path.parent} manually.\n"
        + "\n".join(errors)
    )


def _log_sha256(path: Path) -> None:
    """Record the file hash so later runs can confirm they used the same data."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with open(path.parent / "SHA256SUMS.txt", "a", encoding="utf-8") as f:
        f.write(f"{digest}  {path.name}\n")


# ---------------------------------------------------------------------- #
# Loading and preprocessing
# ---------------------------------------------------------------------- #
def load_session(subject: int, session: str, cfg: PreprocessConfig = PreprocessConfig(),
                 data_dir: Path = DEFAULT_DATA_DIR, use_cache: bool = True) -> Epochs:
    """Return the preprocessed epochs of one session (all 288 trials)."""
    _check(subject, session)
    data_dir = Path(data_dir)
    cache = data_dir / "cache" / f"A{subject:02d}{session}_{cfg.key()}.npz"
    if use_cache and cache.exists():
        z = np.load(cache)
        return Epochs(z["X"], z["y"], z["artifact"], z["run"], subject, session, cfg.sfreq)

    mat = loadmat(download(subject, session, data_dir), struct_as_record=False,
                  squeeze_me=True)
    runs = np.atleast_1d(mat["data"])

    Xs, ys, arts, run_ids = [], [], [], []
    for i, run in enumerate(runs):
        onsets = np.atleast_1d(run.trial).astype(np.int64) - 1  # MATLAB 1-based
        if onsets.size == 0:  # EOG calibration runs have no trials
            continue
        if float(run.fs) != SFREQ:
            raise ValueError(f"unexpected fs={run.fs} in subject {subject}{session} run {i}")
        eeg = np.asarray(run.X, dtype=np.float64)[:, : len(EEG_CHANNELS)]
        if not np.isfinite(eeg).all():
            raise ValueError(f"non-finite samples in subject {subject}{session} run {i}")

        eeg, fs = _filter_resample(eeg, cfg)
        starts = np.round((onsets / SFREQ + CUE_OFFSET_S + cfg.tmin) * fs).astype(np.int64)
        n = cfg.n_times
        if starts.min() < 0 or starts.max() + n > eeg.shape[0]:
            raise ValueError(f"epoch window out of bounds in subject {subject}{session} run {i}")
        Xs.append(np.stack([eeg[s : s + n].T for s in starts]))
        ys.append(np.atleast_1d(run.y).astype(np.int64) - 1)
        arts.append(np.atleast_1d(run.artifacts).astype(bool))
        run_ids.append(np.full(onsets.size, i))

    ep = Epochs(
        X=np.concatenate(Xs).astype(np.float32),
        y=np.concatenate(ys),
        artifact=np.concatenate(arts),
        run=np.concatenate(run_ids),
        subject=subject, session=session, sfreq=cfg.sfreq,
    )
    if set(np.unique(ep.y)) != set(range(len(CLASSES))):
        raise ValueError(f"unexpected labels {np.unique(ep.y)} in subject {subject}{session}")
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=ep.X, y=ep.y, artifact=ep.artifact, run=ep.run)
    return ep


def load_subject(subject: int, cfg: PreprocessConfig = PreprocessConfig(),
                 data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Epochs]:
    return {s: load_session(subject, s, cfg, data_dir) for s in SESSIONS}


def concat(epochs: list[Epochs]) -> tuple[np.ndarray, np.ndarray]:
    return (np.concatenate([e.X for e in epochs]), np.concatenate([e.y for e in epochs]))


def _filter_resample(eeg: np.ndarray, cfg: PreprocessConfig) -> tuple[np.ndarray, float]:
    """Zero-phase band-pass on the continuous run, then optional resampling."""
    nyq = SFREQ / 2
    if cfg.l_freq and cfg.h_freq:
        sos = butter(cfg.filter_order, [cfg.l_freq / nyq, cfg.h_freq / nyq], "bandpass", output="sos")
    elif cfg.l_freq:
        sos = butter(cfg.filter_order, cfg.l_freq / nyq, "highpass", output="sos")
    elif cfg.h_freq:
        sos = butter(cfg.filter_order, cfg.h_freq / nyq, "lowpass", output="sos")
    else:
        sos = None
    if sos is not None:
        eeg = sosfiltfilt(sos, eeg, axis=0)
    fs = SFREQ
    if cfg.resample and cfg.resample != SFREQ:
        if cfg.h_freq is None or cfg.h_freq >= cfg.resample / 2:
            raise ValueError("set h_freq below the new Nyquist frequency when resampling")
        ratio = Fraction(cfg.resample / SFREQ).limit_denominator(1000)
        eeg = resample_poly(eeg, ratio.numerator, ratio.denominator, axis=0)
        fs = cfg.resample
    return eeg, fs


def _check(subject: int, session: str) -> None:
    if subject not in SUBJECTS:
        raise ValueError(f"subject must be in 1..9, got {subject}")
    if session not in SESSIONS:
        raise ValueError(f"session must be 'T' or 'E', got {session!r}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Download and check BCI IV 2a.")
    p.add_argument("--subjects", type=int, nargs="+", default=list(SUBJECTS))
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    a = p.parse_args()
    for s in a.subjects:
        for sess in SESSIONS:
            ep = load_session(s, sess, data_dir=a.data_dir)
            print(f"A{s:02d}{sess}: X{ep.X.shape} classes={np.bincount(ep.y).tolist()} "
                  f"artifact trials={int(ep.artifact.sum())} "
                  f"RMS={np.sqrt((ep.X ** 2).mean()):.2f} uV")
