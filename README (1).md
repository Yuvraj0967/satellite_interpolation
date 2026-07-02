# 🛰️ Satellite Frame Interpolation — Temporal Super-Resolution Demo

A hackathon demo that predicts a *missing* satellite image frame in time, using two
frames that come before and after it — then scores how good that prediction is
against the real (held-out) frame.

In short: given frame **T** and frame **T+2Δ**, the pipeline tries to reconstruct
what frame **T+Δ** (the middle frame) actually looked like, using two different
approaches, and compares them head-to-head.

## What it does

1. **Acquires satellite data**, trying several sources in order until one works:
   - GOES-19 ABI-L1b visible-band imagery from NOAA's public AWS bucket
   - Public GOES GeoColor imagery from NOAA's CDN
   - A public-domain cloud/storm timelapse video (frames extracted from it)
   - A procedurally generated synthetic "hurricane-like" cloud sequence, as a
     last-resort fallback so the demo always runs even if all network sources fail

2. **Predicts the middle frame** two different ways:
   - **Classical**: dense optical flow (OpenCV Farneback) with simple bidirectional
     warping and 50/50 blending
   - **Deep learning**: [RIFE](https://github.com/hzwer/ECCV2022-RIFE) (Real-Time
     Intermediate Flow Estimation) if PyTorch/RIFE can be set up, otherwise an
     enhanced classical fallback (DIS optical flow + confidence-weighted blending +
     bilateral edge refinement) that approximates a "DL-style" result

3. **Scores both predictions** against the real middle frame using **PSNR** and
   **SSIM**.

4. **Renders a 4-panel comparison figure** (input frame, ground truth, classical
   result, DL result — each annotated with its scores) as a high-resolution PNG
   suitable for a presentation slide.

## Why it's interesting

Geostationary satellites (like GOES) only capture a frame every few minutes.
Frame interpolation lets you synthesize what happened *between* observations —
useful for smoother animations, denser time series for tracking storm motion, or
filling gaps in the record. This demo is a quick, self-contained way to compare a
classical computer-vision baseline against a modern deep-learning approach on
real (or realistic stand-in) satellite imagery.

## Requirements

- Python 3.9+
- Internet access (optional — the pipeline falls back to synthetic data if it
  can't reach any real data source)
- Dependencies are installed automatically by `run.py`:
  `numpy`, `opencv-python-headless`, `matplotlib`, `scikit-image`, `requests`,
  `pillow`, `tqdm`
- Optional, for the true deep-learning path: `torch` (PyTorch) and `git`
  (used to clone the RIFE repo and download its pretrained weights). Without
  these, the pipeline automatically uses its enhanced classical fallback instead.

## Usage

```bash
python run.py
```

That's it — `run.py` checks for missing packages, installs them if needed, and
then runs the full pipeline (`pipeline.py`).

You can also run the pipeline directly if your environment already has the
dependencies installed:

```bash
python pipeline.py
```

### Output

- `output/satellite_interpolation_comparison.png` — the 4-panel comparison figure
  (≥1920px wide, 300 DPI)
- Console output with the data source used, PSNR/SSIM scores for both methods,
  and a short explanation of which method won and why
- `data/` — cached downloaded frames/video, so re-runs don't re-download

## Notes & assumptions

- Imagery is processed as single-channel (grayscale) reflectance data.
- If real satellite data can't be fetched (network restrictions, changed URLs,
  etc.), the pipeline transparently falls back down its chain of data sources,
  ending in synthetically generated cloud-like frames — this is always labeled
  clearly in the output, both in the console and on the figure itself.
- The "deep learning" path uses RIFE when it can be set up (requires PyTorch and
  a successful weights download); otherwise it substitutes a heavier classical
  method designed to be visually and quantitatively closer to what a DL model
  would produce, and labels itself accordingly in the output.
- This is a demo/prototype built for a hackathon — it favors clarity and
  graceful degradation over production robustness.

## Project structure

```
.
├── run.py         # Launcher — installs dependencies, then runs pipeline.py
├── pipeline.py    # Full pipeline: data acquisition, interpolation, scoring, figure
├── data/          # Cached downloaded/generated frames (created on first run)
└── output/        # Output comparison figure (created on first run)
```
