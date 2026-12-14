# Noise Generator

A realtime noise synthesizer for the desktop: shape white noise into any colour between blue and brown, carve it with a soft band-pass filter, add stereo reverb, and watch the result on a live spectrum analyser and oscilloscope.

[![CI](https://github.com/cpaulin94/noise-generator/actions/workflows/ci.yml/badge.svg)](https://github.com/cpaulin94/noise-generator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue.svg)](pyproject.toml)

## Features

- **Continuous spectral slope** from blue (β = -1) through white (0) and pink (1) to brown (2) noise.
- **Band-pass filter** with centre frequency, bandwidth and an adjustable edge ("tail") softness, from brick-wall to fully open.
- **Stereo reverb** with wet/dry mix (dry by default) and room size.
- **Click-free control changes**: parameters are smoothed and filter updates are crossfaded, so turning a knob never produces zipper noise or pops.
- **Live visualisation**: designed filter response, output spectrum with a smoothed long-term average overlaid, and output waveform.
- Light and dark themes. Knobs respond to dragging, the scroll wheel, or typed values.

## How it works

Audio is generated in blocks inside the `sounddevice` output callback (48 kHz, stereo, 1024-frame blocks). All DSP lives in [`noise_generator/dsp.py`](noise_generator/dsp.py).

1. **Source.** Gaussian white noise from NumPy's PCG64 generator.
2. **Colouring.** A spectral tilt with amplitude proportional to `(f / 1 kHz)^(-β/2)`, i.e. a power spectral density of `1/f^β`, capped at +30 dB.
3. **Band-pass.** Two logistic edges at `centre ± bandwidth/2`. The tail-width control sets how gradually they roll off: near zero gives a rectangular band, the maximum bypasses the filter.
4. **FIR design.** The product of (2) and (3) is turned into a linear-phase FIR filter by frequency sampling: inverse real FFT, centring, Hann window, then normalisation to unit energy so loudness stays consistent across settings. The tap count scales with `1 / bandwidth` (513 to 8193 taps) so narrow bands stay narrow. The filter is applied as a stateful streaming convolution across blocks.
5. **Smoothing.** Each block, parameters glide toward their targets (one-pole smoothing, in the log domain for frequencies). When the filter is redesigned, the old and new filters run in parallel and are crossfaded over 40 ms. Master gain follows an exponential ramp with a 10 ms time constant.
6. **Reverb.** A Freeverb-style network per channel: four damped feedback comb filters in parallel followed by two series all-pass filters. Left and right use slightly different delay lengths for stereo width. Room size controls comb feedback and damping; the output is limited to ±0.98.
7. **Analysis.** The UI polls the engine every 50 ms for a 4096-point Hann-windowed FFT of the output and an exponential moving average of it (α = 0.03), which shows the effective long-term spectrum.

The Tkinter front end ([`noise_generator/ui.py`](noise_generator/ui.py)) only writes parameters and reads snapshots; the engine guards shared state with a lock.

## Installation

Requires Python 3.10 or newer with Tkinter. On Linux, `sounddevice` also needs the PortAudio library (`sudo apt install libportaudio2` on Debian/Ubuntu); the macOS and Windows wheels include it.

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/cpaulin94/noise-generator.git
cd noise-generator
uv venv
uv pip install -e .
```

With pip:

```bash
git clone https://github.com/cpaulin94/noise-generator.git
cd noise-generator
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Usage

```bash
noise-generator
# or
python -m noise_generator.main
```

The app opens with output off. Press **OUTPUT OFF** to start the sound. Audio goes to the system default output device.

| Control      | Range             | Notes                                                     |
| ------------ | ----------------- | --------------------------------------------------------- |
| Master       | 0 to 1            | Output gain                                               |
| Slope        | -1 to 2           | Spectral exponent β: -1 blue, 0 white, 1 pink, 2 brown    |
| Band Freq    | 0.1 Hz to 24 kHz  | Band centre, logarithmic travel                           |
| Bandwidth    | 0.1 Hz to 24 kHz  | Band width, logarithmic travel                            |
| Tail Width   | 0.001 to 1        | Edge softness; 1 (or `inf`) opens the filter completely   |
| Wet / Dry    | 0 to 1            | Reverb mix, 0 is fully dry                                |
| Reverb Size  | 0 to 1            | Room size                                                 |

Drag a knob vertically or use the scroll wheel. You can also type a value into the field under each knob and press Enter; `inf` jumps to the top of the range on the frequency, bandwidth and tail controls.

## Project layout

```
noise_generator/
    dsp.py      Audio engine: synthesis, filter design, reverb, spectrum analysis
    ui.py       Tkinter interface: knobs, plots, themes
    main.py     Entry point
tests/
    test_dsp.py DSP unit tests (no audio device required)
```

## Development

```bash
uv run --extra dev pytest
uv run --extra dev ruff format --check .
uv run --extra dev ruff check .
```

The tests exercise the DSP directly and never open an audio stream; `sounddevice` is imported lazily, so they run on machines without PortAudio or audio hardware. CI runs lint and tests on Python 3.10 to 3.14.

## License

[MIT](LICENSE) © 2026 Cesare Paulin
