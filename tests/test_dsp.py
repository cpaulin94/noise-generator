"""Unit tests for the DSP engine. No audio device is opened."""

import subprocess
import sys
import unittest

import numpy as np

from noise_generator.dsp import AudioEngine, EngineParams


class AudioEngineDSPTests(unittest.TestCase):
    def _make_engine(self, seed: int = 1234, block_size: int = 256) -> AudioEngine:
        engine = AudioEngine(block_size=block_size)
        engine._rng = np.random.default_rng(seed)
        return engine

    def _render_stream(self, engine: AudioEngine, config: dict[str, float], blocks: int = 48) -> np.ndarray:
        engine.set_params(enabled=True, **config)
        rendered = [engine._render_continuous_block(engine.block_size, engine.params) for _ in range(blocks)]
        return np.concatenate(rendered)

    def _effective_bandwidth(self, engine: AudioEngine, *, center_hz: float, bandwidth_hz: float) -> float:
        params = EngineParams(
            enabled=True,
            master_volume=0.2,
            slope_beta=0.0,
            center_hz=center_hz,
            bandwidth_hz=bandwidth_hz,
            tail_sharpness=0.001,
        )
        engine._ensure_filter(params)
        response = np.abs(np.fft.rfft(engine._filter_taps, n=131072))
        freqs = np.fft.rfftfreq(131072, d=1.0 / engine.sample_rate)
        peak_index = int(np.argmax(response))
        peak = float(response[peak_index])
        self.assertGreater(peak, 0.0)
        mask = response >= peak * 0.5
        indices = np.flatnonzero(mask)
        start = peak_index
        end = peak_index
        while start > indices[0] and mask[start - 1]:
            start -= 1
        while end < indices[-1] and mask[end + 1]:
            end += 1
        return float(freqs[end] - freqs[start])

    def test_segmented_render_matches_single_render(self) -> None:
        engine_a = self._make_engine(seed=7, block_size=64)
        engine_b = self._make_engine(seed=7, block_size=64)
        engine_a.set_params(enabled=True)
        engine_b.set_params(enabled=True)

        full = engine_a._render_continuous_block(128, engine_a.params)
        split = np.concatenate(
            [
                engine_b._render_continuous_block(64, engine_b.params),
                engine_b._render_continuous_block(64, engine_b.params),
            ]
        )

        self.assertLess(float(np.max(np.abs(full - split))), 1e-5)

    def test_multiple_parameter_configurations_stay_nonzero_and_bounded(self) -> None:
        configs = [
            dict(slope_beta=0.0, center_hz=1200.0, bandwidth_hz=800.0, tail_sharpness=0.2, master_volume=0.2),
            dict(slope_beta=2.0, center_hz=500.0, bandwidth_hz=4000.0, tail_sharpness=0.8, master_volume=0.6),
            dict(slope_beta=-1.0, center_hz=8000.0, bandwidth_hz=60.0, tail_sharpness=0.01, master_volume=0.6),
            dict(slope_beta=1.5, center_hz=30.0, bandwidth_hz=3.0, tail_sharpness=0.001, master_volume=0.8),
            dict(slope_beta=0.0, center_hz=24000.0, bandwidth_hz=24000.0, tail_sharpness=1.0, master_volume=1.0),
        ]

        for index, config in enumerate(configs):
            with self.subTest(case=index):
                engine = self._make_engine(seed=100 + index)
                stream = self._render_stream(engine, config)
                steady = stream[4096:]
                self.assertTrue(np.any(np.abs(steady) > 1e-5))
                self.assertLessEqual(float(np.max(np.abs(stream))), 0.98)
                self.assertFalse(np.isnan(stream).any())

    def test_parameter_change_keeps_stream_alive_and_bounded(self) -> None:
        engine = self._make_engine(seed=99)
        first = self._render_stream(
            engine,
            dict(slope_beta=0.0, center_hz=1200.0, bandwidth_hz=800.0, tail_sharpness=0.2, master_volume=0.2),
            blocks=20,
        )
        second = self._render_stream(
            engine,
            dict(slope_beta=0.0, center_hz=24000.0, bandwidth_hz=24000.0, tail_sharpness=1.0, master_volume=1.0),
            blocks=20,
        )

        joined = np.concatenate((first, second))
        transition = joined[len(first) - 512 : len(first) + 2048]
        self.assertTrue(np.any(np.abs(transition) > 1e-5))
        self.assertLessEqual(float(np.max(np.abs(joined))), 0.98)

    def test_parameter_change_avoids_hard_transition_spikes(self) -> None:
        engine = self._make_engine(seed=77)
        first = self._render_stream(
            engine,
            dict(slope_beta=0.0, center_hz=1200.0, bandwidth_hz=800.0, tail_sharpness=0.2, master_volume=0.2),
            blocks=20,
        )
        second = self._render_stream(
            engine,
            dict(slope_beta=-1.0, center_hz=80.0, bandwidth_hz=6.0, tail_sharpness=0.001, master_volume=0.8),
            blocks=20,
        )

        joined = np.concatenate((first, second))
        transition = joined[len(first) - 512 : len(first) + 2048]
        steady = np.concatenate((first[4096:], second[4096:]))
        transition_step = float(np.max(np.abs(np.diff(transition))))
        steady_reference = float(np.percentile(np.abs(np.diff(steady)), 99.5))

        self.assertLessEqual(transition_step, steady_reference * 3.0)

    def test_narrow_bandwidths_keep_getting_narrower(self) -> None:
        engine = self._make_engine(seed=11)
        wide = self._effective_bandwidth(engine, center_hz=1200.0, bandwidth_hz=190.0)
        narrow = self._effective_bandwidth(engine, center_hz=1200.0, bandwidth_hz=30.0)

        self.assertLess(narrow, wide * 0.45)
        self.assertLess(narrow, 80.0)

    def test_default_reverb_is_fully_dry(self) -> None:
        engine = self._make_engine(seed=31)
        stereo = engine._render_stereo_block(
            512,
            EngineParams(enabled=True, reverb_mix=0.0, reverb_size=0.8),
        )

        self.assertEqual(stereo.shape, (512, 2))
        self.assertLess(float(np.max(np.abs(stereo[:, 0] - stereo[:, 1]))), 1e-6)

    def test_reverb_adds_stereo_difference_when_wet(self) -> None:
        engine = self._make_engine(seed=32)
        engine.set_params(enabled=True, reverb_mix=1.0, reverb_size=0.85, master_volume=0.6)
        blocks = [engine._render_stereo_block(engine.block_size, engine.params) for _ in range(24)]
        stereo = np.concatenate(blocks)
        tail = stereo[engine.block_size * 4 :]

        self.assertGreater(float(np.mean(np.abs(tail[:, 0] - tail[:, 1]))), 1e-4)
        self.assertLessEqual(float(np.max(np.abs(stereo))), 0.98)

    def test_snapshot_exposes_smoothed_spectrum_average(self) -> None:
        engine = self._make_engine(seed=44)
        engine.set_params(enabled=True, master_volume=0.4)
        for _ in range(12):
            engine._render_stereo_block(engine.block_size, engine.params)

        for _ in range(4):
            mono = np.mean(engine._render_stereo_block(engine.block_size, engine.params), axis=1)
            engine._update_analysis(mono.astype(np.float32))

        freqs, spectrum, average, waveform = engine.get_snapshot()
        self.assertEqual(freqs.shape, spectrum.shape)
        self.assertEqual(spectrum.shape, average.shape)
        self.assertEqual(waveform.shape, engine._time_signal.shape)
        self.assertGreater(float(np.mean(np.abs(average))), 1e-6)
        self.assertGreater(float(np.mean(np.abs(spectrum - average))), 1e-6)

    def test_spectrum_average_starts_from_first_spectrum(self) -> None:
        engine = self._make_engine(seed=45)
        engine.set_params(enabled=True, master_volume=0.4)
        mono = np.mean(engine._render_stereo_block(engine.block_size, engine.params), axis=1)
        engine._update_analysis(mono.astype(np.float32))

        _, spectrum, average, _ = engine.get_snapshot()
        np.testing.assert_allclose(average, spectrum)

    def test_engine_does_not_open_audio_stream_on_construction(self) -> None:
        engine = self._make_engine()
        self.assertIsNone(engine._stream)

    def test_importing_dsp_does_not_load_sounddevice(self) -> None:
        code = "import sys, noise_generator.dsp; sys.exit('sounddevice' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], check=False)
        self.assertEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
