"""Realtime noise synthesis: spectral shaping, band-pass filtering and stereo reverb."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import sounddevice as sd


@dataclass
class EngineParams:
    """User-facing synthesis parameters, written by the UI and read by the audio thread."""

    enabled: bool = False
    master_volume: float = 0.2
    slope_beta: float = 0.0
    center_hz: float = 1200.0
    bandwidth_hz: float = 800.0
    tail_sharpness: float = 0.2
    reverb_mix: float = 0.0
    reverb_size: float = 0.35


class AudioEngine:
    """Generates shaped noise block by block and streams it to the default output device.

    ``sounddevice`` (and therefore PortAudio) is only imported when a stream is opened,
    so the DSP can be used and tested on machines without audio hardware.
    """

    def __init__(self, sample_rate: int = 48_000, block_size: int = 1024):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.params = EngineParams()
        self._smoothed_params = EngineParams()
        self._lock = Lock()
        self._stream: sd.OutputStream | None = None
        self._time_signal = np.zeros(sample_rate // 2, dtype=np.float32)
        self._fft_size = 4096
        self._window = np.hanning(self._fft_size).astype(np.float32)
        self._spectrum = np.zeros(self._fft_size // 2 + 1, dtype=np.float32)
        self._spectrum_average = np.zeros(self._fft_size // 2 + 1, dtype=np.float32)
        self._spectrum_average_alpha = 0.03
        self._spectrum_average_primed = False
        self._freqs = np.fft.rfftfreq(self._fft_size, d=1.0 / sample_rate)
        self._rng = np.random.default_rng()
        self._min_filter_tap_count = 513
        self._max_filter_tap_count = 8193
        self._min_design_fft_size = 8192
        self._filter_tap_count = self._min_filter_tap_count
        self._filter_taps = np.array([1.0], dtype=np.float32)
        self._filter_state = np.zeros(0, dtype=np.float32)
        self._fade_filter_taps = np.array([1.0], dtype=np.float32)
        self._fade_filter_state = np.zeros(0, dtype=np.float32)
        self._filter_crossfade_total = max(int(sample_rate * 0.04), 1)
        self._filter_crossfade_remaining = 0
        self._filter_signature: tuple[float, float, float, float, int] | None = None
        self._output_gain = 0.0
        self._gain_smoothing_seconds = 0.01
        self._reverb_damp = 0.2
        self._reverb_allpass_feedback = 0.5
        self._init_reverb_state()

    def get_output_device_label(self) -> str:
        try:
            import sounddevice as sd

            device_id = sd.default.device[1]
            if device_id is None or device_id < 0:
                return "System default output"
            info = sd.query_devices(device_id)
            return str(info.get("name", "System default output"))
        except Exception:
            return "System default output"

    def start(self) -> None:
        if self._stream is not None:
            return
        import sounddevice as sd

        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=2,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is None:
            return
        self._stream.stop()
        self._stream.close()
        self._stream = None
        self._reset_render_state()

    def set_params(self, **updates: float | bool) -> None:
        with self._lock:
            for key, value in updates.items():
                setattr(self.params, key, value)

    def get_snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            return self._freqs.copy(), self._spectrum.copy(), self._spectrum_average.copy(), self._time_signal.copy()

    def get_display_response(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        freqs = np.geomspace(0.1, self.sample_rate / 2, 1200)
        with self._lock:
            params = EngineParams(**self.params.__dict__)
        slope = self._slope_response(freqs, params.slope_beta)
        band = self._composite_band_response(freqs, params)
        return freqs, slope, band

    def _callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del time_info
        if status:
            print(status)

        with self._lock:
            params = EngineParams(**self.params.__dict__)

        if not params.enabled:
            self._reset_render_state()
            stereo = np.zeros((frames, 2), dtype=np.float32)
        else:
            stereo = self._render_stereo_block(frames, params)
        outdata[:] = stereo
        self._update_analysis(stereo.mean(axis=1).astype(np.float32, copy=False))

    def _update_analysis(self, block: np.ndarray) -> None:
        """Append a mono block to the scope buffer and refresh the spectrum estimates."""
        frames = block.size
        with self._lock:
            if frames >= self._time_signal.size:
                self._time_signal = block[-self._time_signal.size :].copy()
            else:
                self._time_signal = np.roll(self._time_signal, -frames)
                self._time_signal[-frames:] = block

            analysis = self._time_signal[-self._fft_size :]
            if analysis.size < self._fft_size:
                padded = np.zeros(self._fft_size, dtype=np.float32)
                padded[-analysis.size :] = analysis
                analysis = padded

            fft = np.fft.rfft(analysis * self._window)
            magnitude = np.abs(fft)
            self._spectrum = 20.0 * np.log10(np.maximum(magnitude, 1e-7))
            if not self._spectrum_average_primed:
                self._spectrum_average[:] = self._spectrum
                self._spectrum_average_primed = True
                return
            self._spectrum_average += (self._spectrum - self._spectrum_average) * self._spectrum_average_alpha

    def _render_continuous_block(self, frames: int, params: EngineParams) -> np.ndarray:
        params = self._smooth_params(params)
        self._ensure_filter(params)
        base = self._rng.standard_normal(frames).astype(np.float32) * 0.18
        shaped = self._stream_filter(base)
        gain = self._next_gain_block(float(params.master_volume), frames)
        return shaped * gain

    def _render_stereo_block(self, frames: int, params: EngineParams) -> np.ndarray:
        mono = self._render_continuous_block(frames, params)
        stereo = np.column_stack((mono, mono))
        return self._apply_stereo_reverb(stereo, self._smoothed_params)

    def _smooth_params(self, target: EngineParams) -> EngineParams:
        self._smoothed_params.enabled = target.enabled
        self._smoothed_params.master_volume = self._smooth_linear(
            self._smoothed_params.master_volume,
            target.master_volume,
            0.2,
        )
        self._smoothed_params.slope_beta = self._smooth_linear(
            self._smoothed_params.slope_beta,
            target.slope_beta,
            0.08,
        )
        self._smoothed_params.center_hz = self._smooth_positive(
            self._smoothed_params.center_hz,
            target.center_hz,
            0.08,
        )
        self._smoothed_params.bandwidth_hz = self._smooth_positive(
            self._smoothed_params.bandwidth_hz,
            target.bandwidth_hz,
            0.08,
        )
        self._smoothed_params.tail_sharpness = self._smooth_positive(
            self._smoothed_params.tail_sharpness,
            target.tail_sharpness,
            0.08,
        )
        self._smoothed_params.reverb_mix = self._smooth_linear(
            self._smoothed_params.reverb_mix,
            target.reverb_mix,
            0.08,
        )
        self._smoothed_params.reverb_size = self._smooth_linear(
            self._smoothed_params.reverb_size,
            target.reverb_size,
            0.06,
        )
        return EngineParams(**self._smoothed_params.__dict__)

    def _smooth_linear(self, current: float, target: float, amount: float) -> float:
        return current + (target - current) * amount

    def _smooth_positive(self, current: float, target: float, amount: float) -> float:
        safe_current = max(current, 1e-4)
        safe_target = max(target, 1e-4)
        blended = np.log(safe_current) + (np.log(safe_target) - np.log(safe_current)) * amount
        return float(np.exp(blended))

    def _reset_render_state(self) -> None:
        self._filter_state = np.zeros(max(self._filter_taps.size - 1, 0), dtype=np.float32)
        self._fade_filter_taps = np.array([1.0], dtype=np.float32)
        self._fade_filter_state = np.zeros(0, dtype=np.float32)
        self._filter_crossfade_remaining = 0
        self._output_gain = 0.0
        self._clear_reverb_state()
        self._spectrum_average.fill(0.0)
        self._spectrum_average_primed = False
        self._smoothed_params = EngineParams(**self.params.__dict__)

    def _init_reverb_state(self) -> None:
        scale = self.sample_rate / 44_100.0
        comb_left = [1116, 1188, 1277, 1356]
        comb_right = [1139, 1211, 1300, 1379]
        allpass_left = [225, 556]
        allpass_right = [248, 579]

        self._reverb_comb_buffers_left = [
            np.zeros(max(round(length * scale), 1), dtype=np.float32) for length in comb_left
        ]
        self._reverb_comb_buffers_right = [
            np.zeros(max(round(length * scale), 1), dtype=np.float32) for length in comb_right
        ]
        self._reverb_comb_indices_left = [0 for _ in self._reverb_comb_buffers_left]
        self._reverb_comb_indices_right = [0 for _ in self._reverb_comb_buffers_right]
        self._reverb_comb_filter_left = [0.0 for _ in self._reverb_comb_buffers_left]
        self._reverb_comb_filter_right = [0.0 for _ in self._reverb_comb_buffers_right]

        self._reverb_allpass_buffers_left = [
            np.zeros(max(round(length * scale), 1), dtype=np.float32) for length in allpass_left
        ]
        self._reverb_allpass_buffers_right = [
            np.zeros(max(round(length * scale), 1), dtype=np.float32) for length in allpass_right
        ]
        self._reverb_allpass_indices_left = [0 for _ in self._reverb_allpass_buffers_left]
        self._reverb_allpass_indices_right = [0 for _ in self._reverb_allpass_buffers_right]

    def _clear_reverb_state(self) -> None:
        for buffer in self._reverb_comb_buffers_left + self._reverb_comb_buffers_right:
            buffer.fill(0.0)
        for buffer in self._reverb_allpass_buffers_left + self._reverb_allpass_buffers_right:
            buffer.fill(0.0)
        self._reverb_comb_indices_left = [0 for _ in self._reverb_comb_buffers_left]
        self._reverb_comb_indices_right = [0 for _ in self._reverb_comb_buffers_right]
        self._reverb_allpass_indices_left = [0 for _ in self._reverb_allpass_buffers_left]
        self._reverb_allpass_indices_right = [0 for _ in self._reverb_allpass_buffers_right]
        self._reverb_comb_filter_left = [0.0 for _ in self._reverb_comb_buffers_left]
        self._reverb_comb_filter_right = [0.0 for _ in self._reverb_comb_buffers_right]

    def _apply_stereo_reverb(self, stereo: np.ndarray, params: EngineParams) -> np.ndarray:
        mix = float(np.clip(params.reverb_mix, 0.0, 1.0))
        if mix <= 1e-4:
            return stereo.astype(np.float32, copy=False)

        room_size = float(np.clip(params.reverb_size, 0.0, 1.0))
        feedback = 0.55 + room_size * 0.29
        self._reverb_damp = 0.18 + room_size * 0.24

        source = stereo.mean(axis=1, dtype=np.float32)
        wet = np.zeros_like(stereo, dtype=np.float32)
        input_gain = 0.06 + room_size * 0.03

        for sample_index, sample in enumerate(source):
            drive = float(sample) * input_gain
            left = self._process_reverb_channel(
                drive,
                feedback,
                self._reverb_comb_buffers_left,
                self._reverb_comb_indices_left,
                self._reverb_comb_filter_left,
                self._reverb_allpass_buffers_left,
                self._reverb_allpass_indices_left,
            )
            right = self._process_reverb_channel(
                drive,
                feedback,
                self._reverb_comb_buffers_right,
                self._reverb_comb_indices_right,
                self._reverb_comb_filter_right,
                self._reverb_allpass_buffers_right,
                self._reverb_allpass_indices_right,
            )
            wet[sample_index, 0] = left
            wet[sample_index, 1] = right

        wet *= 0.35 + room_size * 0.1
        dry_gain = 1.0 - 0.35 * mix
        output = stereo * dry_gain + wet * mix
        return np.clip(output, -0.98, 0.98).astype(np.float32, copy=False)

    def _process_reverb_channel(
        self,
        sample: float,
        feedback: float,
        comb_buffers: list[np.ndarray],
        comb_indices: list[int],
        comb_filter_store: list[float],
        allpass_buffers: list[np.ndarray],
        allpass_indices: list[int],
    ) -> float:
        accumulator = 0.0
        for comb_index, buffer in enumerate(comb_buffers):
            index = comb_indices[comb_index]
            delayed = float(buffer[index])
            filtered = delayed * (1.0 - self._reverb_damp) + comb_filter_store[comb_index] * self._reverb_damp
            comb_filter_store[comb_index] = filtered
            buffer[index] = sample + filtered * feedback
            comb_indices[comb_index] = (index + 1) % buffer.size
            accumulator += delayed

        for allpass_index, buffer in enumerate(allpass_buffers):
            index = allpass_indices[allpass_index]
            buffered = float(buffer[index])
            output = -accumulator + buffered
            buffer[index] = accumulator + buffered * self._reverb_allpass_feedback
            allpass_indices[allpass_index] = (index + 1) % buffer.size
            accumulator = output

        return accumulator

    def _slope_response(self, freqs: np.ndarray, beta: float) -> np.ndarray:
        safe = np.maximum(freqs, 0.1)
        reference = 1000.0
        response = np.power(safe / reference, -beta / 2.0)
        response[0] = response[1] if response.size > 1 else 1.0
        return np.clip(response, 0.0, 32.0)

    def _composite_band_response(self, freqs: np.ndarray, params: EngineParams) -> np.ndarray:
        nyquist = self.sample_rate / 2
        center = min(max(params.center_hz, 0.1), nyquist)
        bandwidth = min(max(params.bandwidth_hz, 0.1), nyquist * 2)
        response = self._single_band_response(
            freqs,
            center,
            bandwidth,
            params.tail_sharpness,
        )

        peak = np.max(response)
        if peak <= 1e-6:
            return np.ones_like(freqs)
        return response / peak

    def _single_band_response(
        self,
        freqs: np.ndarray,
        center: float,
        bandwidth: float,
        tail_sharpness: float,
    ) -> np.ndarray:
        low = max(center - bandwidth / 2.0, 0.1)
        high = min(center + bandwidth / 2.0, self.sample_rate / 2)
        softness = 10 ** (tail_sharpness * 3.0) - 1.0

        if softness > 900.0:
            return np.ones_like(freqs)

        if softness < 0.03:
            return ((freqs >= low) & (freqs <= high)).astype(np.float32)

        low_edge = np.maximum(low, 0.1)
        high_edge = np.maximum(high, low_edge + 1e-3)
        left = 1.0 / (1.0 + np.power(np.maximum(low_edge / np.maximum(freqs, 0.1), 1e-6), 1.0 / softness))
        right = 1.0 / (1.0 + np.power(np.maximum(np.maximum(freqs, 0.1) / high_edge, 1e-6), 1.0 / softness))
        return (left * right).astype(np.float32)

    def _ensure_filter(self, params: EngineParams) -> None:
        tap_count = self._select_filter_tap_count(params.bandwidth_hz)
        signature = (
            round(float(params.slope_beta), 4),
            round(float(params.center_hz), 4),
            round(float(params.bandwidth_hz), 4),
            round(float(params.tail_sharpness), 5),
            tap_count,
        )
        if signature == self._filter_signature:
            return

        design_fft_size = self._select_design_fft_size(tap_count)
        design_freqs = np.fft.rfftfreq(design_fft_size, d=1.0 / self.sample_rate)
        response = self._slope_response(design_freqs, params.slope_beta)
        response *= self._composite_band_response(design_freqs, params)
        taps = self._design_fir(response, tap_count, design_fft_size)
        energy = float(np.sqrt(np.sum(np.square(taps))))
        if energy > 1e-6:
            taps = taps / energy

        previous_taps = self._filter_taps.copy()
        previous_state = self._filter_state.copy()
        self._filter_tap_count = tap_count
        self._filter_taps = taps.astype(np.float32)
        state_size = self._filter_taps.size - 1
        if state_size <= 0:
            self._filter_state = np.zeros(0, dtype=np.float32)
        elif previous_state.size >= state_size:
            self._filter_state = previous_state[-state_size:].astype(np.float32, copy=False)
        else:
            self._filter_state = np.zeros(state_size, dtype=np.float32)
            if previous_state.size:
                self._filter_state[-previous_state.size :] = previous_state

        if self._filter_signature is not None and previous_taps.size:
            self._fade_filter_taps = previous_taps
            self._fade_filter_state = previous_state
            self._filter_crossfade_remaining = self._filter_crossfade_total
        else:
            self._fade_filter_taps = np.array([1.0], dtype=np.float32)
            self._fade_filter_state = np.zeros(0, dtype=np.float32)
            self._filter_crossfade_remaining = 0
        self._filter_signature = signature

    def _select_filter_tap_count(self, bandwidth: float) -> int:
        safe_bandwidth = max(min(float(bandwidth), self.sample_rate / 2), 1.0)
        target = int(np.ceil(3.5 * self.sample_rate / safe_bandwidth))
        tap_count = min(max(target, self._min_filter_tap_count), self._max_filter_tap_count)
        if tap_count % 2 == 0:
            tap_count += -1 if tap_count >= self._max_filter_tap_count else 1
        return tap_count

    def _select_design_fft_size(self, tap_count: int) -> int:
        size = max(self._min_design_fft_size, tap_count * 4)
        return 1 << (size - 1).bit_length()

    def _design_fir(self, magnitude: np.ndarray, tap_count: int, design_fft_size: int) -> np.ndarray:
        impulse = np.fft.irfft(np.asarray(magnitude, dtype=np.float64), n=design_fft_size)
        impulse = np.fft.fftshift(impulse)
        half = tap_count // 2
        center = impulse.size // 2
        taps = impulse[center - half : center + half + 1].copy()
        taps *= np.hanning(tap_count)
        if not np.any(np.abs(taps) > 0.0):
            taps[half] = 1.0
        return taps

    def _stream_filter(self, block: np.ndarray) -> np.ndarray:
        filtered, self._filter_state = self._apply_fir(block, self._filter_taps, self._filter_state)
        if self._filter_crossfade_remaining <= 0:
            return filtered

        fading, self._fade_filter_state = self._apply_fir(block, self._fade_filter_taps, self._fade_filter_state)
        completed = self._filter_crossfade_total - self._filter_crossfade_remaining
        progress = (completed + np.arange(1, block.size + 1, dtype=np.float32)) / float(self._filter_crossfade_total)
        progress = np.clip(progress, 0.0, 1.0)
        blended = fading * (1.0 - progress) + filtered * progress
        self._filter_crossfade_remaining = max(self._filter_crossfade_remaining - block.size, 0)
        if self._filter_crossfade_remaining == 0:
            self._fade_filter_taps = np.array([1.0], dtype=np.float32)
            self._fade_filter_state = np.zeros(0, dtype=np.float32)
        return blended.astype(np.float32, copy=False)

    def _apply_fir(self, block: np.ndarray, taps: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if taps.size == 1:
            return block.copy(), np.zeros(0, dtype=np.float32)

        buffered = np.concatenate((state, block))
        filtered = np.convolve(buffered, taps, mode="valid")
        next_state = buffered[-(taps.size - 1) :].astype(np.float32, copy=False)
        return filtered.astype(np.float32, copy=False), next_state

    def _next_gain_block(self, target_gain: float, frames: int) -> np.ndarray:
        if frames <= 0:
            return np.zeros(0, dtype=np.float32)

        smoothing_samples = max(int(self.sample_rate * self._gain_smoothing_seconds), 1)
        alpha = float(np.exp(-1.0 / smoothing_samples))
        start = self._output_gain
        steps = np.arange(1, frames + 1, dtype=np.float64)
        gains = target_gain + (start - target_gain) * np.power(alpha, steps)
        self._output_gain = float(gains[-1])
        return gains.astype(np.float32)
