"""Tkinter front end: knobs, filter response, spectrum analyser and waveform scope."""

from __future__ import annotations

import math
import tkinter as tk
from dataclasses import dataclass

import numpy as np

from noise_generator.dsp import AudioEngine


@dataclass
class KnobSpec:
    key: str
    label: str
    minimum: float
    maximum: float
    default: float
    unit: str
    logarithmic: bool = False
    infinite_high: bool = False
    decimals: int = 3


@dataclass(frozen=True)
class Theme:
    app_bg: str
    shell_bg: str
    panel_bg: str
    panel_border: str
    text_primary: str
    text_secondary: str
    text_muted: str
    knob_bg: str
    knob_face_outer: str
    knob_face_inner: str
    knob_tick: str
    knob_pointer: str
    knob_center: str
    entry_bg: str
    entry_fg: str
    plot_bg: str
    plot_grid_a: str
    plot_grid_b: str
    plot_grid_vertical: str
    plot_title: str
    button_bg: str
    button_fg: str
    button_active_bg: str
    button_active_fg: str
    output_off_bg: str
    output_off_fg: str
    output_on_bg: str
    output_on_fg: str
    filter_slope: str
    filter_band: str
    spectrum: str
    spectrum_average: str
    waveform: str


LIGHT_THEME = Theme(
    app_bg="#ece8df",
    shell_bg="#ece8df",
    panel_bg="#f7f3ea",
    panel_border="#b8b0a1",
    text_primary="#3b3427",
    text_secondary="#645a49",
    text_muted="#7a6d5b",
    knob_bg="#f7f3ea",
    knob_face_outer="#fffdf8",
    knob_face_inner="#dfd7c7",
    knob_tick="#7a7468",
    knob_pointer="#b2602b",
    knob_center="#8a4c24",
    entry_bg="#fffdf7",
    entry_fg="#2c2418",
    plot_bg="#fffcf5",
    plot_grid_a="#ddd5c7",
    plot_grid_b="#d0c6b4",
    plot_grid_vertical="#d8cfbe",
    plot_title="#5d584b",
    button_bg="#ded4c3",
    button_fg="#342c20",
    button_active_bg="#cabd9f",
    button_active_fg="#211c14",
    output_off_bg="#d6ccbb",
    output_off_fg="#342d21",
    output_on_bg="#b7d77c",
    output_on_fg="#23300d",
    filter_slope="#c68a2f",
    filter_band="#3d7b94",
    spectrum="#4b8a59",
    spectrum_average="#2c5e39",
    waveform="#b2602b",
)


DARK_THEME = Theme(
    app_bg="#071012",
    shell_bg="#071012",
    panel_bg="#0c1417",
    panel_border="#294147",
    text_primary="#d6ff7c",
    text_secondary="#79c7c4",
    text_muted="#82c7c1",
    knob_bg="#11181b",
    knob_face_outer="#0b0f10",
    knob_face_inner="#152327",
    knob_tick="#86d8cf",
    knob_pointer="#ffd063",
    knob_center="#ff9f63",
    entry_bg="#091114",
    entry_fg="#f7ffc0",
    plot_bg="#071012",
    plot_grid_a="#122328",
    plot_grid_b="#153138",
    plot_grid_vertical="#102127",
    plot_title="#c9ff79",
    button_bg="#162428",
    button_fg="#d9ffd6",
    button_active_bg="#b4ff5e",
    button_active_fg="#0d1308",
    output_off_bg="#162428",
    output_off_fg="#d9ffd6",
    output_on_bg="#b4ff5e",
    output_on_fg="#0d1308",
    filter_slope="#ffd063",
    filter_band="#8bf7ff",
    spectrum="#7dffb0",
    spectrum_average="#d8ff8f",
    waveform="#ff9366",
)


class ScopeKnob(tk.Frame):
    def __init__(self, master: tk.Misc, spec: KnobSpec, callback, theme: Theme):
        super().__init__(master, bg=theme.knob_bg, highlightthickness=1, highlightbackground=theme.panel_border)
        self.spec = spec
        self.callback = callback
        self.theme = theme
        self._drag_origin = 0
        self.value = spec.default

        self.label = tk.Label(
            self,
            text=spec.label.upper(),
            bg=theme.knob_bg,
            fg=theme.text_secondary,
            font=("Helvetica Neue", 9, "bold"),
        )
        self.label.pack(pady=(6, 0))

        self.canvas = tk.Canvas(
            self,
            width=100,
            height=100,
            bg=theme.knob_bg,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack(padx=8, pady=4)
        self.canvas.bind("<Button-1>", self._start_drag)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<MouseWheel>", self._on_wheel)

        self.entry = tk.Entry(
            self,
            justify="center",
            relief="flat",
            bd=0,
            bg=theme.entry_bg,
            fg=theme.entry_fg,
            insertbackground=theme.entry_fg,
            font=("Menlo", 9),
        )
        self.entry.pack(fill="x", padx=10, pady=(0, 8))
        self.entry.bind("<Return>", self._submit_entry)
        self.entry.bind("<FocusOut>", self._submit_entry)
        self.set_value(spec.default, emit=False)

    def apply_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.configure(bg=theme.knob_bg, highlightbackground=theme.panel_border)
        self.label.configure(bg=theme.knob_bg, fg=theme.text_secondary)
        self.canvas.configure(bg=theme.knob_bg)
        self.entry.configure(bg=theme.entry_bg, fg=theme.entry_fg, insertbackground=theme.entry_fg)
        self._draw()

    def set_value(self, value: float, emit: bool = True) -> None:
        clipped = min(max(value, self.spec.minimum), self.spec.maximum)
        self.value = clipped
        self._draw()
        self.entry.delete(0, tk.END)
        if self.spec.infinite_high and math.isclose(clipped, self.spec.maximum):
            formatted = f"inf {self.spec.unit}".strip()
        else:
            formatted = f"{clipped:.{self.spec.decimals}f} {self.spec.unit}".strip()
        self.entry.insert(0, formatted)
        if emit:
            self.callback(self.spec.key, clipped)

    def _start_drag(self, event) -> None:
        self._drag_origin = event.y

    def _on_drag(self, event) -> None:
        delta = (self._drag_origin - event.y) / 220.0
        self._drag_origin = event.y
        ratio = min(max(self._value_to_ratio(self.value) + delta, 0.0), 1.0)
        self.set_value(self._ratio_to_value(ratio))

    def _on_wheel(self, event) -> None:
        delta = 0.015 if event.delta > 0 else -0.015
        ratio = min(max(self._value_to_ratio(self.value) + delta, 0.0), 1.0)
        self.set_value(self._ratio_to_value(ratio))

    def _submit_entry(self, _event) -> None:
        raw = self.entry.get().strip().lower().replace(self.spec.unit.lower(), "").strip()
        if raw in {"inf", "infinite", "infinity"} and self.spec.infinite_high:
            self.set_value(self.spec.maximum)
            return
        try:
            self.set_value(float(raw))
        except ValueError:
            self.set_value(self.value, emit=False)

    def _ratio_to_value(self, ratio: float) -> float:
        if self.spec.infinite_high and ratio >= 0.999:
            return self.spec.maximum
        if self.spec.logarithmic:
            low = math.log10(self.spec.minimum)
            high = math.log10(self.spec.maximum)
            return 10 ** (low + (high - low) * ratio)
        return self.spec.minimum + (self.spec.maximum - self.spec.minimum) * ratio

    def _value_to_ratio(self, value: float) -> float:
        value = min(max(value, self.spec.minimum), self.spec.maximum)
        if self.spec.logarithmic:
            low = math.log10(self.spec.minimum)
            high = math.log10(self.spec.maximum)
            return (math.log10(value) - low) / (high - low)
        return (value - self.spec.minimum) / (self.spec.maximum - self.spec.minimum)

    def _draw(self) -> None:
        self.canvas.delete("all")
        cx = 50
        cy = 50
        radius = 35
        self.canvas.create_oval(
            10, 10, 90, 90, fill=self.theme.knob_face_outer, outline=self.theme.panel_border, width=2
        )
        self.canvas.create_oval(
            15, 15, 85, 85, fill=self.theme.knob_face_inner, outline=self.theme.panel_border, width=2
        )
        for step in range(13):
            angle = math.radians(-220 + (260 / 12) * step)
            outer = radius + 7
            inner = radius - (7 if step % 3 == 0 else 3)
            self.canvas.create_line(
                cx + math.cos(angle) * inner,
                cy + math.sin(angle) * inner,
                cx + math.cos(angle) * outer,
                cy + math.sin(angle) * outer,
                fill=self.theme.knob_tick,
                width=2 if step % 3 == 0 else 1,
            )
        ratio = self._value_to_ratio(self.value)
        angle = math.radians(-220 + 260 * ratio)
        self.canvas.create_line(
            cx,
            cy,
            cx + math.cos(angle) * 27,
            cy + math.sin(angle) * 27,
            fill=self.theme.knob_pointer,
            width=3,
        )
        self.canvas.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, fill=self.theme.knob_center, outline="")


class ScopePlot(tk.Canvas):
    def __init__(self, master: tk.Misc, title: str, theme: Theme, log_x: bool = False):
        super().__init__(
            master,
            width=820,
            height=210,
            bg=theme.plot_bg,
            highlightthickness=1,
            highlightbackground=theme.panel_border,
        )
        self.title = title
        self.log_x = log_x
        self.theme = theme
        self.bind("<Configure>", lambda _event: self._draw_frame())
        self._draw_frame()

    def apply_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.configure(bg=theme.plot_bg, highlightbackground=theme.panel_border)
        self._draw_frame()

    def _draw_frame(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 10)
        height = max(self.winfo_height(), 10)
        self.create_rectangle(1, 1, width - 1, height - 1, outline=self.theme.panel_border, width=1, tags="frame")
        for index in range(1, 8):
            y = index * height / 8
            color = self.theme.plot_grid_a if index % 2 else self.theme.plot_grid_b
            self.create_line(0, y, width, y, fill=color, tags="frame")
        for index in range(1, 10):
            x = index * width / 10
            self.create_line(x, 0, x, height, fill=self.theme.plot_grid_vertical, tags="frame")
        self.create_text(
            14,
            14,
            anchor="nw",
            text=self.title,
            fill=self.theme.plot_title,
            font=("Helvetica Neue", 12, "bold"),
            tags="frame",
        )

    def draw_series(self, x: np.ndarray, y: np.ndarray, color: str, y_min: float, y_max: float) -> None:
        self.delete(color)
        width = max(self.winfo_width(), 10)
        height = max(self.winfo_height(), 10)
        x = np.asarray(x)
        y = np.asarray(y)
        if x.size < 2:
            return
        if self.log_x:
            x = np.log10(np.maximum(x, 0.1))
        x_min = float(np.min(x))
        x_max = float(np.max(x))
        if math.isclose(x_min, x_max):
            return
        xs = 24 + (x - x_min) / (x_max - x_min) * (width - 42)
        ys = 22 + (1.0 - (np.clip(y, y_min, y_max) - y_min) / (y_max - y_min)) * (height - 44)
        points = np.column_stack((xs, ys)).ravel().tolist()
        if len(points) >= 4:
            self.create_line(*points, fill=color, width=2, smooth=True, tags=color)

    def blend_with_background(self, color: str, ratio: float) -> str:
        ratio = min(max(ratio, 0.0), 1.0)
        base = self.theme.plot_bg.lstrip("#")
        target = color.lstrip("#")
        base_rgb = tuple(int(base[index : index + 2], 16) for index in (0, 2, 4))
        target_rgb = tuple(int(target[index : index + 2], 16) for index in (0, 2, 4))
        blended = tuple(
            round(base_value + (target_value - base_value) * ratio)
            for base_value, target_value in zip(base_rgb, target_rgb, strict=False)
        )
        return f"#{blended[0]:02x}{blended[1]:02x}{blended[2]:02x}"


class OscilloscopeApp:
    def __init__(self, engine: AudioEngine):
        self.engine = engine
        self.theme = LIGHT_THEME
        self.root = tk.Tk()
        self.root.title("Noise Generator")
        self.root.configure(bg=self.theme.app_bg)
        self.root.geometry("1540x960")
        self.root.minsize(1320, 860)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.knobs: dict[str, ScopeKnob] = {}
        self._build_ui()
        self.engine.start()
        self._refresh()

    def run(self) -> None:
        self.root.mainloop()

    def _build_ui(self) -> None:
        self.shell = tk.Frame(self.root, bg=self.theme.shell_bg)
        self.shell.pack(fill="both", expand=True, padx=18, pady=18)

        self.header = tk.Frame(
            self.shell, bg=self.theme.panel_bg, highlightthickness=1, highlightbackground=self.theme.panel_border
        )
        self.header.pack(fill="x", pady=(0, 14))

        self.title_block = tk.Frame(self.header, bg=self.theme.panel_bg)
        self.title_block.pack(side="left", padx=18, pady=14)
        self.title_label = tk.Label(
            self.title_block,
            text="DIGITAL NOISE LAB",
            bg=self.theme.panel_bg,
            fg=self.theme.text_primary,
            font=("Helvetica Neue", 28, "bold"),
        )
        self.title_label.pack(anchor="w")
        self.device_label = tk.Label(
            self.title_block,
            text=(
                f"Output device: {self.engine.get_output_device_label()}"
                " | Audio follows the system default output (including Bluetooth headphones)."
            ),
            bg=self.theme.panel_bg,
            fg=self.theme.text_secondary,
            font=("Helvetica Neue", 11),
        )
        self.device_label.pack(anchor="w", pady=(4, 0))

        self.actions = tk.Frame(self.header, bg=self.theme.panel_bg)
        self.actions.pack(side="right", padx=18, pady=14)
        self.theme_button = tk.Button(
            self.actions,
            text="DARK MODE",
            command=self._toggle_theme,
            bg=self.theme.button_bg,
            fg=self.theme.button_fg,
            activebackground=self.theme.button_active_bg,
            activeforeground=self.theme.button_active_fg,
            relief="flat",
            bd=0,
            padx=16,
            pady=14,
            font=("Helvetica Neue", 12, "bold"),
        )
        self.theme_button.pack(side="right")
        self.output_button = tk.Button(
            self.actions,
            text="OUTPUT OFF",
            command=self._toggle_output,
            bg=self.theme.output_off_bg,
            fg=self.theme.output_off_fg,
            activebackground=self.theme.output_on_bg,
            activeforeground=self.theme.output_on_fg,
            relief="flat",
            bd=0,
            padx=16,
            pady=14,
            font=("Helvetica Neue", 12, "bold"),
        )
        self.output_button.pack(side="right", padx=(16, 0))

        self.power_on = False

        self.content = tk.Frame(self.shell, bg=self.theme.shell_bg)
        self.content.pack(fill="both", expand=True)

        self.left = tk.Frame(
            self.content, bg=self.theme.panel_bg, highlightthickness=1, highlightbackground=self.theme.panel_border
        )
        self.left.pack(side="left", fill="y", padx=(0, 14))
        self.right = tk.Frame(
            self.content, bg=self.theme.panel_bg, highlightthickness=1, highlightbackground=self.theme.panel_border
        )
        self.right.pack(side="left", fill="both", expand=True)

        specs = [
            KnobSpec("master_volume", "Master", 0.0, 1.0, 0.2, "amp", False, False, 3),
            KnobSpec("slope_beta", "Slope", -1.0, 2.0, 0.0, "beta", False, False, 2),
            KnobSpec("center_hz", "Band Freq", 0.1, self.engine.sample_rate / 2, 1200.0, "Hz", True, True, 2),
            KnobSpec("bandwidth_hz", "Bandwidth", 0.1, self.engine.sample_rate / 2, 800.0, "Hz", True, True, 2),
            KnobSpec("tail_sharpness", "Tail Width", 0.001, 1.0, 0.2, "shape", True, True, 4),
            KnobSpec("reverb_mix", "Wet / Dry", 0.0, 1.0, 0.0, "mix", False, False, 2),
            KnobSpec("reverb_size", "Reverb Size", 0.0, 1.0, 0.35, "room", False, False, 2),
        ]

        self.knobs_grid = tk.Frame(self.left, bg=self.theme.panel_bg)
        self.knobs_grid.pack(padx=8, pady=8)
        for index, spec in enumerate(specs):
            knob = ScopeKnob(self.knobs_grid, spec, self._update_param, self.theme)
            knob.grid(row=index // 2, column=index % 2, padx=6, pady=6, sticky="nsew")
            self.knobs[spec.key] = knob
            self._update_param(spec.key, spec.default)

        info = (
            "Slope beta: -1 blue, 0 white, 1 pink, 2 brown.\n"
            "Band frequency, bandwidth and tail width move on logarithmic travel.\n"
            "Wet / Dry defaults to fully dry. Type 'inf' in the frequency, bandwidth or tail "
            "fields to jump to the top of the range."
        )
        self.info_label = tk.Label(
            self.left,
            text=info,
            justify="left",
            wraplength=320,
            bg=self.theme.panel_bg,
            fg=self.theme.text_muted,
            font=("Helvetica Neue", 11),
        )
        self.info_label.pack(
            padx=16,
            pady=(4, 16),
            anchor="w",
        )

        self.filter_plot = ScopePlot(self.right, "FILTER RESPONSE", self.theme)
        self.filter_plot.pack(fill="both", expand=True, padx=14, pady=(14, 7))
        self.spectrum_plot = ScopePlot(self.right, "OUTPUT SPECTRUM", self.theme, log_x=True)
        self.spectrum_plot.pack(fill="both", expand=True, padx=14, pady=7)
        self.wave_plot = ScopePlot(self.right, "OUTPUT WAVEFORM", self.theme)
        self.wave_plot.pack(fill="both", expand=True, padx=14, pady=(7, 14))

    def _apply_theme(self) -> None:
        self.root.configure(bg=self.theme.app_bg)
        self.shell.configure(bg=self.theme.shell_bg)
        self.header.configure(bg=self.theme.panel_bg, highlightbackground=self.theme.panel_border)
        self.title_block.configure(bg=self.theme.panel_bg)
        self.title_label.configure(bg=self.theme.panel_bg, fg=self.theme.text_primary)
        self.device_label.configure(bg=self.theme.panel_bg, fg=self.theme.text_secondary)
        self.actions.configure(bg=self.theme.panel_bg)
        self.theme_button.configure(
            text="LIGHT MODE" if self.theme is DARK_THEME else "DARK MODE",
            bg=self.theme.button_bg,
            fg=self.theme.button_fg,
            activebackground=self.theme.button_active_bg,
            activeforeground=self.theme.button_active_fg,
        )
        self.content.configure(bg=self.theme.shell_bg)
        self.left.configure(bg=self.theme.panel_bg, highlightbackground=self.theme.panel_border)
        self.right.configure(bg=self.theme.panel_bg, highlightbackground=self.theme.panel_border)
        self.knobs_grid.configure(bg=self.theme.panel_bg)
        self.info_label.configure(bg=self.theme.panel_bg, fg=self.theme.text_muted)
        for knob in self.knobs.values():
            knob.apply_theme(self.theme)
        self.filter_plot.apply_theme(self.theme)
        self.spectrum_plot.apply_theme(self.theme)
        self.wave_plot.apply_theme(self.theme)
        self._sync_output_button_colors()

    def _toggle_theme(self) -> None:
        self.theme = DARK_THEME if self.theme is LIGHT_THEME else LIGHT_THEME
        self._apply_theme()

    def _sync_output_button_colors(self) -> None:
        if self.power_on:
            bg = self.theme.output_on_bg
            fg = self.theme.output_on_fg
            text = "OUTPUT ON"
        else:
            bg = self.theme.output_off_bg
            fg = self.theme.output_off_fg
            text = "OUTPUT OFF"
        self.output_button.configure(
            text=text,
            bg=bg,
            fg=fg,
            activebackground=self.theme.output_on_bg,
            activeforeground=self.theme.output_on_fg,
        )

    def _toggle_output(self) -> None:
        self.power_on = not self.power_on
        self.engine.set_params(enabled=self.power_on)
        self._sync_output_button_colors()

    def _update_param(self, key: str, value: float) -> None:
        self.engine.set_params(**{key: value})

    def _refresh(self) -> None:
        freqs, slope, band = self.engine.get_display_response()
        slope_db = 20.0 * np.log10(np.maximum(slope, 1e-6))
        band_db = 20.0 * np.log10(np.maximum(band, 1e-6))
        self.filter_plot._draw_frame()
        self.filter_plot.draw_series(freqs, slope_db, self.theme.filter_slope, -42.0, 24.0)
        self.filter_plot.draw_series(freqs, band_db, self.theme.filter_band, -42.0, 6.0)

        spectrum_freqs, spectrum, spectrum_average, waveform = self.engine.get_snapshot()
        valid = spectrum_freqs > 0.1
        self.spectrum_plot._draw_frame()
        current_color = self.spectrum_plot.blend_with_background(self.theme.spectrum, 0.45)
        self.spectrum_plot.draw_series(spectrum_freqs[valid], spectrum[valid], current_color, -120.0, 12.0)
        self.spectrum_plot.draw_series(
            spectrum_freqs[valid], spectrum_average[valid], self.theme.spectrum_average, -120.0, 12.0
        )

        time_axis = np.linspace(-waveform.size / self.engine.sample_rate, 0.0, waveform.size)
        self.wave_plot._draw_frame()
        self.wave_plot.draw_series(time_axis, waveform * 2.0, self.theme.waveform, -2.2, 2.2)
        self.root.after(50, self._refresh)

    def _close(self) -> None:
        self.engine.stop()
        self.root.destroy()
