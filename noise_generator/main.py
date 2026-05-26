from __future__ import annotations

from noise_generator.dsp import AudioEngine
from noise_generator.ui import OscilloscopeApp


def main() -> int:
    app = OscilloscopeApp(AudioEngine())
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())