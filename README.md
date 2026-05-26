# Noise Generator

Vintage-style realtime noise generator with spectral shaping and band-pass controls.

**Prerequisiti**

- Python 3.10 o superiore (il progetto richiede `>=3.10`)
- Consigliato usare un ambiente virtuale (venv/virtualenv/conda)
- Dipendenze principali:
  - `numpy>=1.26`
  - `sounddevice>=0.4.7`

Installazione rapida:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Il comando `pip install -e .` usa il `pyproject.toml` del progetto per installare le dipendenze in editable mode.

**Esecuzione**

Per avviare l'applicazione in modalità grafica:

```bash
python3 -m noise_generator.main
```

Oppure, dopo l'installazione, è disponibile lo script console:

```bash
noise-generator
```

Note:

- Su macOS l'output audio userà il device di sistema (incluse le cuffie Bluetooth).
- Se incontrassi permessi o problemi audio, prova a cambiare device o controllare che `sounddevice` abbia accesso al sistema audio.

Se vuoi, posso aggiungere esempi di configurazione, badge o istruzioni di packaging (wheel).