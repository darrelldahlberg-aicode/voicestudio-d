# VoiceStudio — VoxCPM2 Engine

VoxCPM2 (OpenBMB) is the studio-quality option: native 48 kHz output,
zero-shot voice cloning, and — uniquely among VoiceStudio's engines —
**voice design**: creating a synthetic voice from a text description
("young female, warm tone, British accent") with no reference audio at all.

## Audio creation in this fork

A fresh backend uses VoxCPM2 for speech. An explicit request engine, an environment engine setting, or a saved engine choice takes precedence, in that order. A legacy install with only an explicit `OMNIVOICE_MODEL` checkpoint keeps using OmniVoice. Install the VoxCPM2 runtime in Model Catalogue and download its weights. Review the model notice there if prompted.

With this fork's backend running locally, render two WAV files through the normal generation endpoint. Both requests use the default engine. The copy and voice are synthetic test material.

```python
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

takes = {
    "English": "Looking for a sofa with room for everyone? Try the corner seat first. Stretch out, settle in, and see how it feels. Seven hundred ninety-nine dollars. Shop now.",
    "Spanish": "¿Buscas un sofá para toda la familia? Prueba primero el asiento de la esquina. Estírate y ponte cómodo. El precio es de setecientos noventa y nueve dólares. Compra hoy.",
}
for language, text in takes.items():
    body = urlencode({"text": text, "language": language}).encode()
    req = Request("http://127.0.0.1:3900/generate", data=body)
    with urlopen(req, timeout=1200) as response:
        Path(f"sofa-{language.lower()}.wav").write_bytes(response.read())
```

Listen for a natural pause after the question, clear pronunciation of “sofa” or “sofá,” and an unhurried call to action. Record render time and retakes when comparing engines.

### CPU pilot on a memory-constrained workstation

The stock VoxCPM 2.0.3 loader stopped during initialization on a 9.7 GiB Linux CPU host. For a test on similar hardware, the [opt-in CPU loader patch](../../patches/voxcpm-2.0.3-cpu-pilot.patch) avoids a second full copy of the model. Inference uses the original checkpoint and checks all parameter names when loading. The patch applies only to unadapted CPU inference with the pilot flag enabled.

Use a disposable Python environment outside a Git checkout. The tested environment used Python 3.12, CPU builds of PyTorch and torchaudio 2.8.0, VoxCPM 2.0.3, and Accelerate 1.16.0. Apply the patch to this environment only:

1. Install the versions above and the backend dependencies. Use the engine environment's Python to print its package directory with `python -c "import sysconfig; print(sysconfig.get_path('purelib'))"`.
2. From that directory, run `git apply --check <absolute-patch-path>` and then `git apply <absolute-patch-path>`.
3. Set `VOXCPM_CPU_PILOT=1` in the backend process environment. Start the fork using the patched Python environment and run the bilingual check above. If using an isolated engine runtime, patch its environment and confirm it receives the flag.

To restore the stock loader, unset the flag. To remove the patch, run `git apply -R <absolute-patch-path>` from the same directory. A newer VoxCPM release needs its own compatibility check.

## When to pick it

- You want voice design without a reference clip.
- You want the highest output sample rate (48 kHz vs OmniVoice's 24 kHz).
- Your language is among its 30 supported languages: Arabic, Burmese,
  Chinese, Danish, Dutch, English, Finnish, French, German, Greek, Hebrew,
  Hindi, Indonesian, Italian, Japanese, Khmer, Korean, Lao, Malay,
  Norwegian, Polish, Portuguese, Russian, Spanish, Swahili, Swedish,
  Tagalog, Thai, Turkish, Vietnamese.

## Requirements

- Python ≥ 3.10, PyTorch ≥ 2.5.
- CUDA ≥ 12 recommended for full speed; MPS (Apple Silicon) and CPU also
  work; Linux ROCm uses a matching HIP PyTorch build.

## Setup

Install the package into VoiceStudio's Python environment:

```bash
pip install "voxcpm>=2.0.3"
```

That is a version **floor**, not a pin — an older install still works, but
the engine logs an upgrade hint at load time. Then select the engine via
**Model Catalogue** or `OMNIVOICE_TTS_BACKEND=voxcpm2`.

## Model selection

| Variable | Default | Meaning |
| --- | --- | --- |
| `OMNIVOICE_VOXCPM_MODEL` | `openbmb/VoxCPM2` | HuggingFace checkpoint to load |
| `OMNIVOICE_VOXCPM_DEVICE` | *(automatic)* | Device for the one-click install (`cpu`, `cuda`, `cuda:1`); overrides the GPU check below |

The first use downloads a multi-GB checkpoint from HuggingFace. A download
interrupted near the end used to abort the load outright
([#1224](https://github.com/debpalash/VoiceStudio/issues/1224)); the load is
now retried once with a fresh client. See
[downloading-models.md](../downloading-models.md).

## Behaviour notes

- **Voice design:** provide a description and no reference audio. VoiceStudio
  passes it in the native `(description)text` format; there is no separate
  `voice_description` argument in VoxCPM 2.0.3.
- **Cloning:** the reference clip is prepared before use (edge-silence trim
  and a cap at the first 30 seconds) so dead air in a raw clip doesn't
  condition the output; on any prep problem the raw clip is used as-is. When
  the cap cuts the clip, its whole-clip transcript no longer matches, so it is
  ignored and the capped clip clones as a plain reference.
- **Style instructions** (the Style field, API `instruct`, or a leading
  `(instruction)` in the text) use controllable cloning: the reference supplies
  timbre, without the saved transcript forcing continuation of its delivery.
- **Plain cloning** with a reference and transcript retains upstream continuation
  mode. A transcript without reference audio is ignored. These mappings follow
  the [VoxCPM 2.0.3 examples](https://github.com/OpenBMB/VoxCPM/blob/2.0.3/README.md#-voice-design)
  in both the managed sidecar and in-process adapter.
- VoxCPM2 emits mastered, studio-grade audio, so VoiceStudio **skips its
  shared mastering chain** (which is tuned for 24 kHz engines) — only benign
  loudness normalization applies.
- A trailing-silence guard trims long near-silent tails from generations,
  keeping a short natural tail.

## Known limits

- Slower than the lightweight CPU engines — see
  [benchmarks.md](../benchmarks.md) and [performance.md](../performance.md).
- Language coverage is 30 languages; for anything else use the default
  [OmniVoice](omnivoice.md) engine ([languages.md](../languages.md)).

## One-click install

Click **Install** in **Model Catalogue → VoxCPM2**. VoiceStudio
puts VoxCPM2 in its own Python environment under its data directory and runs
it there, in a separate process. It installs the CUDA build of PyTorch on an
NVIDIA GPU, a matching ROCm build on Linux ROCm hosts, the CPU build on other
Windows and Linux machines, and the regular build on Apple Silicon.

Nothing it installs touches VoiceStudio itself or any other engine, and
**Delete** in the same row removes only that folder. An existing
`pip install voxcpm` setup keeps working as it is. The button is not offered
on Intel Macs, where no PyTorch build it needs exists. The model weights
download on first use.

Current CUDA builds of PyTorch no longer include kernels for older NVIDIA
GPUs such as the GTX 10 series (Pascal). When the installed build cannot run
on your GPU, VoxCPM2 loads on the CPU instead and says so in the backend log.
It works, but slowly: expect minutes per sentence, and it needs a lot of
system RAM. Set `OMNIVOICE_VOXCPM_DEVICE` to choose the device yourself.

## Troubleshooting

- Engine shows unavailable: the `voxcpm` package isn't installed — run the
  `pip install` above and restart VoiceStudio.
- Repeated first-download failures: check connectivity/HF access, then see
  [install/troubleshooting.md](../install/troubleshooting.md).

See also: [expressive-speech.md](../expressive-speech.md),
[disk usage](disk-usage.md).
