# Whisper Voice Assistant

[![Python and speech checks](https://github.com/kushaldave002/Whisper_Voice_Assistant/actions/workflows/checks.yml/badge.svg)](https://github.com/kushaldave002/Whisper_Voice_Assistant/actions/workflows/checks.yml)

Transcribe an English recording locally or get a spoken reply. Use the browser
microphone or send a file to the FastAPI server.

## Try transcription on a CPU

With Docker running, use the following commands in a terminal.

```bash
git clone https://github.com/kushaldave002/Whisper_Voice_Assistant.git
cd Whisper_Voice_Assistant
docker build --target transcription -t whisper-stt .
docker run --rm -p 127.0.0.1:8000:8000 -v whisper-cache:/root/.cache whisper-stt
```

The first launch downloads Whisper `tiny.en`. Wait for startup to finish, open
[localhost:8000](http://localhost:8000), allow microphone access, record a
short sentence and stop. The page shows the transcript and processing time.
To use a file instead, run this from a second terminal with your own WAV file.

```bash
curl -fsS -F audio=@question.wav http://localhost:8000/transcribe
```

The JSON response contains `text` and `stt_ms`. In this mode
`GET /health` reports `transcribe_only: true` and `POST /talk` returns 503.
For spoken replies, stop this container and use the default Docker build below.
See the [changelog](CHANGELOG.md) and [contribution guide](CONTRIBUTING.md).

## Full assistant

```
microphone ──► Whisper (speech-to-text) ──► Qwen2.5-0.5B-Instruct (reply) ──► Kokoro-82M (text-to-speech) ──► speaker
                PyTorch, CPU/CUDA             PyTorch, CPU/CUDA                  PyTorch, CPU/CUDA
```

All three models are open source PyTorch models served behind one FastAPI app. Audio goes to the server you run. For local-only processing, run the server on the same computer as your browser. Model downloads require network access on first use.

Licensed under the [MIT License](LICENSE).

## Why this exists

Hosted speech APIs are easy, but every utterance leaves the machine, pricing is usage-based, and you cannot swap the speech or language model. This repo is a small, inspectable stack for the other case: a developer who wants speech-to-text, a short reply, and speech back, using only open weights, on hardware they control.

It is infrastructure for local voice apps, not a chatbot product:

- One process owns the full turn (`POST /talk`: audio in, spoken reply out).
- Models load once at startup and stay warm, so a request does not pay load time.
- Whisper size, the reply model, and the Kokoro voice are environment variables.
- `evaluate.py` measures word error rate, latency, real-time factor, and peak GPU memory across Whisper sizes and FP16 vs FP32, so the size you ship is a measured choice.

## What's in the repo

| File | Purpose |
|---|---|
| `app.py` | FastAPI server: `POST /talk` (audio in, spoken reply out), `POST /transcribe`, `GET /health`, browser UI at `/` |
| `voice_ui/index.html` | Minimal browser client: record from the mic, send to `/talk`, play the reply |
| `evaluate.py` | Benchmarks Whisper `tiny` / `base` / `small` on LibriSpeech: WER, latency, real-time factor, peak GPU memory, FP16 vs FP32 |
| `results.md` | Output of `evaluate.py` on a GPU |
| `Dockerfile` | CPU image with ffmpeg and espeak-ng. Use the host or Colab path below for CUDA. |
| `pyproject.toml` | Installable package metadata (`pip install .`) |

## GPU inference optimizations

- **FP16 inference.** On CUDA, Whisper decodes in half precision and the LLM weights are cast to `float16`, cutting memory traffic and using tensor cores. `evaluate.py` measures FP16 against FP32 on the same model.
- **Warm model loading.** All models are loaded onto the GPU once at startup (FastAPI `lifespan`) and run once on dummy input, so no request pays model-load or CUDA kernel-initialization cost. `evaluate.py` reports the load time this avoids per request.
- **Accurate GPU timing.** Latency measurements call `torch.cuda.synchronize()` before stopping the clock, because CUDA kernels run asynchronously.
- **Model-size trade-off.** The Whisper size is a single env var (`WHISPER_MODEL`), which you can tune using the benchmark below.

## Install

For the [published Python package](https://pypi.org/project/whisper-voice-assistant/0.2.0/), use a fresh Python 3.10–3.12 virtual environment with ffmpeg and espeak-ng installed on the host.

```bash
python -m pip install whisper-voice-assistant==0.2.0
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [localhost:8000](http://localhost:8000) after the models load. For development from a source checkout, use the following instead.

```bash
pip install -r requirements.txt
# or, to install the project itself:
pip install .
```

Needs Python 3.10–3.12, `ffmpeg`, and ideally an NVIDIA GPU (it falls back to CPU in FP32).

## Run it on a GPU (Google Colab)

Runtime → Change runtime type → **T4 GPU**, then:

```python
!git clone https://github.com/kushaldave002/Whisper_Voice_Assistant.git
%cd Whisper_Voice_Assistant
!pip install -q -r requirements.txt
!apt-get -qq install -y espeak-ng   # Kokoro's fallback for words it can't pronounce
```

Benchmark Whisper (writes `results.md`):

```python
!python evaluate.py
```

Start the server and open the voice UI:

```python
!nohup uvicorn app:app --port 8000 > server.log 2>&1 &
!timeout 900 bash -c 'until grep -q "Models warm" server.log; do sleep 5; done'; tail -n 3 server.log  # first run downloads the models
from google.colab.output import eval_js
print(eval_js("google.colab.kernel.proxyPort(8000)"))   # open this URL, click "Start talking"
```

## Run it locally

Built for Linux + CUDA; on macOS the espeak-ng library bundled with Kokoro fails to load its data, so use Colab there.

```bash
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000, or call the API directly:

```bash
curl -s -F audio=@question.wav http://localhost:8000/talk -D - -o reply.wav
curl -s -F audio=@question.wav http://localhost:8000/transcribe
```

`/talk` returns the spoken reply as `audio/wav`. The transcript, the reply text and per-stage latency (`stt`, `llm`, `tts` in ms) come back in the `X-Transcript`, `X-Reply` and `X-Latency-Ms` headers.

Configuration (env vars): `WHISPER_MODEL` (default `base`), `LLM_MODEL` (default `Qwen/Qwen2.5-0.5B-Instruct`), `VOICE` (Kokoro voice, default `af_heart`).

## Docker (CPU)

```bash
docker build -t whisper-voice-assistant .
docker run --rm -p 127.0.0.1:8000:8000 whisper-voice-assistant
```

The image installs ffmpeg and espeak-ng and serves the same app. It does not include CUDA. For GPU latency, run on the host or in Colab as above.

## Results

Whisper on LibriSpeech test clips, measured with `python evaluate.py`. The script generates a local `results.md` containing word error rate, mean latency per clip, real-time factor, peak GPU memory and load time for each model size in FP16 and FP32.

## Upload behavior

Send a multipart field named `audio` to either POST route. Empty or undecodable
audio returns HTTP 400, files above 10 MiB return 413, and a missing field returns
422. The limit applies to the uploaded file before decoding. It does not bound
decoded duration or the multipart data buffered by the server. Use short clips.
Keep the service on localhost because it has no authentication.

## Limitations

- Requests are handled one at a time on a single GPU. Serving many users would need a worker queue with request batching.
- Each `/talk` call is a single turn; conversation history is not kept between requests.
- English only (`language="en"`, Kokoro American English voice).

## Checking a package change

Run `python tests/check_wheel.py` from the repository root with Python 3.10–3.12,
pip, setuptools (61+) and wheel installed. This builds and installs the wheel in
a temporary directory and checks the browser page without downloading models.
For UI changes, also start the server and try a short recording in the browser.
Include your Python version and test results in the pull request.

## License

[MIT](LICENSE).

See [CONTRIBUTING.md](CONTRIBUTING.md) for the CPU-only test suite and bug reporting guide.
