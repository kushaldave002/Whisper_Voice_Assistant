# Changelog

## 0.2.0

- Run Whisper alone with the transcription Docker target. The browser displays
  text and processing time without starting a language model or speech synthesizer.
- Include the browser page in Python wheels and check it after installation.
- Return explicit errors for empty, invalid and oversized audio uploads.
- Test the HTTP routes on Python 3.10–3.12 and exercise CPU transcription with
  synthetic speech in Docker.

## 0.1.0

Initial local conversation pipeline with Whisper, Qwen and Kokoro, plus a
LibriSpeech evaluation script.
