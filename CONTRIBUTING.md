# Contributing

## Reproduce a problem

Start with a short, non-sensitive clip. Report the operating system, Python and
ffmpeg versions, CPU or GPU, model names, endpoint, HTTP status, and the smallest
steps that reproduce the problem. Include expected and actual behavior.
Remove recordings, transcripts, access tokens and local paths from logs.

## Check a change

Use Python 3.10–3.12 in a fresh virtual environment. From the project root run

```sh
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
python tests/check_wheel.py
```

The route tests replace model and decoder calls. The wheel test installs into
a temporary directory and compares the installed browser page with the source.
Neither test downloads model weights.

For changes to inference, follow the README setup and test a short clip against
both POST routes. Check that the transcript matches the clip, playback works,
and the latency header lists all three stages. Report hardware, model settings
and any checks you skipped. For benchmark comparisons use the same clips,
precision and hardware for both revisions.

## Send a pull request

Describe the user-visible problem and how to reproduce it, add a regression
test where practical, and list the checks you ran. Keep generated models,
recordings and benchmark datasets out of the commit.
