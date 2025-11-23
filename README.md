# PDF to Audiobook Converter

## Overview

This project provides a command-line Python utility to transform PDF documents into natural-sounding audiobooks. It handles text extraction (falling back to OCR for scanned pages), groups pages into chunks to avoid TTS limits, supports retry/backoff for transient API errors, and merges per-chunk audio into a single MP3 file. The tool exposes simple CLI flags (`-i/--input`, `-o/--output`) and is designed to be extendable for different TTS backends and voices.

## Key Features

- Input/Output: `-i/--input` PDF, `-o/--output` MP3.
- OCR fallback: Uses OCR when page-extracted text is insufficient (scanned pages).
- Chunking: Splits content into safe-size chunks to avoid TTS length/context limits.
- Robust TTS calls: Retries with exponential backoff on transient errors.
- Merging & Cleanup: Merges WAV chunks into a single MP3 and removes temporary files on success.
- Minimal CLI: Easy to script and integrate into pipelines.

## Quickstart

1. Create and activate a virtual environment (recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install Python dependencies:

```bash
pip install -r requirements.txt
# or, if you don't have a requirements file, install:
pip install google-generativeai pymupdf pytesseract pydub Pillow tqdm python-dotenv
```

3. Install system dependency `ffmpeg` (used by `pydub`):

```bash
# Debian/Ubuntu
sudo apt-get update && sudo apt-get install -y ffmpeg

# macOS (Homebrew)
brew install ffmpeg
```

4. Configure your Google API key (or other TTS credentials):

```bash
# Create a .env file with:
echo "GOOGLE_API_KEY=your_api_key_here" > .env
```

5. Run the converter:

```bash
python3 pdf-audiobook-generator.py -i book.pdf -o audiobook.mp3
```

## Troubleshooting

- If you see errors about missing libraries, ensure your virtualenv is active and dependencies are installed.
- If TTS calls fail, check that `GOOGLE_API_KEY` is set and has the correct permissions.