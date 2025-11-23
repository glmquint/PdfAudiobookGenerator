import os
import io
import time
import glob
import wave
import json
import logging
from typing import List, Dict

import sys
import argparse as _early_argparse

# If the user only requests help, print it and exit before importing
# heavy optional libraries so `-h` works even when dependencies are missing.
if "-h" in sys.argv or "--help" in sys.argv:
    _p = _early_argparse.ArgumentParser(description="Convert a PDF to an audiobook (MP3).")
    _p.add_argument("-i", "--input", dest="input_pdf", help="Input PDF file", default="book.pdf")
    _p.add_argument("-o", "--output", dest="output_audio", help="Output audio file (mp3)", default="audiobook.mp3")
    _p.print_help()
    sys.exit(0)

import fitz  # pymupdf
import pytesseract
from PIL import Image
from tqdm import tqdm
from pydub import AudioSegment
from dotenv import load_dotenv
import google.generativeai as genai
import argparse


# --- Configuration ---
# Load API Key from .env file or set directly
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
'''
if not API_KEY:
  from google.colab import userdata
  API_KEY = userdata.get('GOOGLE_API_KEY')
'''

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PDFToAudiobook:
    def __init__(self, api_key: str, voice_name: str = "Sadaltager"):
        if not api_key:
            raise ValueError("Google API Key is missing. Set GOOGLE_API_KEY env var or pass it explicitly.")

        genai.configure(api_key=api_key)
        self.voice_name = voice_name
        self.temp_dir = "temp_audio_chunks"

        # Ensure temp directory exists
        if not os.path.exists(self.temp_dir):
            os.makedirs(self.temp_dir)

    def extract_text_from_page(self, page) -> str:
        """
        Extracts text from a PDF page.
        Falls back to OCR if the native text is too sparse (indicating a scanned image).
        """
        text = page.get_text()

        # Heuristic: If text is very short, it might be an image/scan.
        # Removing whitespace to check actual content.
        clean_text = text.strip().replace("\n", "")

        if len(clean_text) < 50:
            logger.info(f"Page {page.number + 1}: Text content low. Attempting OCR...")
            try:
                # Render page to image (pixmap) for OCR
                pix = page.get_pixmap(dpi=300)
                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))

                # Perform OCR
                text = pytesseract.image_to_string(img)
            except Exception as e:
                logger.error(f"OCR failed for page {page.number + 1}: {e}")
                return ""

        return text

    def create_chunks(self, pdf_path: str, pages_per_chunk: int = 2) -> List[str]:
        """
        Reads PDF and groups pages into text chunks.
        Limits chunk size to prevent API timeouts or context loss.
        """
        doc = fitz.open(pdf_path)
        chunks = []
        current_chunk = ""
        page_count_in_chunk = 0

        # approximate limit for Gemini input to keep TTS stable
        MAX_CHARS_PER_CHUNK = 4000

        logger.info(f"Processing PDF: {pdf_path} ({len(doc)} pages)")

        for i, page in enumerate(tqdm(doc, desc="Extracting Text")):
            page_text = self.extract_text_from_page(page)

            # Basic cleaning to help TTS flow
            page_text = page_text.replace("\n", " ").replace("  ", " ")

            # Decide whether to add to current chunk or start new one
            if (page_count_in_chunk >= pages_per_chunk) or \
               (len(current_chunk) + len(page_text) > MAX_CHARS_PER_CHUNK):

                if current_chunk.strip():
                    chunks.append(current_chunk)

                current_chunk = page_text
                page_count_in_chunk = 1
            else:
                current_chunk += " " + page_text
                page_count_in_chunk += 1

        # Add the final chunk
        if current_chunk.strip():
            chunks.append(current_chunk)

        doc.close()
        return chunks

    def pcm_to_wav(self, pcm_data: bytes, sample_rate: int = 24000) -> bytes:
        """
        Wraps raw PCM data in a WAV container header.
        Gemini TTS usually returns 24kHz mono PCM.
        """
        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wav_file:
            wav_file.setnchannels(1)  # Mono
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm_data)
        return wav_io.getvalue()

    def generate_audio_chunk(self, text: str, index: int) -> str:
        """
        Sends text to Gemini TTS and saves the output to a temporary WAV file.
        Includes exponential backoff retry for rate limits.
        Returns the filename or None on permanent failure.
        """
        output_filename = os.path.join(self.temp_dir, f"chunk_{index:04d}.wav")
        MAX_RETRIES = 3
        
        # Skip generation if file already exists (resume capability)
        if os.path.exists(output_filename):
            logger.info(f"Chunk {index} already exists, skipping API call.")
            return output_filename

        for attempt in range(MAX_RETRIES):
            try:
                # Note: We use the Flash model which supports TTS
                model = genai.GenerativeModel("gemini-2.5-flash-preview-tts")
                
                response = model.generate_content(
                    f"Read the following text clearly and naturally for an audiobook: {text}",
                    generation_config={
                        "response_modalities": ["AUDIO"],
                        "speech_config": {
                            "voice_config": {
                                "prebuilt_voice_config": {
                                    "voice_name": self.voice_name
                                }
                            }
                        }
                    }
                )

                # Check for valid audio part
                if not response.candidates or not response.candidates[0].content.parts:
                    raise ValueError("No content returned from API.")

                audio_part = response.candidates[0].content.parts[0]
                
                if not hasattr(audio_part, 'inline_data'):
                    raise ValueError("No inline audio data found.")

                # Extract raw PCM data
                pcm_data = audio_part.inline_data.data
                
                # Convert raw PCM to WAV container
                wav_data = self.pcm_to_wav(pcm_data, sample_rate=24000)

                with open(output_filename, "wb") as f:
                    f.write(wav_data)
                
                logger.info(f"Chunk {index} successfully generated on attempt {attempt + 1}.")
                return output_filename # Success!

            except Exception as e:
                # If we are on the last attempt, log the final error and stop
                if attempt == MAX_RETRIES - 1:
                    logger.error(f"Failed to generate audio for chunk {index} after {MAX_RETRIES} attempts: {e}")
                    return None
                
                # Check for specific transient error (like 429 Rate Limit or Resource Exhausted)
                error_str = str(e).upper()
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    # Exponential backoff: 2s, 4s, 8s...
                    wait_time = 2 ** attempt
                    logger.warning(f"Rate limit or resource error for chunk {index}. Retrying in {wait_time}s (Attempt {attempt + 1}/{MAX_RETRIES})...")
                    time.sleep(wait_time)
                    continue # Start the next iteration/attempt
                
                # Handle non-retryable errors immediately
                logger.error(f"Non-retryable error for chunk {index}: {e}")
                return None

    def merge_audio_files(self, audio_files: List[str], output_path: str):
        """
        Merges all temporary WAV files into a single MP3.
        """
        combined = AudioSegment.empty()

        logger.info("Merging audio files...")
        for file_path in tqdm(audio_files):
            if file_path and os.path.exists(file_path):
                segment = AudioSegment.from_wav(file_path)
                combined += segment
                # Add a small silence between chunks for natural pacing
                combined += AudioSegment.silent(duration=300)

        logger.info(f"Exporting to {output_path}...")
        combined.export(output_path, format="mp3", bitrate="192k")
        logger.info("Export complete.")

    def cleanup(self):
        """Removes temporary files."""
        files = glob.glob(os.path.join(self.temp_dir, "*.wav"))
        for f in files:
            os.remove(f)
        os.rmdir(self.temp_dir)
        logger.info("Cleanup complete.")

    def convert(self, pdf_path: str, output_path: str):
        # 1. Chunk the Text
        chunks = self.create_chunks(pdf_path)
        if not chunks:
            logger.error("No text could be extracted from the PDF.")
            return

        # 2. Generate Audio for each chunk
        audio_files = []
        logger.info(f"Starting TTS for {len(chunks)} text chunks...")

        for i, text_chunk in enumerate(tqdm(chunks, desc="Synthesizing Audio")):
            file_path = self.generate_audio_chunk(text_chunk, i)
            if file_path:
                audio_files.append(file_path)

            # Sleep briefly to be nice to the API
            time.sleep(1)

        # 3. Merge and Save
        if audio_files:
            try:
                self.merge_audio_files(audio_files, output_path)
                # Remove temporary chunk files after successful export
                self.cleanup()
            except Exception as e:
                logger.error(f"Failed to merge/export audio: {e}")
        else:
            logger.error("No audio files were generated successfully.")

# --- Execution ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a PDF to an audiobook (MP3).")
    parser.add_argument("-i", "--input", dest="input_pdf", help="Input PDF file", default="book.pdf")
    parser.add_argument("-o", "--output", dest="output_audio", help="Output audio file (mp3)", default="audiobook.mp3")

    args = parser.parse_args()

    INPUT_PDF = args.input_pdf
    OUTPUT_AUDIO = args.output_audio

    if not os.path.exists(INPUT_PDF):
        # If input is missing, show help and exit instead of creating a dummy file.
        logger.error(f"Input file '{INPUT_PDF}' not found.")
        print("")
        parser.print_help()
        sys.exit(2)

    try:
        converter = PDFToAudiobook(api_key=API_KEY)
        converter.convert(INPUT_PDF, OUTPUT_AUDIO)
        print(f"\nSuccess! Audiobook saved to: {OUTPUT_AUDIO}")
    except Exception as e:
        print(f"\nError: {e}")
