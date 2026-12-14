# Vocal Studio – AI-Powered Real-Time Pitch Trainer & DSP Vocal Processor

An interactive desktop vocal training and karaoke studio built in **Python** and **Pygame**. The application uses **Meta's Demucs** AI model to separate any song into isolated vocal and instrumental stems, extracts a dynamic reference pitch map, and provides real-time microphone pitch tracking, live DSP vocal effects, intonation analytics, and mixed WAV cover export.


## Key Features
* **AI Stem Separation (`Demucs`):** Automatically splits imported `.mp3`, `.wav`, or `.flac` tracks into clean `vocals.wav` and `no_vocals.wav` instrumental stems with local caching to avoid redundant processing.
* **Real-Time Pitch Detection & Smoothing (`Librosa YIN`):** Tracks the user's vocal pitch via low-latency microphone streaming (`sounddevice`), applying RMS noise gating and median filtering for smooth piano-roll visualization.
* **Live DSP Vocal Chain (`Spotify Pedalboard`):** Processes live microphone input in real time through a configurable effects chain (**Noise Gate → Compressor → Reverb → Chorus**) with toggleable live mic monitoring (`M`).
* **Rhythm-Game UI & Intonation Analytics (`Pygame`):** Features a scrolling 12-semitone piano-roll interface, score and combo tracking, and a post-session review calculating overall pitch accuracy as well as **Flat** vs. **Sharp** tendencies.
* **One-Click Cover Export (`SoundFile`):** Mixes the recorded, DSP-processed vocal performance with the isolated instrumental track, normalizes peak levels, and exports a timestamped `.wav` cover.

## Project Structure
* `app_gui.py` – **Main Application ("Vocal Studio"):** Full GUI state machine (`MENU`, `LOADING`, `PLAYING`, `GAME_OVER`), Demucs song importer, real-time DSP effects, scoring/analytics, and WAV cover exporter.
* `app_core.py` – **Core Prototype (v1):** Early single-track prototype implementing Demucs separation, YIN pitch map smoothing, and basic Pygame piano-roll rendering.
* `live_mic.py` – Standalone CLI utility for testing real-time microphone RMS levels and YIN pitch detection.
* `test_vocal_chain.py` – Standalone real-time audio loopback test for tuning the `Pedalboard` DSP vocal effects chain.
* `test_lyrics.py` – Experimental script using **OpenAI Whisper** (`base` model) to extract word-level lyric timestamps from isolated vocal stems.

## Tech Stack
* **Language:** Python 3.10+
* **Game Loop & UI:** `pygame`, `tkinter`
* **AI & Audio Analysis:** `demucs`, `librosa`, `openai-whisper`, `numpy`
* **Real-Time Audio I/O & DSP:** `sounddevice`, `soundfile`, `pedalboard`

## Setup & Installation
1. Clone the repository:
   ```bash
   git clone [https://github.com/popardasebi3490/](https://github.com/popardasebi3490/)<your-repo-name>.git
   cd <your-repo-name>
