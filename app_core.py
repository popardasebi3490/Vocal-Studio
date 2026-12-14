import pygame
import sounddevice as sd
import numpy as np
import librosa
import sys
import os
import subprocess
import warnings
import tkinter as tk
from tkinter import filedialog

warnings.filterwarnings("ignore")

def process_single_song():
    root = tk.Tk()
    root.withdraw()
    
    print("🎵 Please select the original song (MP3/WAV)...")
    original_song = filedialog.askopenfilename(
        title="Select Original Song to Play",
        filetypes=[("Audio Files", "*.wav *.mp3 *.flac")]
    )
    
    if not original_song:
        print("❌ No song selected. Exiting...")
        sys.exit()

    out_dir = "separated_audio"
    song_name = os.path.splitext(os.path.basename(original_song))[0]
    
    vocals_path = os.path.join(out_dir, "htdemucs", song_name, "vocals.wav")
    beat_path = os.path.join(out_dir, "htdemucs", song_name, "no_vocals.wav")

    if os.path.exists(vocals_path) and os.path.exists(beat_path):
        print(f"✅ Found existing separation for '{song_name}'! Skipping Demucs...")
    else:
        print(f"\n⏳ AI SEPARATION IN PROGRESS for '{song_name}'...")
        print("⚙️ Demucs is extracting the vocals. This may take 1-3 minutes...")
        
        command = [
            sys.executable, "-m", "demucs",
            "--two-stems=vocals",
            "-o", out_dir,
            original_song
        ]
        
        try:
            subprocess.run(command, check=True, capture_output=False)
            print("✅ Separation complete!")
        except subprocess.CalledProcessError:
            print("❌ Demucs failed. Make sure it's installed and working.")
            sys.exit()

    return vocals_path, beat_path

VOCALS_FILE, BEAT_FILE = process_single_song()

SR = 44100
CHUNK_DUR = 0.25 
CHUNK_SAMPLES = int(SR * CHUNK_DUR)
NOTE_ORDER = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

def get_note_class(note_str):
    if not isinstance(note_str, str): return None
    return "".join([c for c in note_str if not c.isdigit()])

def get_y_for_note(note_class, screen_height):
    if note_class not in NOTE_ORDER: return -100
    idx = NOTE_ORDER.index(note_class)
    row_height = screen_height / 12
    return screen_height - (idx * row_height) - (row_height / 2)

print("⏳ Analyzing dynamic pitch map (All-Purpose Mode)...")
y_voc, _ = librosa.load(VOCALS_FILE, sr=SR)

rms_frames = librosa.feature.rms(y=y_voc)[0]
max_rms = np.max(rms_frames)
dynamic_threshold = max_rms * 0.15 

raw_map = []
min_duration_frames = 2 

for i in range(0, len(y_voc), CHUNK_SAMPLES):
    chunk = y_voc[i:i + CHUNK_SAMPLES]
    if len(chunk) < CHUNK_SAMPLES: break
    
    chunk_rms = np.mean(librosa.feature.rms(y=chunk)[0])
    
    if chunk_rms > dynamic_threshold:
        f0 = librosa.yin(chunk, fmin=librosa.note_to_hz('C3'), fmax=librosa.note_to_hz('C7'))
        good_f = [f for f in f0 if f > 0]
        raw_map.append(get_note_class(librosa.hz_to_note(np.median(good_f))) if good_f else None)
    else:
        raw_map.append(None)

smoothed_map = []
for i in range(len(raw_map)):
    curr = raw_map[i]
    prev_n = raw_map[i-1] if i > 0 else curr
    next_n = raw_map[i+1] if i < len(raw_map)-1 else curr
    
    if curr is None:
        if prev_n is not None and prev_n == next_n:
            smoothed_map.append(prev_n)
        else:
            smoothed_map.append(None)
    else:
        if curr != prev_n and curr != next_n and prev_n == next_n:
            smoothed_map.append(prev_n)
        else:
            smoothed_map.append(curr)

ref_map = [None] * len(smoothed_map)
current_note = None
count = 0

for i in range(len(smoothed_map)):
    if smoothed_map[i] != current_note:
        if current_note is not None and count >= min_duration_frames:
            for j in range(i - count, i):
                ref_map[j] = current_note
        current_note = smoothed_map[i]
        count = 1
    else:
        if current_note is not None:
            count += 1

if current_note is not None and count >= min_duration_frames:
    for j in range(len(smoothed_map) - count, len(smoothed_map)):
        ref_map[j] = current_note

print("✅ Analysis complete! Launching GUI...")

# --- 3. MICROPHONE ENGINE ---
user_note = None

def audio_callback(indata, frames, time_info, status):
    global user_note
    audio_chunk = indata[:, 0]
    rms = np.mean(librosa.feature.rms(y=audio_chunk)[0])
    
    if rms > 0.01:
        f0 = librosa.yin(audio_chunk, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        good_f = [f for f in f0 if f > 0]
        user_note = get_note_class(librosa.hz_to_note(np.median(good_f))) if good_f else None
    else:
        user_note = None

pygame.init()
pygame.mixer.init()

WIDTH, HEIGHT = 1000, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Vocal Coach - Piano Roll")

pygame.mixer.music.load(BEAT_FILE)
font_small = pygame.font.Font(None, 24)
font_large = pygame.font.Font(None, 40)

PLAYHEAD_X = 200
PIXELS_PER_SEC = 300
BLOCK_HEIGHT = HEIGHT / 12

playing = False
start_ticks = 0

stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=SR, blocksize=CHUNK_SAMPLES)
stream.start()

while True:
    screen.fill((20, 20, 30))

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            stream.stop()
            stream.close()
            pygame.quit()
            sys.exit()
        
        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE and not playing:
            pygame.mixer.music.play()
            playing = True
            start_ticks = pygame.time.get_ticks()

    for i, note in enumerate(NOTE_ORDER):
        y = HEIGHT - (i * BLOCK_HEIGHT)
        pygame.draw.line(screen, (40, 40, 50), (0, y), (WIDTH, y))
        text = font_small.render(note, True, (100, 100, 120))
        screen.blit(text, (10, y - BLOCK_HEIGHT/2 - 10))

    if not playing:
        text = font_large.render("Press SPACE to Play", True, (255, 255, 255))
        screen.blit(text, (WIDTH//2 - 120, HEIGHT//2))
    else:
        current_time = (pygame.time.get_ticks() - start_ticks) / 1000.0
        current_chunk_idx = int(current_time / CHUNK_DUR)
        target_note = ref_map[current_chunk_idx] if current_chunk_idx < len(ref_map) else None

        for i, ref_n in enumerate(ref_map):
            if ref_n is None: continue
            
            note_time = i * CHUNK_DUR
            note_x = PLAYHEAD_X + (note_time - current_time) * PIXELS_PER_SEC
            note_y = get_y_for_note(ref_n, HEIGHT)
            
            if -50 < note_x < WIDTH + 50:
                rect = pygame.Rect(note_x, note_y - BLOCK_HEIGHT/2, PIXELS_PER_SEC * CHUNK_DUR, BLOCK_HEIGHT)
                
                if note_time <= current_time < note_time + CHUNK_DUR:
                    color = (200, 200, 255) 
                else:
                    color = (100, 100, 150) 
                    
                pygame.draw.rect(screen, color, rect, border_radius=4)

        pygame.draw.line(screen, (255, 255, 255), (PLAYHEAD_X, 0), (PLAYHEAD_X, HEIGHT), 2)

        if user_note:
            user_y = get_y_for_note(user_note, HEIGHT)
            
            if target_note and user_note == target_note:
                cursor_color = (50, 255, 50) 
            else:
                cursor_color = (255, 50, 50) 
                
            pygame.draw.circle(screen, cursor_color, (PLAYHEAD_X, int(user_y)), 15)

    pygame.display.flip()
    pygame.time.Clock().tick(60)