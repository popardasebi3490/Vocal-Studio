import pygame
import sounddevice as sd
import soundfile as sf
import numpy as np
import librosa
import sys
import os
import subprocess
import warnings
import tkinter as tk
import datetime
from tkinter import filedialog
from pedalboard import Pedalboard, NoiseGate, Compressor, Reverb, Chorus

warnings.filterwarnings("ignore")

# --- 1. SETĂRI AUDIO & CONSTANTE ---
SR = 44100
CHUNK_DUR = 0.25 
CHUNK_SAMPLES = int(SR * CHUNK_DUR)
BLOCKSIZE = 256 
NOTE_ORDER = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

vocal_chain = Pedalboard([
    NoiseGate(threshold_db=-35, ratio=2.0, release_ms=150),
    Compressor(threshold_db=-15, ratio=8.0, attack_ms=1.0, release_ms=100),
    Reverb(room_size=0.6, damping=0.5, wet_level=0.4, dry_level=0.6),
    Chorus(rate_hz=1.0, depth=0.2, centre_delay_ms=7.0, mix=0.2)
])

audio_buffer = np.zeros(CHUNK_SAMPLES)
monitor_mic = False 
current_state = "MENU"

ref_map = []
beat_file = ""
current_song_name = ""
score = 0
combo = 0
max_combo = 0
hit_frames = 0
start_ticks = 0
user_note = None
last_pitch_time = 0
smooth_y = None
vocal_trail = []
recent_pitches = []

# --- VARIABILE PENTRU ÎNREGISTRARE & ANALYTICS ---
recorded_frames = []
export_status = ""
frames_total_target = 0
frames_hit = 0
frames_flat = 0  
frames_sharp = 0 

# --- 2. FUNCȚII UTILITARE ---
def get_note_class(note_str):
    if not isinstance(note_str, str): return None
    clean_note = "".join([c for c in note_str if c in "ABCDEFG#"])
    return clean_note if clean_note in NOTE_ORDER else None

def get_y_for_note(note_class, screen_height):
    if note_class not in NOTE_ORDER: return -100
    idx = NOTE_ORDER.index(note_class)
    usable_height = screen_height - 60 
    row_height = usable_height / 12
    return screen_height - (idx * row_height) - (row_height / 2)

def get_available_songs():
    base_dir = os.path.join("separated_audio", "htdemucs")
    if not os.path.exists(base_dir): os.makedirs(base_dir)
    songs = []
    for d in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, d)
        if os.path.isdir(folder_path) and os.path.exists(os.path.join(folder_path, "vocals.wav")) and os.path.exists(os.path.join(folder_path, "no_vocals.wav")):
            songs.append(d)
    return songs

def import_new_song():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(title="Select New Song to Import", filetypes=[("Audio Files", "*.wav *.mp3 *.flac")])
    if not file_path: return False
    
    out_dir = "separated_audio"
    print(f"\n⏳ IMPORTING & RUNNING DEMUCS...")
    command = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-o", out_dir, file_path]
    try:
        subprocess.run(command, check=True, capture_output=False)
        return True
    except subprocess.CalledProcessError:
        print("❌ Demucs import failed.")
        return False

def load_and_analyze_song(song_name):
    global ref_map, beat_file, score, combo, max_combo, vocal_trail, smooth_y, recent_pitches
    global recorded_frames, export_status, current_song_name
    global frames_total_target, frames_hit, frames_flat, frames_sharp
    
    current_song_name = song_name
    base_dir = os.path.join("separated_audio", "htdemucs", song_name)
    vocals_file = os.path.join(base_dir, "vocals.wav")
    beat_file = os.path.join(base_dir, "no_vocals.wav")
    
    y_voc, _ = librosa.load(vocals_file, sr=SR)
    dynamic_threshold = np.max(librosa.feature.rms(y=y_voc)[0]) * 0.15 
    
    raw_map = []
    for i in range(0, len(y_voc), CHUNK_SAMPLES):
        chunk = y_voc[i:i + CHUNK_SAMPLES]
        if len(chunk) < CHUNK_SAMPLES: break
        if np.mean(librosa.feature.rms(y=chunk)[0]) > dynamic_threshold:
            f0 = librosa.yin(chunk, fmin=librosa.note_to_hz('C3'), fmax=librosa.note_to_hz('C6'))
            good_f = [f for f in f0 if f > 0]
            raw_map.append(get_note_class(librosa.hz_to_note(np.median(good_f))) if good_f else None)
        else: raw_map.append(None)

    smoothed_map = []
    for i in range(len(raw_map)):
        curr = raw_map[i]
        prev_n = raw_map[i-1] if i > 0 else curr
        next_n = raw_map[i+1] if i < len(raw_map)-1 else curr
        if curr is None: smoothed_map.append(prev_n if prev_n is not None and prev_n == next_n else None)
        else: smoothed_map.append(prev_n if curr != prev_n and curr != next_n and prev_n == next_n else curr)

    ref_map = [None] * len(smoothed_map)
    current_note = None
    count = 0
    for i in range(len(smoothed_map)):
        if smoothed_map[i] != current_note:
            if current_note is not None and count >= 2:
                for j in range(i - count, i): ref_map[j] = current_note
            current_note = smoothed_map[i]
            count = 1
        else: count += 1

    score = 0
    combo = 0
    max_combo = 0
    vocal_trail = []
    smooth_y = None
    recent_pitches = []
    recorded_frames = [] 
    export_status = ""
    frames_total_target = 0
    frames_hit = 0
    frames_flat = 0
    frames_sharp = 0

def export_cover():
    if not recorded_frames:
        return "Error: No vocals recorded!"
    
    export_dir = "exported_covers"
    if not os.path.exists(export_dir): os.makedirs(export_dir)
    
    vocals = np.concatenate(recorded_frames, axis=0)
    beat, beat_sr = sf.read(beat_file)
    
    if len(beat.shape) > 1 and beat.shape[1] == 2:
        vocals_stereo = np.column_stack((vocals, vocals))
    else:
        vocals_stereo = vocals

    min_len = min(len(vocals_stereo), len(beat))
    mixed = vocals_stereo[:min_len] + (beat[:min_len] * 0.7)
    
    max_val = np.max(np.abs(mixed))
    if max_val > 1.0: mixed = mixed / max_val
        
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{current_song_name}_Cover_{timestamp}.wav"
    out_path = os.path.join(export_dir, filename)
    sf.write(out_path, mixed, SR)
    
    return f"Saved to: exported_covers/{filename}"

# --- 3. MICROPHONE CALLBACK ---
def audio_callback(indata, outdata, frames, time_info, status):
    global audio_buffer, monitor_mic, recorded_frames
    audio_chunk = indata[:, 0]
    audio_buffer = np.roll(audio_buffer, -frames)
    audio_buffer[-frames:] = audio_chunk
    
    if current_state == "PLAYING":
        audio_out = vocal_chain(indata.T, sample_rate=SR)
        if monitor_mic: outdata[:] = audio_out.T
        else: outdata[:] = 0.0
        recorded_frames.append(audio_out.T.copy())
    else:
        outdata[:] = 0.0

# --- 4. GUI ENGINE (PYGAME) ---
pygame.init()
pygame.mixer.init()

WIDTH, HEIGHT = 1000, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Vocal Coach - Analytics Edition")

font_small = pygame.font.Font(None, 24)
font_medium = pygame.font.Font(None, 36)
font_large = pygame.font.Font(None, 45)
font_title = pygame.font.Font(None, 70)
font_massive = pygame.font.Font(None, 100)

PLAYHEAD_X = 200
PIXELS_PER_SEC = 300
USABLE_HEIGHT = HEIGHT - 60 
BLOCK_HEIGHT = USABLE_HEIGHT / 12

available_songs = get_available_songs()
selected_song_idx = 0

stream = sd.Stream(samplerate=SR, blocksize=BLOCKSIZE, channels=1, latency='low', callback=audio_callback)
stream.start()

while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            stream.stop()
            stream.close()
            pygame.quit()
            sys.exit()
            
        if current_state == "MENU":
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP: selected_song_idx = max(0, selected_song_idx - 1)
                elif event.key == pygame.K_DOWN: selected_song_idx = min(len(available_songs) - 1, selected_song_idx + 1)
                elif event.key == pygame.K_i:
                    if import_new_song(): available_songs = get_available_songs()
                elif event.key == pygame.K_RETURN and len(available_songs) > 0: current_state = "LOADING"
                    
        elif current_state == "PLAYING":
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_m: monitor_mic = not monitor_mic
                if event.key == pygame.K_ESCAPE:
                    pygame.mixer.music.stop()
                    pygame.event.clear() 
                    current_state = "GAME_OVER"
                    
        elif current_state == "GAME_OVER":
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE: 
                    current_state = "MENU"
                elif event.key == pygame.K_e and export_status == "":
                    export_status = "Mixer is working..."
                    screen.fill((15, 15, 20))
                    msg = font_large.render("MIXING & EXPORTING...", True, (255, 215, 0))
                    screen.blit(msg, (WIDTH//2 - msg.get_width()//2, HEIGHT//2))
                    pygame.display.flip()
                    export_status = export_cover()

    screen.fill((15, 15, 20)) 

    if current_state == "MENU":
        title_text = font_title.render("VOCAL STUDIO", True, (255, 215, 0))
        screen.blit(title_text, (WIDTH//2 - title_text.get_width()//2, 50))
        subtitle = font_medium.render("Select a song to perform", True, (150, 150, 150))
        screen.blit(subtitle, (WIDTH//2 - subtitle.get_width()//2, 120))
        
        list_y = 200
        if len(available_songs) == 0:
            msg = font_medium.render("No songs found. Press 'I' to Import.", True, (255, 100, 100))
            screen.blit(msg, (WIDTH//2 - msg.get_width()//2, list_y))
        else:
            for idx, song in enumerate(available_songs):
                color = (50, 255, 50) if idx == selected_song_idx else (200, 200, 200)
                prefix = "> " if idx == selected_song_idx else "  "
                item_text = font_large.render(prefix + song, True, color)
                screen.blit(item_text, (WIDTH//2 - 200, list_y + (idx * 50)))
                
        controls = font_small.render("[UP/DOWN] Select   |   [ENTER] Play   |   [I] Import New MP3", True, (100, 100, 120))
        screen.blit(controls, (WIDTH//2 - controls.get_width()//2, HEIGHT - 50))

    elif current_state == "LOADING":
        load_text = font_title.render("ANALYZING PITCH...", True, (150, 200, 255))
        screen.blit(load_text, (WIDTH//2 - load_text.get_width()//2, HEIGHT//2))
        pygame.display.flip() 
        
        song_to_load = available_songs[selected_song_idx]
        load_and_analyze_song(song_to_load)
        
        pygame.mixer.music.load(beat_file)
        pygame.mixer.music.set_volume(0.6)
        pygame.mixer.music.play()
        
        start_ticks = pygame.time.get_ticks()
        current_state = "PLAYING"

    elif current_state == "PLAYING":
        pygame.draw.rect(screen, (10, 10, 15), (0, 0, WIDTH, 60))
        pygame.draw.line(screen, (100, 100, 120), (0, 60), (WIDTH, 60), 2)
        
        is_blink_on = (pygame.time.get_ticks() // 500) % 2 == 0
        if is_blink_on: pygame.draw.circle(screen, (255, 50, 50), (25, 30), 8)
        rec_text = font_medium.render("REC", True, (255, 50, 50) if is_blink_on else (100, 20, 20))
        screen.blit(rec_text, (40, 18))
        
        score_text = font_large.render(f"SCORE: {score:06d}", True, (255, 255, 255))
        screen.blit(score_text, (130, 15))
        
        monitor_color = (50, 255, 50) if monitor_mic else (255, 50, 50)
        monitor_text = font_small.render(f"Mic Monitor (M): {'ON' if monitor_mic else 'OFF'}  |  (ESC) to Stop", True, monitor_color)
        screen.blit(monitor_text, (WIDTH//2 - monitor_text.get_width()//2, 20))
        
        if combo >= 5:
            combo_color = (255, 215, 0) if combo >= 20 else (200, 200, 255)
            combo_text = font_large.render(f"{combo} COMBO", True, combo_color)
            screen.blit(combo_text, (WIDTH - 200, 15))

        # --- PIANO GRID ---
        for i, note in enumerate(NOTE_ORDER):
            y = HEIGHT - (i * BLOCK_HEIGHT)
            if '#' in note: pygame.draw.rect(screen, (25, 25, 35), (0, y - BLOCK_HEIGHT, WIDTH, BLOCK_HEIGHT)) 
            else: pygame.draw.rect(screen, (35, 35, 45), (0, y - BLOCK_HEIGHT, WIDTH, BLOCK_HEIGHT)) 
            pygame.draw.line(screen, (50, 50, 65), (0, y), (WIDTH, y))
            text = font_small.render(note, True, (120, 120, 140))
            screen.blit(text, (10, y - BLOCK_HEIGHT/2 - 10))

        current_time = (pygame.time.get_ticks() - start_ticks) / 1000.0
        current_chunk_idx = int(current_time / CHUNK_DUR)
        
        if not pygame.mixer.music.get_busy() and current_time > 5.0: 
            pygame.event.clear()
            current_state = "GAME_OVER"
            
        target_note = ref_map[current_chunk_idx] if current_chunk_idx < len(ref_map) else None

        now = pygame.time.get_ticks()
        if now - last_pitch_time > 80: 
            last_pitch_time = now
            if np.mean(librosa.feature.rms(y=audio_buffer)[0]) > 0.01:
                f0 = librosa.yin(audio_buffer, fmin=librosa.note_to_hz('C3'), fmax=librosa.note_to_hz('C6'))
                good_f = [f for f in f0 if f > 0]
                if good_f:
                    raw_hz = np.median(good_f)
                    recent_pitches.append(raw_hz)
                    if len(recent_pitches) > 5: recent_pitches.pop(0) 
                    smoothed_hz = np.median(recent_pitches) 
                    user_note = get_note_class(librosa.hz_to_note(smoothed_hz))
                else: user_note = None
            else: 
                user_note = None
                recent_pitches = [] 

        for i, ref_n in enumerate(ref_map):
            if ref_n is None: continue
            note_time = i * CHUNK_DUR
            note_x = PLAYHEAD_X + (note_time - current_time) * PIXELS_PER_SEC
            note_y = get_y_for_note(ref_n, HEIGHT)
            
            if -50 < note_x < WIDTH + 50:
                rect = pygame.Rect(note_x, note_y - BLOCK_HEIGHT/2, PIXELS_PER_SEC * CHUNK_DUR, BLOCK_HEIGHT)
                color = (150, 200, 255) if note_time <= current_time < note_time + CHUNK_DUR else (80, 100, 180)
                pygame.draw.rect(screen, color, rect, border_radius=4)

        pygame.draw.line(screen, (255, 255, 255), (PLAYHEAD_X, 60), (PLAYHEAD_X, HEIGHT), 2)

        if target_note:
            frames_total_target += 1 
            target_y_exact = get_y_for_note(target_note, HEIGHT)

        if user_note:
            target_y = get_y_for_note(user_note, HEIGHT)
            if smooth_y is None: smooth_y = target_y
            else: smooth_y += (target_y - smooth_y) * 0.25 
            
            vocal_trail.append(smooth_y)
            if len(vocal_trail) > 20: vocal_trail.pop(0)
            
            if target_note:
                diff = smooth_y - target_y_exact
                
                if diff > BLOCK_HEIGHT * 0.3: frames_flat += 1 
                elif diff < -BLOCK_HEIGHT * 0.3: frames_sharp += 1 

                if abs(diff) <= BLOCK_HEIGHT * 0.8:
                    cursor_color = (50, 255, 50) 
                    score += 15 
                    hit_frames += 1
                    frames_hit += 1
                    if hit_frames > 20: 
                        combo += 1
                        hit_frames = 0
                        if combo > max_combo: max_combo = combo
                else:
                    cursor_color = (255, 50, 50) 
                    combo = 0 
                    hit_frames = 0
            else: cursor_color = (150, 150, 150) 
        else:
            smooth_y = None
            if len(vocal_trail) > 0: vocal_trail.pop(0) 
            if target_note: combo = 0

        for j, ty in enumerate(reversed(vocal_trail)):
            radius = int(12 - (j * 0.5))
            if radius > 0 and ty > 60: 
                intensity = max(50, 255 - (j * 10))
                if 'cursor_color' in locals():
                    t_color = (min(cursor_color[0], intensity), min(cursor_color[1], intensity), min(cursor_color[2], intensity))
                    pygame.draw.circle(screen, t_color, (PLAYHEAD_X - (j * 8), int(ty)), radius)

        if smooth_y is not None and smooth_y > 60:
            pygame.draw.circle(screen, cursor_color, (PLAYHEAD_X, int(smooth_y)), 15)

    elif current_state == "GAME_OVER":
        title = font_massive.render("SESSION REVIEW", True, (255, 215, 0))
        screen.blit(title, (WIDTH//2 - title.get_width()//2, 50))
        
        stats_score = font_title.render(f"Score: {score:06d}", True, (255, 255, 255))
        screen.blit(stats_score, (WIDTH//2 - stats_score.get_width()//2, 160))
        
        acc = (frames_hit / frames_total_target * 100) if frames_total_target > 0 else 0
        acc_text = font_large.render(f"Pitch Accuracy: {acc:.1f}%", True, (200, 200, 255))
        screen.blit(acc_text, (WIDTH//2 - acc_text.get_width()//2, 230))
        
        if frames_total_target < 100:
            feedback = "Sesiune prea scurtă pentru analiză."
            f_color = (150, 150, 150)
        elif acc < 60:
            feedback = "Analiză: Intonație instabilă. Încearcă să susții notele mai ferm!"
            f_color = (255, 100, 100)
        elif frames_flat > frames_sharp * 1.5 and frames_flat > 50:
            feedback = "Analiză: Ai tendința să cânți sub notă (Flat)."
            f_color = (255, 150, 50)
        elif frames_sharp > frames_flat * 1.5 and frames_sharp > 50:
            feedback = "Analiză: Ai tendința să cânți peste notă (Sharp)."
            f_color = (255, 150, 50)
        else:
            feedback = "Analiză: Intonație excelentă, ești centrat pe notă!"
            f_color = (100, 255, 100)
            
        analytics_text = font_medium.render(feedback, True, f_color)
        screen.blit(analytics_text, (WIDTH//2 - analytics_text.get_width()//2, 280))

        pygame.draw.line(screen, (50, 50, 65), (WIDTH//2 - 300, 350), (WIDTH//2 + 300, 350), 2)
        
        if export_status == "":
            export_msg = font_medium.render("Press [E] to Export Mixed Cover (WAV)", True, (50, 255, 100))
        else:
            export_msg = font_medium.render(export_status, True, (150, 255, 255))
        screen.blit(export_msg, (WIDTH//2 - export_msg.get_width()//2, 380))
        
        exit_text = font_medium.render("Press [SPACE] to Return to Menu", True, (150, 150, 150))
        screen.blit(exit_text, (WIDTH//2 - exit_text.get_width()//2, HEIGHT - 80))

    pygame.display.flip()
    pygame.time.Clock().tick(60)