import sounddevice as sd
import numpy as np
import librosa
import warnings

warnings.filterwarnings("ignore")

SR = 44100
DURATION = 0.5

print("🎤 Opening microphone... Start singing!")
print("-" * 40)

try:
    while True:
        # 1. Record a half-second chunk
        rec_data = sd.rec(int(SR * DURATION), samplerate=SR, channels=1, blocking=True)
        audio_chunk = rec_data[:, 0]

        # 2. Check RMS volume to ignore silence/background noise
        rms = librosa.feature.rms(y=audio_chunk)[0]
        avg_volume = np.mean(rms)

        if avg_volume < 0.01:
            print("Silence...")
            continue

        # 3. Extract pitch using YIN algorithm
        f0 = librosa.yin(
            audio_chunk, 
            fmin=librosa.note_to_hz('C2'), 
            fmax=librosa.note_to_hz('C7')
        )
        
        # 4. Filter errors and find the dominant note
        good_frequencies = [f for f in f0 if f > 0]
        
        if good_frequencies:
            main_frequency = np.median(good_frequencies) 
            note = librosa.hz_to_note(main_frequency)
            
            print(f"🎵 Current note: {note}  |  (Volume: {avg_volume:.3f})")

except KeyboardInterrupt:
    print("\n🛑 Microphone closed. Script stopped successfully!")