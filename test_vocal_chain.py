import sounddevice as sd
from pedalboard import Pedalboard, NoiseGate, Compressor, Reverb, Chorus

SR = 44100
BLOCKSIZE = 512 

vocal_chain = Pedalboard([
    NoiseGate(threshold_db=-30, ratio=2.0, release_ms=150),
    
    Compressor(threshold_db=-15, ratio=8.0, attack_ms=1.0, release_ms=100),
    
    Reverb(room_size=0.7, damping=0.5, wet_level=0.5, dry_level=0.5),
    
    Chorus(rate_hz=1.0, depth=0.25, centre_delay_ms=7.0, mix=0.2)
])

def audio_callback(indata, outdata, frames, time_info, status):
    audio_out = vocal_chain(indata.T, sample_rate=SR)
    outdata[:] = audio_out.T

print("🎙️ Vocal Chain activat (Setări Aggressive)!")
try:
    with sd.Stream(samplerate=SR, blocksize=BLOCKSIZE, channels=1, latency='low', callback=audio_callback):
        sd.sleep(9999999)
except KeyboardInterrupt:
    print("\n🛑 Stop.")