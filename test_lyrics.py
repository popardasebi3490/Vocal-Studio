import whisper
import warnings

warnings.filterwarnings("ignore")

VOCALS_FILE = r"" # modify here

print("⏳ Se încarcă modelul de inteligență artificială (Whisper)...")
model = whisper.load_model("base")

print("🎧 AI-ul ascultă versurile și calculează timpii. Durează un pic...")
result = model.transcribe(VOCALS_FILE, word_timestamps=True)

print("\n✅ Versuri extrase! Iată sincronizarea:\n")
print("-" * 40)

for segment in result["segments"]:
    print(f"\n[{segment['start']:.2f}s -> {segment['end']:.2f}s] {segment['text']}")
    
    for word in segment["words"]:
        print(f"   -> '{word['word'].strip()}' (între {word['start']:.2f}s și {word['end']:.2f}s)")

print("-" * 40)