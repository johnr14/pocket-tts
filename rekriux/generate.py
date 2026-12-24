import scipy.io.wavfile
from pocket_tts import TTSModel, export_model_state

model = TTSModel.load_model(language="french_24l")

# Export a voice state for fast loading later
model_state = model.get_state_for_audio_prompt("Sample_qwen_F2.wav")
export_model_state(model_state, "./Sample_qwen_F2.safetensors")

# Later, load it quickly, this is quite fast as it's just reading the kvcache
# from disk and doesn't do any others computations.
model_state_copy = model.get_state_for_audio_prompt("./Sample_qwen_F2.safetensors")

audio = model.generate_audio(
    model_state_copy,
    "  Des gens sédentaires et fatigués, exposés à un stress constant qui les prive de sommeil et joue sur leur santé mentale",
)
scipy.io.wavfile.write("output.wav", model.sample_rate, audio.numpy())
