import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
import soundfile as sf
import time
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = ParlerTTSForConditionalGeneration.from_pretrained("ai4bharat/indic-parler-tts").to(device)
tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
description_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

# prompt = "गेहूं की खेती एक महत्वपूर्ण फसल है जो भारत में व्यापक रूप से उगाई जाती है। इसके लिए उपयुक्त मौसम और मिट्टी की आवश्यकता होती है। आमतौर पर गेहूं की बुवाई अक्टूबर से नवंबर के बीच की जाती है, जब मौसम ठंडा होता है और वर्षा कम होती है। गेहूं की खेती के लिए मिट्टी का चयन भी महत्वपूर्ण है। दोमट मिट्टी या जलोढ़ मिट्टी गेहूं की खेती के लिए उपयुक्त होती है। इसके अलावा, गेहूं की फसल को नियमित रूप से पानी की आवश्यकता होती है, लेकिन अधिक पानी भी नुकसान पहुंचा सकता है। क्या आप गेहूं की खेती के लिए किसी विशेष समस्या का सामना कर रहे हैं या किसी विशेष जानकारी की तलाश में हैं?"
prompt = "आज आपके जिले में हल्की बारिश की संभावना है।"
description =  "Rohit speaker like a TV anchor, with a deep and resonant voice, delivering the information in a clear and engaging manner. The tone is authoritative yet approachable, making the content easy to understand for a wide audience."

description_input_ids = description_tokenizer(description, return_tensors="pt").to(device)
prompt_input_ids = tokenizer(prompt, return_tensors="pt").to(device)
start = time.perf_counter()
generation = model.generate(input_ids=description_input_ids.input_ids, attention_mask=description_input_ids.attention_mask, prompt_input_ids=prompt_input_ids.input_ids, prompt_attention_mask=prompt_input_ids.attention_mask)
end = time.perf_counter()
print(f"Generation time: {end - start:.3f} sec")
audio_arr = generation.cpu().numpy().squeeze()
sf.write("indic_tts_out2.wav", audio_arr, model.config.sampling_rate)
