from threading import Thread

import torch
from parler_tts import (
    ParlerTTSForConditionalGeneration,
    ParlerTTSStreamer,
)
from transformers import AutoTokenizer
import numpy as np


class IndicParlerProvider:

    def __init__(self):

        self.device = (
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.dtype = (
            torch.bfloat16
            if torch.cuda.is_available()
            else torch.float32
        )

        self.model_name = "ai4bharat/indic-parler-tts"

        self.description = (
            "A calm female Hindi speaker with clear pronunciation."
        )

        print("Loading Indic Parler TTS...")

        self.model = (
            ParlerTTSForConditionalGeneration
            .from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
            )
            .to(self.device)
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.description_tokenizer = AutoTokenizer.from_pretrained(
            self.model.config.text_encoder._name_or_path
        )

        self.sampling_rate = (
            self.model.audio_encoder.config.sampling_rate
        )

        self.frame_rate = (
            self.model.audio_encoder.config.frame_rate
        )

        print("Indic Parler loaded.")

    def stream(
        self,
        text: str,
        chunk_size_seconds: float = 0.5,
    ):

        play_steps = int(
            self.frame_rate * chunk_size_seconds
        )

        streamer = ParlerTTSStreamer(
            self.model,
            device=self.device,
            play_steps=play_steps,
        )

        description_inputs = (
            self.description_tokenizer(
                self.description,
                return_tensors="pt",
            )
            .to(self.device)
        )

        prompt_inputs = (
            self.tokenizer(
                text,
                return_tensors="pt",
            )
            .to(self.device)
        )

        generation_kwargs = dict(
            input_ids=description_inputs.input_ids,
            attention_mask=description_inputs.attention_mask,
            prompt_input_ids=prompt_inputs.input_ids,
            prompt_attention_mask=prompt_inputs.attention_mask,
            streamer=streamer,
            do_sample=True,
            temperature=1.0,
            min_new_tokens=10,
        )

        thread = Thread(
            target=self._generate,
            kwargs=generation_kwargs,
        )

        thread.start()

        try:

            for chunk in streamer:

                if chunk.shape[0] == 0:
                    break

                # Convert float32 [-1,1] -> int16 PCM
                pcm = np.clip(chunk, -1.0, 1.0)
                pcm = (pcm * 32767).astype(np.int16)

                yield pcm.tobytes()

        finally:

            thread.join()

    def _generate(self, **kwargs):

        with torch.inference_mode():

            self.model.generate(**kwargs)