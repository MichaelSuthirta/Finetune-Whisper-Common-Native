from transformers import WhisperForConditionalGeneration, WhisperProcessor
from pydub import AudioSegment
import torch
import numpy as np

path = "Model\\Final Model"
model = WhisperForConditionalGeneration.from_pretrained(path)
processor = WhisperProcessor.from_pretrained(path)

audio_file = AudioSegment.from_file("Sample Audio\\hello.m4a").set_channels(1).set_frame_rate(16000)
audio = (np.array(audio_file.get_array_of_samples(), dtype=np.float32))/np.iinfo(np.int16).max
print(audio)

proc_input = processor(audio, 
                  return_tensors="pt", 
                  truncation=False, 
                  padding="longest", 
                  return_attention_mask = True, 
                  sampling_rate = 16000)

if(proc_input.input_features.shape[-1] < 3000):
    proc_input = processor(
        audio,
        return_tensors="pt",
        sampling_rate = 16000
    )

result_tokens = model.generate(**(proc_input))
print(result_tokens)
result = processor.batch_decode(result_tokens, skip_special_tokens=True)

print(result[0]) #result is list with 1 element, [0] is the element which is the string
print(type(result[0]))