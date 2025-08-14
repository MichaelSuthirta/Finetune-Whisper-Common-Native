import torch
import transformers
from transformers import WhisperProcessor, WhisperForConditionalGeneration, WhisperFeatureExtractor, WhisperTokenizer
from datasets import load_dataset, load_from_disk, Audio, DatasetDict
from typing import Any, Dict, List, Union
import dataclasses
from dataclasses import dataclass
import evaluate
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="english", task="transcribe")
feature_extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-small", language="english", task="transcribe")
tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-small", language="english", task="transcribe")

model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="english", task="transcribe")

# dataset = load_from_disk("Dataset")
# dataset = dataset.remove_columns("accent")
# dataset = dataset.cast_column("audio", Audio(sampling_rate=16_000))

# # print(dataset)
# print(torch.__version__)
# # help(Seq2SeqTrainingArguments)

# train_val_set = dataset["train"].train_test_split(train_size=0.9)

# # print(train_val_set)

# train_set = train_val_set["train"]
# val_set = train_val_set["test"]
# test_set = dataset["test"]

# dataset_dict = DatasetDict({
#     'train': train_set,
#     'validation': val_set,
#     'test': test_set
# })

# print(dataset_dict)
# print(dataset_dict["train"][0])

# def preprocess(batch):
#     audio = batch["audio"]
#     batch["input_features"] = processor.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
#     batch["labels"] = tokenizer(batch["sentence"]).input_ids
#     return batch


# dataset_dict = dataset_dict.map(preprocess)

# print("Dataset after preprocessing: \n", dataset_dict)

# dataset_dict.save_to_disk("Dataset_Preprocessed")

# print("Preprocessed dataset saved.")

dataset_dict = load_from_disk("Dataset_Preprocessed")
print(dataset_dict)

# @dataclass
class DataCollator:
    # processor: Any
    # decoder_start_token_id: int

    def __init__(self, start_token_id, proc):
        self.decoder_start_token_id = start_token_id
        self.processor = proc

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # print("Features received: ", features)
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        label_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = label_batch["input_ids"].masked_fill(label_batch.attention_mask.ne(1), -100)

        if(labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch

data_collator = DataCollator(model.config.decoder_start_token_id, processor)

metric = evaluate.load("wer")

def compute_metrics(pred):
    # with torch.no_grad:
    pred_id = pred.predictions
    label_id = pred.label_ids
    
    label_id[label_id == -100] = tokenizer.pad_token_id
    
    pred_str = tokenizer.batch_decode(pred_id, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_id, skip_special_tokens=True)

    error_rate = 100 * metric.compute(predictions=pred_str, references=label_str)

    return {"Word Error Rate: ":error_rate}

train_args = Seq2SeqTrainingArguments(
    output_dir = ".\\Model\\Checkpoints",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=1,
    learning_rate=1e-5,
    warmup_steps=30,
    max_steps=300,
    # gradient_checkpointing=True,
    eval_strategy="steps",
    fp16=True,
    predict_with_generate=True,
    generation_max_length=128,
    save_steps=150,
    eval_steps=150,
    logging_steps=10,
    report_to=["tensorboard"],
    load_best_model_at_end=True,
    metric_for_best_model="Word Error Rate: ",
    greater_is_better=False,
    push_to_hub=False,
    remove_unused_columns=False,
    resume_from_checkpoint=True
)

trainer = Seq2SeqTrainer(
    model=model,
    args=train_args,
    train_dataset=dataset_dict["train"],
    eval_dataset=dataset_dict["validation"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    # tokenizer=tokenizer
    tokenizer=processor.feature_extractor,
)

print("Training starts.")
trainer.train() # Add resume from checkpoint
model.save_pretrained("Model\\Final Model")
processor.save_pretrained("Model\\Final Model")

test_res = trainer.evaluate(eval_dataset=dataset_dict["test"])
print("Test Result Word Error Rate: ", test_res["eval_Word Error Rate: "])