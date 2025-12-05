import argparse
from datasets import load_dataset, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
import torch
from evaluate import load
import os
from joblib import Parallel, delayed
from tqdm import tqdm
import json
import soundfile as sf
import pandas as pd

class eval_dataset(Dataset):
    
    def __init__(self):
        self.audios = []
        self.sents = []
        
    def __len__(self):
        return len(self.audios)
    
    def __getitem__(self, i):
        return {"raw": self.audios[i]['array'], "sampling_rate":self.audios[i]['sampling_rate'], "reference":self.sents[i]}
    
    def fill_data(self, aud, sent):
        self.audios.append(aud)
        self.sents.append(sent)

# Configuration
device = "cuda:0" if torch.cuda.is_available() else "cpu"
arch = 'large'
dataset_name = 'svarah'
owner = 'openai'
split_name = 'test'

def get_data(split):
    js_data = json.loads(split)
    aud = {}
    aud['path'] = js_data['audio_filepath']
    y, sr = sf.read(aud['path'])
    aud['array'] = y
    aud['sampling_rate'] = sr
    
    return (aud, js_data['text'])

def main(args):
    model = f'{arch}-{owner}-{dataset_name}-{split_name}'
    
    print(f"Loading Whisper {arch} model on device: {device}")
    whisper_asr = pipeline(
        "automatic-speech-recognition", 
        model=f"{owner}/whisper-{arch}", 
        device=device,
        generate_kwargs={"task": "transcribe", "language": "<|en|>"}
    )
    
    processor = WhisperProcessor.from_pretrained(f"openai/whisper-{arch}")
    whisper_asr.model.config.forced_decoder_ids = (
        whisper_asr.tokenizer.get_decoder_prompt_ids(
            language='english', task="transcribe"
        )
    )
    
    manifest_path = args.manifest
    print(f"Loading data from: {manifest_path}")
    
    with open(manifest_path, 'r') as f:
        data = f.read()
        splits = data.split('\n')[:-1] if data.endswith('\n') else data.split('\n')
    
    print(f"Processing {len(splits)} audio files...")
    da = Parallel(n_jobs=-1)(delayed(get_data)(split) for split in tqdm(splits, desc="Loading audio"))
    
    dataset = eval_dataset()
    for d in da:
        dataset.fill_data(d[0], d[1])
    
    hypothesis = []
    ground_truth = []
    
    print("Running inference...")
    for i in tqdm(range(len(dataset)), desc="Transcribing"):
        op = whisper_asr(dataset[i]['raw'])['text']
        hypothesis.append(op)
        ground_truth.append(dataset[i]['reference'])
    
    print("Normalizing predictions...")
    normalized_hypothesis = [processor.tokenizer._normalize(x) if len(processor.tokenizer._normalize(x)) > 0 else 'NA' for x in hypothesis]
    normalized_reference = [processor.tokenizer._normalize(x) if len(processor.tokenizer._normalize(x)) > 0 else 'NA' for x in ground_truth]
    
    # Create DataFrame with results
    df = pd.DataFrame()
    df['path'] = [x[0]['path'] for x in da]
    df['hypothesis'] = hypothesis
    df['ground_truth'] = ground_truth
    df['normalized_hypothesis'] = normalized_hypothesis
    df['normalized_reference'] = normalized_reference
    
    output_csv = model + '.csv'
    df.to_csv(output_csv, index=False)
    print(f"Results saved to: {output_csv}")
    
    # Calculate WER
    wer = load("wer")
    original_wer = 100 * wer.compute(references=ground_truth, predictions=hypothesis)
    normalized_wer = 100 * wer.compute(references=normalized_reference, predictions=normalized_hypothesis)
    
    print(f"\nResults:")
    print(f"Original WER: {original_wer:.2f}%")
    print(f"Normalized WER: {normalized_wer:.2f}%")
    
    # Log results
    with open('UPDATED_logs.txt', 'a') as writer:
        print(
            manifest_path, arch, dataset_name, owner, split_name,
            'Original: ' + str(original_wer),
            'Normalized: ' + str(normalized_wer),
            "\n",
            file=writer
        )
    print(f"Results appended to: UPDATED_logs.txt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=str,
        default="/mnt/diyo_data/datasets/svarah/test_manifest.json",
        help="Manifest path",
    )
    args = parser.parse_args()
    main(args)

import argparse
from datasets import load_dataset, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
import torch
from evaluate import load
import os
from joblib import Parallel, delayed
from tqdm import tqdm
import json
import soundfile as sf
import pandas as pd

class eval_dataset(Dataset):
    
    def __init__(self):
        self.audios = []
        self.sents = []
        
    def __len__(self):
        return len(self.audios)
    
    def __getitem__(self, i):
        return {"raw": self.audios[i]['array'], "sampling_rate":self.audios[i]['sampling_rate'], "reference":self.sents[i]}
    
    def fill_data(self, aud, sent):
        self.audios.append(aud)
        self.sents.append(sent)

# Configuration
device = "cuda:0" if torch.cuda.is_available() else "cpu"
arch = 'large'
dataset_name = 'svarah'
owner = 'openai'
split_name = 'test'

def get_data(split):
    js_data = json.loads(split)
    aud = {}
    aud['path'] = js_data['audio_filepath']
    y, sr = sf.read(aud['path'])
    aud['array'] = y
    aud['sampling_rate'] = sr
    
    return (aud, js_data['text'])

def main(args):
    model = f'{arch}-{owner}-{dataset_name}-{split_name}'
    
    print(f"Loading Whisper {arch} model on device: {device}")
    whisper_asr = pipeline(
        "automatic-speech-recognition", 
        model=f"{owner}/whisper-{arch}", 
        device=device,
        generate_kwargs={"task": "transcribe", "language": "<|en|>"}
    )
    
    processor = WhisperProcessor.from_pretrained(f"openai/whisper-{arch}")
    whisper_asr.model.config.forced_decoder_ids = (
        whisper_asr.tokenizer.get_decoder_prompt_ids(
            language='english', task="transcribe"
        )
    )
    
    manifest_path = args.manifest
    print(f"Loading data from: {manifest_path}")
    
    with open(manifest_path, 'r') as f:
        data = f.read()
        splits = data.split('\n')[:-1] if data.endswith('\n') else data.split('\n')
    
    print(f"Processing {len(splits)} audio files...")
    da = Parallel(n_jobs=-1)(delayed(get_data)(split) for split in tqdm(splits, desc="Loading audio"))
    
    dataset = eval_dataset()
    for d in da:
        dataset.fill_data(d[0], d[1])
    
    hypothesis = []
    ground_truth = []
    
    print("Running inference...")
    for i in tqdm(range(len(dataset)), desc="Transcribing"):
        op = whisper_asr(dataset[i]['raw'])['text']
        hypothesis.append(op)
        ground_truth.append(dataset[i]['reference'])
    
    print("Normalizing predictions...")
    normalized_hypothesis = [processor.tokenizer._normalize(x) if len(processor.tokenizer._normalize(x)) > 0 else 'NA' for x in hypothesis]
    normalized_reference = [processor.tokenizer._normalize(x) if len(processor.tokenizer._normalize(x)) > 0 else 'NA' for x in ground_truth]
    
    # Create DataFrame with results
    df = pd.DataFrame()
    df['path'] = [x[0]['path'] for x in da]
    df['hypothesis'] = hypothesis
    df['ground_truth'] = ground_truth
    df['normalized_hypothesis'] = normalized_hypothesis
    df['normalized_reference'] = normalized_reference
    
    output_csv = model + '.csv'
    df.to_csv(output_csv, index=False)
    print(f"Results saved to: {output_csv}")
    
    # Calculate WER
    wer = load("wer")
    original_wer = 100 * wer.compute(references=ground_truth, predictions=hypothesis)
    normalized_wer = 100 * wer.compute(references=normalized_reference, predictions=normalized_hypothesis)
    
    print(f"\nResults:")
    print(f"Original WER: {original_wer:.2f}%")
    print(f"Normalized WER: {normalized_wer:.2f}%")
    
    # Log results
    with open('UPDATED_logs.txt', 'a') as writer:
        print(
            manifest_path, arch, dataset_name, owner, split_name,
            'Original: ' + str(original_wer),
            'Normalized: ' + str(normalized_wer),
            "\n",
            file=writer
        )
    print(f"Results appended to: UPDATED_logs.txt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=str,
        default="/mnt/diyo_data/datasets/svarah/test_manifest.json",
        help="Manifest path",
    )
    args = parser.parse_args()
    main(args)

