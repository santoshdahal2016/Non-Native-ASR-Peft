import argparse
from datasets import load_dataset, Dataset
import torch
from evaluate import load
import os
from joblib import Parallel, delayed
from tqdm import tqdm
import json
import soundfile as sf
import pandas as pd
from whisper.normalizers import EnglishTextNormalizer 
import nemo.collections.asr as nemo_asr

class eval_dataset(Dataset):
    
    def __init__(self):
        self.audios = []
        self.sents = []
        
    def __len__(self):
        return len(self.audios)
    
    def __getitem__(self, i):
        return {"raw": self.audios[i]['array'], "sampling_rate":self.audios[i]['sampling_rate'], "audio_path":self.audios[i]['path'], "reference":self.sents[i]}
    
    def fill_data(self, aud, sent):
        self.audios.append(aud)
        self.sents.append(sent)

# Configuration
device = "cuda:0" if torch.cuda.is_available() else "cpu"
arch = 'stt_en_conformer_ctc_large'
dataset_name = 'svarah'
owner = 'nvidia'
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
    model_name = f'{arch}-{owner}-{dataset_name}-{split_name}'
    
    print(f"Loading Conformer model: {arch} on device: {device}")
    model = nemo_asr.models.EncDecCTCModelBPE.from_pretrained("nvidia/stt_en_conformer_ctc_small")
    
    whisper_norm = EnglishTextNormalizer()
    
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
        op = model.transcribe([dataset[i]['audio_path']])
        # Extract text from Hypothesis object
        hypothesis.append(op[0].text if hasattr(op[0], 'text') else str(op[0]))
        ground_truth.append(dataset[i]['reference'])
    
    print("Normalizing predictions...")
    normalized_hypothesis = [whisper_norm(x) if len(whisper_norm(x)) > 0 else 'NA' for x in hypothesis]
    normalized_reference = [whisper_norm(x) if len(whisper_norm(x)) > 0 else 'NA' for x in ground_truth]
    
    # Create DataFrame with results
    df = pd.DataFrame()
    df['path'] = [x[0]['path'] for x in da]
    df['hypothesis'] = hypothesis
    df['ground_truth'] = ground_truth
    df['normalized_hypothesis'] = normalized_hypothesis
    df['normalized_reference'] = normalized_reference
    
    output_csv = model_name + '.csv'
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
    with open('logs.txt', 'a') as writer:
        print(
            manifest_path, arch, dataset_name, owner, split_name,
            'Original: ' + str(original_wer),
            'Normalized: ' + str(normalized_wer),
            "\n",
            file=writer
        )
    print(f"Results appended to: logs.txt")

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

