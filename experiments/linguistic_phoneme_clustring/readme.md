python experiments/linguistic_phoneme_clustring/visualize_cluster.py \
  --timit_root /home/diyogpu1/experiments/accentedasr/dataset/timit/lisa/data/timit/raw/TIMIT \
  --model_path /home/diyogpu1/experiments/accentedasr/models/stt_en_conformer_ctc_small.nemo \
  --output_dir experiments/linguistic_phoneme_clustring/results_strong \
  --method tsne \
  --n_components 2 \
  --mode simple



  python experiments/linguistic_phoneme_clustring/visualize_cluster.py \
  --timit_root /home/diyogpu1/experiments/accentedasr/dataset/timit/lisa/data/timit/raw/TIMIT \
  --model_path /home/diyogpu1/experiments/accentedasr/models/stt_en_conformer_ctc_small.nemo \
  --output_dir experiments/linguistic_phoneme_clustring/results_simple \
  --method tsne \
  --n_components 2 \
  --mode strong