## Date : Dec 04 

## Insights 

1. Reviewing Literatures 
- Although sometime breakthrough can be done through old papers , but focus on latest paper , always aviod chance of dublicating already done works. 
- Collect models , dataset , compute details from the paper , which can be used for the current research.  
- If the paper is using different without proper expanation , probably they are hiding something or it may be due to compute or time constrain. 


2. Statictical Significance and LORA VS DORA 

- Every finding may not be statictical significance i) Experment performed in small dataset ii) Experment with high variance ii) Even with a large sample (e.g., 1000 samples), the mean may have a wide confidence interval (confidence bar), making the result less certain.”


3. Speech Conference 

- Odyssey
- ASRU
- Interspeech
- ICASSP



## Suggested Experments

- Embedding after Lora ? 
- Dispersion and elbo matrix 
- find out how clustering happens for i) fricatives ii) vowel iii) bi-phoneme , tri-phoneme, transition phoneme
- try Conditional Lora methods based on phoneme identifications 
- full finetuning vs all-layer lora 
- Phone selection mechanism for clustering study i) most frequent ii) random iii) error prone  phoneme


## Questions 

1. What is 1/2X after feedforward  in encoder of conformer and why ? 

-  This scales down the output of the feedforward layer. In Macaron-style feedforward, two FFN layers are used, and without scaling, their combined contribution would be twice the intended strength of a standard FFN block. The 0.5 scaling splits the feedforward contribution across the two FFNs, so the total effect is roughly equivalent to a single FFN in a standard Transformer block, preventing the FFNs from overpowering the attention and convolution modules.



