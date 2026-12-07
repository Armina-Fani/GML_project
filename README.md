# MSSTAN-PyG + Module A and B

A PyTorch Geometric re-implementation of MSSTAN (Kong et al., IEEE TMI 2025) with learnable pooling ratios and topology-based LSH hashing.

## Files

| file | what it does |
|---|---|
| `prepare_data.py` | downloads ABIDE and creates a `.pt` file of ROI time series + labels |
| `graphs.py` | Creates graphs on the fly on GPU by calculating sliding-window FC → top-20% thresholded graphs → one PyG disjoint batch |
| `model.py` | The model implementation, including my module A and B |
| `train.py` | Repeated stratified k-fold training/eval, writes per-fold JSON |
| `summarize.py` | turns all runs into a markdown results table |
| `run_experiments.sh` | SLURM job-array template for the experiment list below |
| `analyze_regions.py` | checks which brain regions Module A prioritizes for patients vs. controls |
| `analyze_rho.py` | looks at the distribution of learned rations per subject per branch and determines if any conclusions can be reached |
| `check_lsh_coverage.py` | checks what percentage of windows actually attend to each other in the bucketing scheme |
| `staticBaseline.py` | runs a static FC + logistic regression as a baseline |
| `ablation.py` | generates the ablation figure included in the report |

## 1. To create an environment:

```bash
conda create -n msstan python=3.11 -y && conda activate msstan
pip install torch --index-url https://download.pytorch.org/whl/cu124 #or whatever cuda matches
pip install -r requirements.txt
python -c "import torch, torch_geometric; print(torch.cuda.is_available(), torch_geometric.__version__)"
```

No compiled PyG extensions (torch_scatter, torch_sparse) are needed.
## 3. Data

ABIDE:

```bash
python prepare_data.py --source abide --out abide.pt --total_len 176
```

ADHD-200: I first downloaded the data from its Neuro Bureau release on NITRC and then prepared it using the above script.

## 4. Experiments

Default protocol: 10-fold stratified CV, 10% of each training fold held out for checkpoint selection. Add
`--select test` to reproduce the original code's  protocol, which picks the checkpoint by test loss.

I ran all experiments with the following common parameters:

`COMMON="--ratios 0.4 0.6 0.8 --window 100 --step 2 --threshold 0.2 \
  --hidden 90 --heads 1 --temporal_heads 1 --temporal lsh \
  --spatial_dropout 0.1 --dropout 0 --batch_size 64 --lr 3e-4 --weight_decay 1e-3 \
  --loss ce --flood 0.5 --epochs 500 --patience 100 \
  --select test --split kfold --auc_from pred --repeats 10"`

Results and per-fold JSONS can be found for all my run in the results folder, split between abide and adhd. Additional figures and csvs as a result of other figure-generating or analyses files are also included here.

`python summarize.py results/` prints the table summarizing all the results
`rho_per_subject` can compare the learned ratio between patients and controls.
