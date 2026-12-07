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


## 5. Commands for every run in the paper

All runs assume `COMMON` is set as above. Flags that override `COMMON` (`--temporal`) come after `$COMMON`.

### ABIDE replication (230 timepoints)

```bash
# MSSTAN, L = 230
sbatch run_experiments.sh abide230.pt abide_t230/msstan $COMMON
```

### ABIDE: pooling (Reformer temporal attention)

```bash
# MSSTAN baseline
sbatch run_experiments.sh abide176.pt abide/msstan $COMMON
# TopKPool
sbatch run_experiments.sh abide176.pt abide/pool_topk --pool topk $COMMON
# SAGPool
sbatch run_experiments.sh abide176.pt abide/pool_sag --pool sag $COMMON
# ASAP
sbatch run_experiments.sh abide176.pt abide/pool_asap --pool asap $COMMON
# Module A, per scale
sbatch run_experiments.sh abide176.pt abide/moduleA_scale --pool learnable --rho_mode scale $COMMON
# Module A, per subject
sbatch run_experiments.sh abide176.pt abide/moduleA_subject --pool learnable --rho_mode subject --save_regions $COMMON
```

### ABIDE: temporal attention (MSSTAN pooling)

```bash
# Full attention
sbatch run_experiments.sh abide176.pt abide/temporal_full $COMMON --temporal full
# Soft LSH on pooled features
sbatch run_experiments.sh abide176.pt abide/temporal_softlsh $COMMON --temporal featlsh
# Module B
sbatch run_experiments.sh abide176.pt abide/moduleB $COMMON --temporal topolsh
```

### ABIDE: combinations

```bash
# SAGPool + soft LSH
sbatch run_experiments.sh abide176.pt abide/sag_softlsh --pool sag $COMMON --temporal featlsh
# SAGPool + Module B
sbatch run_experiments.sh abide176.pt abide/sag_moduleB --pool sag $COMMON --temporal topolsh
# Module A (per subject) + Module B
sbatch run_experiments.sh abide176.pt abide/moduleA_moduleB --pool learnable --rho_mode subject --save_regions $COMMON --temporal topolsh
```

### ADHD-200: pooling (Reformer temporal attention)

```bash
# MSSTAN baseline
sbatch run_experiments.sh adhd172.pt adhd/msstan $COMMON
# TopKPool
sbatch run_experiments.sh adhd172.pt adhd/pool_topk --pool topk $COMMON
# SAGPool
sbatch run_experiments.sh adhd172.pt adhd/pool_sag --pool sag $COMMON
# ASAP
sbatch run_experiments.sh adhd172.pt adhd/pool_asap --pool asap $COMMON
# Module A, per scale
sbatch run_experiments.sh adhd172.pt adhd/moduleA_scale --pool learnable --rho_mode scale $COMMON
# Module A, per subject
sbatch run_experiments.sh adhd172.pt adhd/moduleA_subject --pool learnable --rho_mode subject --save_regions $COMMON
```

### ADHD-200: temporal attention (MSSTAN pooling)

```bash
# Full attention
sbatch run_experiments.sh adhd172.pt adhd/temporal_full $COMMON --temporal full
# Soft LSH on pooled features
sbatch run_experiments.sh adhd172.pt adhd/temporal_softlsh $COMMON --temporal featlsh
# Module B
sbatch run_experiments.sh adhd172.pt adhd/moduleB $COMMON --temporal topolsh
```

### ADHD-200: combinations

```bash
# SAGPool + soft LSH
sbatch run_experiments.sh adhd172.pt adhd/sag_softlsh --pool sag $COMMON --temporal featlsh
# SAGPool + Module B
sbatch run_experiments.sh adhd172.pt adhd/sag_moduleB --pool sag $COMMON --temporal topolsh
# Module A (per subject) + Module B
sbatch run_experiments.sh adhd172.pt adhd/moduleA_moduleB --pool learnable --rho_mode subject --save_regions $COMMON --temporal topolsh
```

### Static baseline (CPU, no SLURM needed)

```bash
# Static FC + logistic regression, ABIDE
python static_baseline.py --data abide176.pt --split kfold --auc_from pred --repeats 10 --csv results/static_abide.csv
# Static FC + logistic regression, ADHD-200
python static_baseline.py --data adhd172.pt --split kfold --auc_from pred --repeats 10 --csv results/static_adhd.csv
```
