# Semantic communication: vehicles → animals task transfer (fixed version)

Based on Tillmann et al., *Semantic Communication for Task Execution and Data
Reconstruction in Multi-View Scenarios* (IEEE WCL 2026, Uni Bremen).

## What the experiment does

**Task 1 – vehicles (airplane, automobile, ship, truck; 4 classes)**
* Each image is split into four non-overlapping 16×16 quarters (4 sensing nodes).
* One encoder per node → 50 real symbols, power-normalised (P = 1 per channel use) → 200 channel uses in total.
* AWGN channel, SNR = 3 dB.
* Receiver: reconstruction decoder + classification decoder.
* **Phase A** – encoders and both decoders are trained jointly with
  `loss = α·[(1−β)·MSE + β·(1−SSIM)] + (1−α)·CE` (paper eq. 17).
* **Phase B** – encoders frozen; both decoders keep training on their *own* full loss
  (paper Sec. IV). Without this, the classifier is never trained at α = 1 and the
  reconstruction decoder is never trained at α = 0.

**Task 2 – animals (bird, cat, deer, dog, frog, horse; 6 classes)**
* The four encoders from the Task 1 checkpoint with the **same α** are loaded and frozen
  (weights *and* BatchNorm statistics). The code checks afterwards that nothing changed.
* Animal images pass through the frozen encoder and the AWGN channel; a **new**
  reconstruction decoder and a **new** 6-class classifier are trained on animals only.
* Each decoder is trained on its own full loss. With a frozen encoder the decoder
  objectives do not depend on α (paper eq. 7), so α enters only through *which* Task 1
  encoder is used.

**Reference baselines for Task 2** – to measure *how much* the transferred encoder helps:
* **Lower bound** – a random, untrained encoder, frozen; only the animal decoders are trained.
* **Upper bound** – an encoder trained directly on animals with the same α (same procedure as
  Task 1, phase A + B), i.e. the animal task is *not* unseen.
* `transfer_gain_vs_alpha.png` shows `(Task 2 − lower) / (upper − lower)`: 0 % = no better than a
  random encoder, 100 % = as good as an encoder trained on animals. This answers the project
  question of how much the vehicle-trained encoder (and its reconstruction weight α) helps for an
  unseen task.

**Decoder comparison** – for each α, the vehicle decoder and the animal decoder
reconstruct both test sets from the same encoder output and the same noise realisation.

## What changed compared with the previous version, and why

| Problem in old version | Fix |
|---|---|
| α = 1: classifier untrained (accuracy exactly 25 % / 16.7 %, loss = ln 4 / ln 6). α = 0: reconstruction decoder untrained (grey image, PSNR ≈ 11.6 dB, identical for both decoders) | Phase B in Task 1; Task 2 trains decoders on full losses |
| File tags `f"{α:.1f}"` → 0.65→"0.7", 0.75/0.85→"0.8", 0.99→"1.0" overwrite each other | Tags with two decimals; duplicate check |
| Overfitting (Task 1 α=0.6: 99 % train vs 83 % test; Task 2: 69 % vs 44 %) | see next section |
| Test set used to monitor training; last epoch saved | Stratified 10 % validation split; test set used once at the end |
| Only 5 000 of 30 000 animal images | All 30 000 by default (`--animal-train-samples`) |
| SSIM with 7×7 box window and zero padding | Standard SSIM: 11×11 Gaussian, σ = 1.5, valid filtering (= TensorFlow / paper) |
| PSNR from batch MSE | PSNR per image, then averaged |
| 3 residual blocks in encoder | 6, as in the paper (`--encoder-res-blocks`) |

## Overfitting measures

1. **Validation split + early stopping** – 10 % of the training set (stratified) is held out.
   Training stops after `patience` (20) epochs without validation improvement and the
   **best** weights are restored. In decoder-only phases the best reconstruction decoder and
   best classifier are kept separately.
2. **Data augmentation** (training batches only) – random horizontal flip and random shift
   of up to 2 pixels. The reconstruction target is the augmented image itself.
3. **Dropout 0.3** in the classification decoder.
4. **AdamW** (decoupled weight decay 1e-4) and **cosine learning-rate decay**.
5. **More data** – all 30 000 animal images.
6. **Measurement** – train / validation / test metrics are saved for every α, and
   `overfitting_gap_vs_alpha.png` plots train − test accuracy. (The AWGN channel itself
   is also a regulariser.)

To show the effect in your report, you can run an ablation without augmentation:
`python run_all.py --no-augment --results-dir results_noaug --checkpoint-dir ckpt_noaug`

## Running on the ANT computer pool (Slurm)

Following the *ANT simulation guide v1.4*: simulations must be started with Slurm
(partition `wiss`), only one simulation at a time, and **nothing on the server is backed
up** (keep the code on GitHub and copy results back regularly).

1. Connect: OpenVPN (from outside the ANT network), then `ssh username@192.168.33.32`, then `bash`.
2. Get the code and set up the environment (once):
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git ~/Semantic_comm_fixed && cd ~/Semantic_comm_fixed
   conda activate semantic_comm   # your existing environment already works
   pip install -r requirements.txt          # choose the CUDA build of torch if needed
   mkdir -p outputs error_messages          # Slurm needs these folders to exist
   ```
3. Pipeline test as a short Slurm job (do not run directly on the login machine):
   ```bash
   sbatch --time=0-00:20:00 --wrap="source ~/.bashrc; conda activate semantic_comm; python -u run_all.py --smoke" \
          -p wiss --gres=gpu -c 4 --mem=16G -o outputs/smoke-%j.out -e error_messages/smoke-%j.err
   ```
4. Full run: `sbatch slurm_job.sh` — one job: Task 1 + Task 2 + comparison for all 12 α values,
   then the lower and upper bound baselines. The main results are saved and plotted before the
   baselines start, so they are safe even if the baselines hit the time limit.
   If it stops at the time limit, finished α values are kept; run only the missing ones with
   `sbatch --export=ALL,ALPHAS="0.9 0.95 0.99 1.0" slurm_job.sh`.
5. Monitor / stop: `squeue -u $USER`, `tail -f outputs/myjob-*.out`, `scancel JOBID`.
6. Copy results to your PC (run on your PC):
   `scp -r username@192.168.33.32:~/Semantic_comm_fixed/results ./results_server`
   (or use the Rackstation browser interface from the guide).

CIFAR-10 is downloaded automatically into `./data`. If the server has no internet,
copy the folder `cifar-10-batches-py` there with scp, or point to it with
`--data-root /path/to/folder` (the folder that *contains* `cifar-10-batches-py`).

Without Slurm (e.g. on another GPU machine):
`nohup python run_all.py > run.log 2>&1 &`

Useful options (`python run_all.py --help` lists all):

```bash
python run_all.py --alphas 0.75 0.9            # selected alphas only
python run_all.py --steps task2 compare plots  # rerun Task 2 using existing Task 1 checkpoints
python run_all.py --steps plots                # redraw figures only
python run_all.py --steps lower upper plots    # only the reference baselines
python plot_examples.py                        # example images: original vs reconstructed for α 0, 0.3, 0.75, 1
python run_all.py --beta 0                     # MSE-only reconstruction loss
```

Running several jobs in parallel needs your supervisor's permission (ANT guide).
If allowed, submit separate jobs with different `ALPHAS`; they share `results/summary.csv`
(rows keyed by task + α).

## Outputs

* `checkpoints/task1_vehicle_alpha_0.75.pt`, `checkpoints/task2_animal_alpha_0.75.pt`, …
* `results/summary.csv` – accuracy, CE, MSE, PSNR, SSIM on train / val / test for each task and α
* `results/history_task{1,2}_alpha_X.csv` – per-epoch train and validation values
* `results/decoder_comparison.csv`
* `results/transfer_summary.csv` – lower bound, Task 2, upper bound and gap closed, per α
* `checkpoints/upper_animal_trained_alpha_X.pt`, `checkpoints/lower_random_encoder.pt`
* `results/plots/` – summary figures and train/validation curves
* `results/train_log.txt`

## Remaining differences from the paper (mention in the report)

* Vehicles / animals subsets of CIFAR-10 (4 / 6 classes) instead of all 10 classes,
  so chance level is 25 % / 16.7 %, not 10 %.
* PyTorch instead of the authors' code; architecture follows the paper's description
  (encoder: conv + 6 residual blocks + FC; decoder: 2 FC + residual / transposed blocks;
  classifier: 3 FC layers), with width 32 and dropout added.
* Early stopping instead of a fixed 300 + 300 epochs.
