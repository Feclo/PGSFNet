# PGSFNet

Official implementation of **"End-to-end metalens diffractive snapshot spectral imaging via a physics-guided spatial-frequency reconstruction network"**.

## Environment

```bash
conda env create -f environment.yml
conda activate pgsfnet
```

## Usage

### 1. Simulation Evaluation (ICVL / NTIRE2022)

```bash
python evaluate.py --checkpoint_dir ./checkpoints/pgsfnet --dataset icvl  --data_dir /path/to/ICVL/test --gpu 0
python evaluate.py --checkpoint_dir ./checkpoints/pgsfnet --dataset ntire --data_dir /path/to/NTIRE2022/test --gpu 0
```

### 2. Real-Scene Reconstruction

```bash
python infer_real.py --png_path ./real_experiment/measurements/color_chart.png --save_rgb --gpu 0
```

### 3. Training

```bash
python train.py --data_dir /path/to/ICVL --output_dir ./checkpoints --gpu 0
```
