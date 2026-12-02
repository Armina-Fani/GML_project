#!/bin/bash
#SBATCH --job-name=msstan
#SBATCH --nodes=1
#SBATCH -c 4
#SBATCH --mem=32g
#SBATCH --gres=gpu:A40:1
#SBATCH --output=./log/output_%A_%a.log
#SBATCH --error=./log/error_%A_%a.log
#SBATCH --time=60:00:00
#SBATCH -p qTRDGPU
#SBATCH -A psy53c17

mkdir -p logs

DATA=$1; NAME=$2; shift 2
python train.py --data "$DATA" --run_name "$NAME" --epochs 200 --patience 100 --quiet "$@"
