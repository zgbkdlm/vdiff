#!/bin/bash
#SBATCH -A naiss2026-3-931-cpu
#SBATCH -p cpu
#SBATCH -J checkerboard
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -o train-sb.log
#SBATCH -t 00:30:00

d=$1
integrator=$2
scheduler=$3
H=$4
ref_var=$5
nstepss=$6
true_ref=$7

cd $WRKDIR/vdiff
source .venv/bin/activate

cd ./experiments
mkdir -p ./checkerboard/results

export JAX_PLATFORMS=cpu

for nsteps in $nstepss
do
  python ./checkerboard/run.py --d=$d --integrator=$integrator --nsteps=$nsteps --scheduler=$scheduler --H=$H --ref_var=$ref_var --proj_last $true_ref
done
