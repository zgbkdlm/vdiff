#!/bin/bash

# fixed parameters
d=128
ref_var=16
nstepss='4 8 16 32 64 128'

export JAX_PLATFORMS=cpu

mkdir -p ./checkerboard/results

for integrator in 'ev' 'em' 'emm' 'ddpm'
do
  for scheduler in 'molchan' 'riemann' 'riemann_x_lin' 'riemann_x_geo' 'lin' 'cos' 'geo'
  do
    if [[ $scheduler == 'molchan' || $scheduler == 'riemann' ]]; then
      if [[ $integrator == 'em' ]]; then
        continue
      fi
      Hs='0.1 0.3 0.5 0.7 0.9 666'
    elif [[ $scheduler == 'riemann_x_lin' || $scheduler == 'riemann_x_geo' ]]; then
      if [[ $integrator == 'em' ]]; then
        continue
      fi
      Hs='0.9'
    else
      Hs='0.5'
    fi

    for H in $Hs
    do
      for true_ref in '' '--true_ref'
      do
        if [[ $true_ref == '--true_ref' && $scheduler != 'molchan' ]]; then
          continue
        fi
        if [[ "$1" == "--theia" ]]; then
          # run on theia, at most 15 runs at one time
          for nsteps in $nstepss
          do
            while (( $(jobs -rp | wc -l) >= 15 )); do wait -n; done
            python ./checkerboard/run.py --d=$d --integrator=$integrator --nsteps=$nsteps --scheduler=$scheduler --H=$H --ref_var=$ref_var --proj_last $true_ref &
          done
        else
          # run on Arrhenius, at most 20 jobs submissions at one time
          while (( $(squeue --me -h -n checkerboard | wc -l) >= 20 )); do sleep 30; done
          sbatch slurm_checkerboard.sh $d $integrator $scheduler $H $ref_var "$nstepss" $true_ref
        fi
      done
    done
  done
done
wait

# post run on theia
if [[ "$1" == "--theia" ]]; then
  python ./checkerboard/post_run.py
fi
