#!/bin/bash

task="quantum_classical"

# Check if sbatch is available
if command -v sbatch > /dev/null; then
  sbatch_cmd="sbatch"
else
  echo "\033[1;31mYou are not in a slurm environment. Executing experiments sequentially!\033[0m"
  sbatch_cmd=""
fi

if [ -z "$sbatch_cmd" ]; then
    echo "\033[1;32mExecuting experiment with task:\033[0m -t $task"
    ./scripts/job.sh -t $task -e weight_shift
else
    $sbatch_cmd --job-name="$task" scripts/job.sh -t $task -e weight_shift
fi