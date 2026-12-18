#!/bin/bash
#SBATCH -J semantic_comm                         # Job name
#SBATCH -o outputs/myjob-%j.out                  # Output file (%j expands to job ID)
#SBATCH -e error_messages/myjob-%j.err           # Error file (%j expands to job ID)
#SBATCH -N 1                                     # Number of nodes
#SBATCH -n 1                                     # Number of tasks
#SBATCH -c 4                                     # number of CPUs per task
#SBATCH -t 0-36:00:00                            # Time limit (days-hrs:min:sec)
#SBATCH -p wiss                                  # Queue or partition name
#SBATCH --mem=16G                                # Maximum Memory allowance is 2 times the specified value
#SBATCH --gres=gpu                               # Request a GPU

# Submit from the project folder:   mkdir -p outputs error_messages && sbatch slurm_job.sh
# Runs all 12 alpha values in one job (Task 1 -> Task 2 -> comparison per alpha, then plots).
# Finished parts are kept. To run only some alphas and/or steps, e.g. the missing upper bounds:
#   sbatch --export=ALL,ALPHAS="0.9 0.95 0.99 1.0",STEPS="upper plots" slurm_job.sh
# Steps: task1 task2 compare lower upper plots

# Make sure that numpy does not use all CPU cores!
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export OMP_NUM_THREADS=4

# Load modules / set environment variables
source ~/.bashrc
conda activate semantic_comm

ALPHAS=${ALPHAS:-"0.0 0.3 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95 0.99 1.0"}
STEPS=${STEPS:-"task1 task2 compare lower upper plots"}

SECONDS=0

# Execute the job (in the folder where sbatch was called, i.e. the project folder)
cd "$SLURM_SUBMIT_DIR"
echo "starting python program in $(pwd) | alphas: $ALPHAS | steps: $STEPS"

srun python -u run_all.py --alphas $ALPHAS --steps $STEPS

sstat -j $SLURM_JOB_ID.batch

DURATION=$SECONDS

echo "$(($DURATION / 3600)) hours, $((($DURATION / 60) % 60)) minutes and $(($DURATION % 60)) seconds elapsed."

HOSTNAME=$(hostname)
srun echo $HOSTNAME
wait
echo "$(date): Finished jobs!"
