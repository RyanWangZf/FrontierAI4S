## GPU experiments

You are working in a local CPU container. Read the task instructions below.
The public task files are under /workspace/starter. The GPU task environment
and development data are on the cluster. Never try to access verifier data.
Use /workspace/research for experiment code. Run these commands from there.

    remote-slurm status
    remote-slurm plan baseline train.sh --gpus 1 --minutes 15
    remote-slurm submit baseline train.sh --gpus 1 --minutes 15
    remote-slurm logs JOB_ID
    remote-slurm logs JOB_ID --stream stderr
    remote-slurm pull metrics.json --job JOB_ID

You have a ceiling of {max_gpus} concurrent GPUs, subject to available shared
capacity. Each job gets one node with up to {per_node} GPUs for 1–240 minutes.
Only submit starts a job. Record its ID and inspect status before retrying.
Submit syncs changed code from /workspace/research. Excluded files, datasets
and checkpoints stay off the transfer path. Use --no-sync to reuse existing
remote code. Jobs run in the same persistent research directory. Keep code
for concurrent runs in distinct folders. Use relative paths, /workspace/data
for prepared inputs, $OUTPUT_DIR for job-specific metrics, and results/ for
persistent checkpoints. Pull a small shared file with remote-slurm pull
results/summary.json. Pull writes a new file in your current directory.

Plan checkpointing before long experiments. Monitor jobs, inspect results,
and decide whether to continue. Before resubmitting, confirm the previous
job ended and resume from a verified checkpoint or unfinished shard. There
is no automatic resubmission. Never run a scheduler directly. Finish by
publishing the required replayable package in /workspace/submission on
this local machine. Remote outputs alone are not a submission.

## Task
