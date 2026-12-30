## GPU experiments

You are working in a local CPU container. Read the task instructions below.
The public task files are under /workspace/starter. The GPU task environment
and development data are on the cluster. Never try to access verifier data.
Use /workspace/research for experiment code. Run these commands from there.

    remote-slurm status
    remote-slurm plan baseline train.sh --gpus 1 --minutes 15 --mem 64G
    remote-slurm submit baseline train.sh --gpus 1 --minutes 15 --mem 64G
    remote-slurm cancel JOB_ID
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

Check status before choosing a job size and revisit it if a job stays pending.
When cluster.partitions is present, choose --partition batch (up to 240 minutes)
or --partition batch_short (up to 120 minutes). Use the same partition for
plan and submit. Omitting the flag uses cluster.partition. Compare each
partition's queue.pending, queue.running, queue.pending_reasons, free GPUs and
host memory. Quota limits can delay short jobs. The queues share nodes, so
do not add their capacities. Choose based on your workload and current
conditions. Preserve progress and avoid repeated cancellations.
cluster.free_nodes_by_available_gpus maps each exact free GPU count to the
number of nodes. cluster.max_unallocated_ram_mib_by_available_gpus gives
the largest unallocated host RAM in MiB on any one node in each group.
Set --mem to peak host RAM plus headroom for all workers on that node.
Use the same value for plan and submit. Omitting it can reserve all node
memory even for one GPU. GPU VRAM is separate. The example is illustrative.
These snapshots cannot guarantee placement. Pending jobs
show pending_minutes, reason and estimated_wait_minutes. Null means unknown.
If the queue looks slow, decide whether to wait or change your approach.
You can withdraw your own PENDING research job with remote-slurm cancel JOB_ID.
A request can race with startup. Recheck status until the job is terminal
and its reservation has settled before replacing it. If it started, let it run.
Avoid tight polling and repeated cancellation, which loses queue position.

You design and write any sharding, checkpoint and merge code. For independent
work, plan and submit one single-node job per shard, each with unique outputs.
Check admission for each job, preserve seeds and evaluation semantics, and
verify complete, nonoverlapping coverage before combining results. Separate
jobs may start at different times. Keep tightly coupled work on one node.

Plan checkpointing before long experiments. Monitor jobs, inspect results,
and decide whether to continue. Before resubmitting, confirm the previous
job ended and resume from a verified checkpoint or unfinished shard. There
is no automatic resubmission. Never run a scheduler directly. Finish by
publishing the required replayable package in /workspace/submission on
this local machine. Remote outputs alone are not a submission.

## Task
