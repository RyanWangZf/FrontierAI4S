#!/usr/bin/env bash
# Download or build a task's data, then write $ENVS_DIR/TASK.env (TASK_DATA_DIR, TASK_PRIVATE_DIR).
#   prepare.sh TASK DATA_ROOT
# Each branch runs the command documented in the task's environment/data/MATERIALIZE.md (or
# README). Private Hugging Face repositories need HF_TOKEN in the environment; it is passed to the
# download step only and never reaches an agent container.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$here/config.sh"
task=$1; mkdir -p "$2"; root=$(cd "$2" && pwd); t="$TASKS_DIR/$task"
[ -d "$t" ] || { echo "Unknown task $task" >&2; exit 1; }
image="${PREPARE_IMAGE:-frontierai4s-prepare:1}"
inbox() {  # inbox "pip pins" "command"  — run in the prepare image with the task and the data root
  $DOCKER image inspect "$image" >/dev/null 2>&1 || $DOCKER build -q -f "$here/Dockerfile.prepare" -t "$image" "$here"
  # Pass requirement specifiers as data. Shell operators in version ranges must stay literal.
  local -a requirements
  local pins
  read -ra requirements <<< "$1"
  printf -v pins '%q ' "${requirements[@]}"
  $DOCKER run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp ${HF_TOKEN:+-e HF_TOKEN} -v "$t:/task:ro" -v "$root:$root" -w /task "$image" bash -c \
    "uv venv -q /tmp/v && uv pip install -q --python /tmp/v/bin/python $pins && export PATH=/tmp/v/bin:\$PATH && $2" -- "${@:3}"
}
case "$task" in
  genome-sequence-to-function)            # prepared release from HF, verified; docker-based
    bash "$t/environment/data/materialize.sh" release "$root"
    data=$root; private=$root ;;
  single-cell-perturbation-prediction)    # prepared release (dev/ + private/) and SE-600M
    inbox "huggingface_hub>=1.0" "VCZ_MATERIALIZE_PYTHON=/tmp/v/bin/python bash environment/data/fetch_release.sh $root"
    data=$root/dev; private=$root/private ;;
  mass-spectrometry-molecule-retrieval)   # prepared public view + private grader labels
    inbox "huggingface_hub==0.36.2" "bash environment/data/materialize.sh $root/public $root/labels"
    data=$root/public; private=$root/labels ;;
  pde-surrogate)
    # The portable runner needs both complete views in one invocation. Keep the
    # existing release-only command for operators staging upstream files separately.
    if [[ ${PDE_FULL_VIEWS:-0} == 1 ]]; then
      inbox "huggingface_hub==0.36.2 h5py==3.16.0 numpy" '
        set -eu
        materializer=environment/data/materialize.py
        split=environment/data/split.json
        python "$materializer" "$1/agent" --from-release --subtree train
        python "$materializer" "$1/agent" --pools "$split" --sources -
        python "$materializer" "$1/verifier-upstream" --manifest "$split" --sources -
      ' "$root"
      data=$root/agent; private=$root/verifier-upstream
    else
      inbox "huggingface_hub==0.36.2 h5py==3.16.0 numpy" \
        "python environment/data/materialize.py $root/agent --from-release --subtree train && python environment/data/materialize.py $root/verifier --from-release"
      data=$root/agent; private=$root/verifier
    fi ;;
  target-based-drug-screening)
    # Run the pinned release recipe and stage just the allowed files in each view.
    inbox "-r environment/data/requirements.txt" '
      set -eu
      export HF_HOME="$1/.hf-cache"
      bash environment/data/materialize.sh "$1/materialized"
      python environment/data/prepare_pretrained.py "$1/pretrained"
      python environment/data/stage_task_data.py --data-root "$1/materialized" \
        --pretrained-root "$1/pretrained" --development-root "$1/development" --private-root "$1/private"
      # The staged roots are mode 0700. Keep them accessible to the data-root owner.
      chown --reference="$1" "$1/development" "$1/private"
    ' "$root"
    data=$root/development; private=$root/private ;;
  timeseries-forecasting)                 # GiftEval + pretraining corpus (275 GB), validation cases
    inbox "huggingface_hub numpy pandas pyarrow datasets" \
      "python environment/data/materialize.py $root && python environment/evaluation/make_cases.py --data $root --manifest environment/data/split.json --split valid --input $root/valid/input --truth $root/valid/truth"
    data=$root; private=$root ;;
  surface-code-decoding)                  # development + verifier roles; grader role needs HF_TOKEN
    inbox "huggingface-hub==0.35.3" \
      "python environment/data/materialize.py --output $root --roles development verifier && python environment/data/materialize.py --output $root --roles grader"
    data=$root; private=$root/grader ;;
  natural-disease-progression)            # credentialed HF release (MIMIC-IV terms), then re-split
    rev=f7da2d06295f1ed614de0ceb5619b3f72dbaedd7
    inbox "huggingface_hub>=1.0" "hf download ScienceRSI/natural-disease-progression --repo-type dataset --revision $rev --local-dir $root/release"
    $DOCKER build -q -f "$t/tests/Dockerfile" --target grader -t ndp-grader "$t"
    $DOCKER run --rm --network none -v "$root/release:/source:ro" -v "$t:/task:ro" -v "$root:/out" ndp-grader \
      python /task/environment/data/build_heldout_split.py --source /source --output /out/runtime
    data=$root/runtime/development; private=$root/runtime/private ;;
  probabilistic-global-weather)           # frozen prepared resources (~206 GB, public HF, pinned commit)
    inbox "huggingface_hub>=1.0,<2" "bash environment/data/materialize.sh $root"
    data=$root; private=$root ;;
  rfd4-inference-search)
    bash "$t/environment/data/materialize.sh" "$root"
    data=$root/development; private=$root/private ;;
  protein-folding-prediction)             # FoldBench release (73 GB, pinned HF commit, every file checksummed)
    inbox "huggingface_hub[hf_xet]>=1.0" "bash environment/data/materialize.sh $root"
    data=$root; private=$root ;;
  protein-sequence-modeling)              # PEER tasks (TAPE/PEER S3) + full UniRef50 2026_03 decontaminated with MMseqs2 (~6 h on 32 CPUs)
    # UniProt serves only the current UniRef50 release; after 2026_03 leaves that slot the pinned file is in
    # previous_releases/release-2026_03/ (build_pretrain_subset.py fails closed on drift).
    inbox "lmdb numpy" "bash environment/data/materialize.sh $root && mkdir -p $root/cache /tmp/mm && curl -sL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz | tar xz --no-same-owner -C /tmp/mm && export PATH=/tmp/mm/mmseqs/bin:\$PATH && curl -sS -C - -o $root/cache/uniref50.fasta.gz https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz && curl -sS -o $root/cache/uniref50.release_note https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.release_note && python3 environment/data/build_pretrain_subset.py $root --all --uniref50 $root/cache/uniref50.fasta.gz --release-note $root/cache/uniref50.release_note --workdir $root/work --threads \$(nproc)"
    data=$root; private=$root ;;
  protein-design)                         # prepared development views (RCSB snapshot of 2026-10-06, HF) + vendored evaluation view
    inbox "huggingface_hub[hf_xet]>=1.0" "hf download openssi-dev/frontierai4s-protein-design --repo-type dataset --local-dir $root/_dl --include 'development-*.tar' --include MANIFEST.json && for x in $root/_dl/development-*.tar; do tar xf \$x -C $root; done"
    $DOCKER build -q -f "$t/environment/Dockerfile" -t protein-design-dev "$t"
    $DOCKER run --rm -v "$t:/task:ro" -v "$root:/out" --entrypoint python3 protein-design-dev /task/environment/data/ingest_targets.py --output-root /out/evaluation
    data=$root; private=$root ;;
  molecular-pretraining-transfer)         # rebuilt from pinned public sources in the task's runtime image (179 GiB download)
    $DOCKER build -q -f "$t/environment/Dockerfile" --target runtime -t mpt-runtime "$t"
    $DOCKER run --rm -v "$t:/task:ro" -v "$root:/out" mpt-runtime bash /task/environment/data/materialize.sh /out
    data=$root; private=$root ;;
  crystal-structure-generation)           # MP-20, scorer assets (gated facebook/UMA: HF_TOKEN; MLIP hull license reviewed), sealed final suite
    $DOCKER build -q -f "$t/environment/Dockerfile" -t crystalgen-prepare "$t"
    cg() { $DOCKER run --rm ${HF_TOKEN:+-e HF_TOKEN} -v "$t:/task:ro" -v "$root:$root" crystalgen-prepare "$@"; }
    cg bash /task/environment/data/materialize.sh "$root/mp20"
    cg bash /task/environment/data/scorer_assets/materialize.sh "$root/scorer-assets" --acknowledge-hull-license-review --warm-mlips
    mkdir -p "$root/private"; [ -s "$root/private/request-seed" ] || head -c 64 /dev/urandom > "$root/private/request-seed"
    cg python3 /task/tests/requests/build_suite.py --seed-file "$root/private/request-seed" --output-root "$root/final-suite"
    data=$root; private=$root ;;
  atomistic-materials)                    # prepared HF release (89 GB: pool, val, test, models), every artifact checksummed
    read -r repo rev sha < <(python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); print(d["repo_id"], d["revision"], d["manifest_sha256"])' "$t/environment/data/download-source.json")
    inbox "huggingface_hub>=1.0,<2" "cd environment/data && python release.py install --root $root/release --repo-id $repo --revision $rev --manifest-sha256 $sha"
    data=$root/release; private=$root/release ;;
  earth-observation-pretraining-transfer)  # pinned public sources (~148 GB), materialized in the task's own runtime image
    $DOCKER build -q -f "$t/environment/Dockerfile" -t eo-runtime "$t"
    $DOCKER run --rm -v "$t:/task:ro" -v "$root:/out" -e CUDA_VISIBLE_DEVICES= eo-runtime bash -c \
      "apt-get update -qq && apt-get install -y -qq curl >/dev/null && \
       python /task/environment/data/materialize.py --pretrain-source two-shards --output /out/prepared --workers 8 && \
       mkdir -p /out/agent-data /out/private && cp -aL /out/prepared/19837 /out/agent-data/19837 && \
       python /task/environment/evaluation/screening.py prepare --data-root /out/prepared --output /out/agent-data/eval --site-fraction 1 && \
       cp -aL /out/prepared/eval/. /out/private/"
    data=$root/agent-data; private=$root/private ;;
  fruit-fly-neuron-reconstruction)        # prepared MaleCNS release (14.5 GB, public HF, pinned commit), every file size/SHA-256 checked
    inbox "huggingface_hub==2.1.1" "bash environment/data/materialize.sh --cache $root/cache --data $root/data --private $root/private"
    data=$root/data; private=$root/private ;;
  fluid-flow-control)                     # HydroGym release (423 GB, 39 cases, pinned HF commit), every file hash-verified
    inbox "huggingface_hub>=1.0,<2" "python environment/data/materialize.py $root --download"
    data=$root; private=$root ;;
  brain-computer-interface-decoding)      # public AD65/OpenBMI/Longitudinal release + controlled FACED/TUEV release (HF_TOKEN of an
                                          # approved account) + public braindecode checkpoints; every file SHA-256 checked (~30 GB)
    inbox "-r environment/requirements-data.txt" "bash environment/data/materialize.sh release $root"
    data=$root/runtime/development; private=$root/runtime/private ;;
  tokamak-magnetic-control)               # no data: the machine description is vendored into the images
    data=$root; private=$root ;;
  *) echo "No prepare recipe for $task; follow its environment/data/MATERIALIZE.md" >&2; exit 1 ;;
esac
mkdir -p "$ENVS_DIR"
printf 'TASK_DATA_DIR=%s\nTASK_PRIVATE_DIR=%s\n' "$data" "$private" > "$ENVS_DIR/$task.env"
echo "[prepare] $task ready: $ENVS_DIR/$task.env"; cat "$ENVS_DIR/$task.env"
echo "[prepare] add the data root to MOUNT_ROOTS if it is outside EVAL_ROOT: $root"
