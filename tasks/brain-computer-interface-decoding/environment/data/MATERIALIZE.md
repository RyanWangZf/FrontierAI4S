# Prepare EEG data

## Install the prepared releases

From the repository root, run `runner/prepare.sh brain-computer-interface-decoding DATA_ROOT`.
Export `HF_TOKEN` for an account that has obtained TUH authorization and approval for the
controlled release. The runner installs [the preparation dependencies](../requirements-data.txt)
and calls the following command from the task directory.

```bash
bash environment/data/materialize.sh release "$DATA_ROOT"
```

The installer checks the pinned release manifests and verifies the size and SHA-256 of every
downloaded runtime file. The runner records `DATA_ROOT/runtime/development` as `TASK_DATA_DIR`
and `DATA_ROOT/runtime/private` as `TASK_PRIVATE_DIR`.

| Data | Pinned configuration | Release |
| --- | --- | --- |
| AD65, OpenBMI, Longitudinal | `public` in [download-source.json](download-source.json) | [Public prepared data](https://huggingface.co/datasets/openssi-dev/frontierai4s-brain-computer-interface-decoding) |
| TUEV | `controlled` in [download-source.json](download-source.json) | [Controlled FACED and TUEV data](https://huggingface.co/datasets/AI4Sci-BCI/AI4BCI_private_dataset) |
| CBraMod and CodeBrain initialization | [pretrained.lock.json](../baseline/braindecode/pretrained.lock.json) | Public Braindecode checkpoints, BSD-3-Clause |

The installer stages the four scored cohorts. It verifies the controlled runtime download, which
also contains FACED, and stages only TUEV from that release. Keep source archives, private data,
credentials, and any other model weights outside the agent container. The
[development Compose file](../docker-compose.yaml) lists the individual read-only mounts.
The [verifier Compose file](../../tests/docker-compose.yaml) mounts the separate private root.

## Rebuild from source

Run the commands below from the task directory in a controller environment with
`environment/requirements-data.txt` installed. The data preparation pins MNE 1.10.2. The
OpenNeuro Git revisions are pinned in [download.py](download.py) and the 108 OpenBMI motor
imagery objects are pinned by checksum, size, and timestamp in [openbmi.lock.json](openbmi.lock.json).

```bash
python environment/data/download.py ad65 "$SOURCE_ROOT/ad65"
python environment/data/download.py openbmi "$SOURCE_ROOT/openbmi"
python environment/data/download.py longitudinal "$SOURCE_ROOT/longitudinal"
```

| Track | Required input | Source |
| --- | --- | --- |
| AD65 | `participants.tsv` and the eyes-closed EEGLAB files and companions in `derivatives/sub-*/eeg/` | CC0. [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504) |
| OpenBMI | All 108 `sess??_subj??_EEG_MI.mat` files from 54 subjects and two sessions | CC0. [GigaDB 100542](https://gigadb.org/dataset/100542) |
| Longitudinal | `sub-*/ses-*/eeg/*_eeg.vhdr` with companion signal files and `*_channels.tsv` | CC0. [OpenNeuro ds007176](https://openneuro.org/datasets/ds007176) |
| TUEV | Final CBraMod `processed/{processed_train,processed_eval,processed_test}` directories with pickles | TUH data use agreement. [TUH EEG access](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/index.shtml) |

An approved account can also obtain the processed TUEV inputs from the
[controlled dataset snapshot](https://huggingface.co/datasets/AI4Sci-BCI/AI4BCI_private_dataset)
at revision `1672c0343a719761fea07b2590cfe4214000b957`. To check a complete download
against the release manifest, run `python environment/data/verify_hf_release.py DOWNLOAD_DIR`.
The [CBraMod source snapshot](cbramod_reference/README.md) documents the upstream preprocessing
and retains the MIT license. The source importer consumes the processed files.

With `RUNTIME_ROOT` set to a new destination, run:

```bash
bash environment/data/materialize.sh tuev --source "$SOURCE_ROOT/TUEV/processed" --destination "$RUNTIME_ROOT"
bash environment/data/materialize.sh ad65 --source "$SOURCE_ROOT/ad65" --destination "$RUNTIME_ROOT"
bash environment/data/materialize.sh openbmi --source "$SOURCE_ROOT/openbmi" --destination "$RUNTIME_ROOT"
bash environment/data/materialize.sh longitudinal --source "$SOURCE_ROOT/longitudinal" --destination "$RUNTIME_ROOT"
```

TUEV keeps the provider's official test set. The importer combines the development folders and
checks the filename and subject inventories. It then assigns the first 232 sorted subjects to
training and the remaining 58 to development evaluation. Supported train, validation, and test
input counts are `66050/17882/29421`, `68445/15487/29421`, and `83932/0/29421`.

AD65, OpenBMI, and Longitudinal split by subject with seed 3407, keeping each subject's sessions
together. AD65 stratifies by diagnosis. AD65 uses the preprocessed derivatives, resampled to
200 Hz in 10-second windows. OpenBMI and Longitudinal filter at 0.5 to 45 Hz and resample to
200 Hz. OpenBMI includes offline and online trials in 4-second windows. Longitudinal uses
2-second windows labeled eyes closed (0) or eyes open (1). The materializer writes float32
arrays in microvolts.

For independent checks, run `python environment/data/validate_runtime.py "$RUNTIME_ROOT"` or
`python environment/data/audit_official.py tuev "$SOURCE_ROOT/TUEV/processed" "$RUNTIME_ROOT"`.
The first checks runtime integrity and the second compares sampled values and labels with the
source. Keep `records/opaque-id-key` private. The key and source paths control the opaque IDs
and test ordering. Use the pinned prepared releases for the exact published IDs.

The source importer also supports a FACED rebuild from an authorized CBraMod `FACED/data.mdb`
with train, validation, and test members. The cohort is outside the scored task.
[FACED data access](https://www.synapse.org/Synapse:syn50614194/datasets/)
