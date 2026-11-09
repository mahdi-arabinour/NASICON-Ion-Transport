# Original August and additional October CHGNet-MD trajectory evidence

**Scope:** Provenance for finished CHGNet runs only. No literature, ML, screening, finalist-selection, or DFT numerical evidence has been replaced or refitted.

## Campaigns, not interchangeable seeds

- **August 2026 originals:** `nasicon-chgnet-raw-md-20260810.tar.gz` (641,291,918 bytes); 21 `.traj` archive members. Exactly 15 are historical F1–F5 production trajectories at 600, 800, and 1000 K. Six others cover additional 800 K screen/pilot trajectories, including the interrupted pilot. The historical F2 800 K entry is `chgnet/md_pilot/ga_ord04_800K/md_800K.traj`, not an `md_screen_800K` member.
- **October 2026 replicas:** five individual `NASICON_MD_F1_20261022.tar.gz` through `NASICON_MD_F5_20261022.tar.gz` archives, six ASE trajectories each (F1–F5 × 600/800/1000 K × two seeds). The seed labels **20260811** and **20260812** are deterministic labels, **not evidence of an August execution date**. These later runs do not retrospectively change the original candidate-selection history.

All six compressed archives were verified by the author on her Mac against historically captured SHA-256 checksums on 2026-10-22. The original 15 August finalist trajectory members also matched the historical per-file `chgnet/md_multitemp/provenance/INPUT_SHA256SUMS.csv` checksum ledger. All 51 trajectory members were individually hashed in the author's local integrity run. This release retains the resulting manifest files. **The raw compressed archives themselves remain external** and were not supplied in the uploaded repository snapshot; their member-byte SHA hashes are recorded rather than reverified here.

## Read-only integrity verification

From the root of this repository:

```bash
python3 chgnet/external_raw_md_20261022/verify_md_provenance.py
```

This verifies manifest counts, paths, August historical per-file hashes, and the full October finalist–temperature–seed grid. To also verify the author's six external compressed archives *if they are available in their existing Mac locations*:

```bash
python3 chgnet/external_raw_md_20261022/verify_md_provenance.py \
    --archives-root "$HOME/Projects/Mahdi" --check-archives
```

For full trajectory member-by-member hash verification, additionally pass `--check-members`. These checks read existing files; they do not unpack, alter, or simulate scientific trajectories. External archive checking is **optional** because the archive binaries are not distributed within this Git-friendly scientific release.

Files: `ARCHIVE_SHA256.tsv` (six original archive hashes and local relative paths), `AUGUST_TRAJECTORIES_SHA256.tsv` (21 historical member hashes), and `OCTOBER_TRAJECTORIES_SHA256.tsv` (30 additional member hashes).

## Interpretation limits

File-hash integrity demonstrates byte identity, **not** that every raw trajectory passes scientific-quality criteria or that apparent Arrhenius activation energies are intrinsic experimental migration barriers. The retained processed results, QC artifacts, mechanisms, force validation and DFT structural comparison remain their own scientific evidence. Historic August screening claims must be distinguished from replicate-informed October sensitivity results; rank changes must not be narrated as new prospective selections.

All large archive binaries are intentionally kept outside the Git repository. Preserve both known copies of the original August archive; never overwrite the August trajectory set with the October replicas. No new CHGNet/MD, DFT, or other simulations are needed for this integration.
