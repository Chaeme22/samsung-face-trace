# samsung-face-trace

[![Award](https://img.shields.io/badge/DFRWS%20APAC%202026-Best%20Paper%20Award-gold?style=flat-square&logo=trophy)](https://dfrws.org/)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.fsidi.2026.302183-blue?style=flat-square)](https://doi.org/10.1016/j.fsidi.2026.302183)
[![Release](https://img.shields.io/badge/Release-v0.1.0-green?style=flat-square)](https://github.com/Chaeme22/samsung-face-trace/releases/tag/v0.1.0)

Forensic replication of Samsung Gallery's on-device face-recognition pipeline.

Given an external photo of a person, this tool decides whether the
same person appears in a Samsung Galaxy's gallery — or whether the
person *used to be* in the gallery (deleted photos can still leave
embedding fragments in `face_data`). It reproduces the cosine-rule
classifier, the GCN graph clustering and the deletion-aware ranking
that the gallery's `libsaiv_HprFace_cmh_support_jni.so` performs
internally, with the same thresholds (0.70 / 0.65 / 0.99 / 0.995).

---

## Quick start

With a rooted Samsung phone connected over USB:

```bash
pip install -e .
samsung-face-trace match suspect.jpg
```

That is the whole setup. On first run the tool extracts the Samsung
ncnn models from the device, then pulls `cmh.db` and `face_data` and
runs the match. Subsequent runs reuse the cached models.

The same command without an image launches an interactive Textual TUI:

```bash
samsung-face-trace
```

```
┌── samsung-face-trace v0.1.0 ─────────────────────────────────────┐
│  Match a photo  (m)                                              │
│  Query a person (q)                                              │
│  Setup          (s)                                              │
│  Quit           (esc)                                            │
│                                                                  │
│  device(s): R3CR40HNQ9N    |    models cached                    │
└──────────────────────────────────────────────────────────────────┘
```

Inside the TUI:

* Match screen — drag a photo from File Explorer onto the prompt or
  type a path; results show up in a scrollable Rich panel on the
  right (Stage B candidate clusters, Stage C GCN votes, the matched
  person's photo list, plus an interpretation paragraph).
* Query screen — type a person rid (e.g. `100002`) to see every
  photo currently registered to them.
* Setup screen — re-run the model extraction at any time, e.g. after
  switching to a different phone.

---

## How it works

```
                  query photo (.jpg)
                          │
                          ▼
   ┌──────── Quram IFAST + Samsung YUV→BGR decode ────────┐
   │  (falls back to OpenCV when libturbojpeg is missing) │
   └───────────────────────┬──────────────────────────────┘
                           │
                           ▼
            Samsung BoxRefine (RetinaFace ncnn)
                           │
                           ▼
            Samsung FaceLandmark (182pt → 13pt)
                           │
                           ▼
            FCFR affine align → 96×112 BGR
                           │
                           ▼
            MobileFace ncnn → 128-d float32 vector
                           │
                ┌──────────┴──────────┐
                │                     │
                ▼                     ▼
       Stage B               Stage C
       cosine rules        GCN graph (TFLite)
       per cmh.db rid       41-node mini-graph,
       0.70 / 0.65 / 0.99   majority vote @ 0.98
                │                     │
                └──────────┬──────────┘
                           ▼
                 Unified verdict
   ┌──────────────────────────────────────────────────────────┐
   │  MATCH_CONFIRMED       B + C agree on the same rid         │
   │  MATCHED_TO_PHOTO      B confirms, C silent                │
   │  MATCHED_TO_GROUP      C confirms, B below ratio           │
   │  POSSIBLE_MATCH        B passes the ratio rule only        │
   │  AMBIGUOUS             B and C point to different rids     │
   │  DELETED_PHOTO_TRACE   no live rid, orphan blocks match    │
   │  DELETED_PERSON_GROUP  deleted-photo virtual cluster       │
   │  NO_MATCH              no evidence                         │
   └──────────────────────────────────────────────────────────┘
```

`face_data` holds 128-d float32 vectors in fixed 512-byte slots; rows
in `cmh.db.faces` point at those slots and group them into person
clusters (`recommended_id`). A slot is treated as an *orphan* (deleted-photo
trace) only when none of `cmh.db.faces`, `cmh.db.key_faces`,
`cmh.db.contacts`, or `cmh.db.faces_backup` references it. Missing tables or
columns on older firmware are skipped automatically. Stage B walks each rid,
applies the cosine rule, and reports STRONG / CANDIDATE / NONE for that rid alone.
Stage C builds a 41-node mini-graph (query + 10 nearest face_data
blocks + their own top-3 neighbours) and runs the gallery's
`process_data` GCN to vote on the majority cluster. Stage 3 combines
the two stage results into the unified verdict above.

---

## Compatibility

Supported on **One UI 5.1 through One UI 7** (Android 13–15).

The firmware-format variations across the supported One UI versions
are absorbed automatically by `extract-models`:

| Variation                                   | One UI 5.1 / 6.0 | One UI 6.1 | One UI 7   |
| ------------------------------------------- | ---------------- | ---------- | ---------- |
| `.so` size                                  | 7,157,848 B      | 7,088,280 B| 6,907,968 B|
| ncnn `.param.bin` magic offset (BoxRefine)  | `0x36a130`       | `0x358140` | `0x335778` |
| ncnn `.param.bin` magic offset (Landmark)   | `0x51d424`       | `0x50b55c` | `0x4e8b84` |
| Underlying weights                          | identical across all four firmwares — verified byte-by-byte after the header is stripped |

So one set of reference weights covers every supported firmware
revision; only the on-disk wrapper format differs, and the extractor
unwraps it transparently. The MobileFace and clustering-GCN models
are byte-identical on all four firmwares.

---

## Commands

### `match`

```bash
samsung-face-trace match IMAGE [OPTIONS]
```

| Option              | Default                                | Description                                                  |
| ------------------- | -------------------------------------- | ------------------------------------------------------------ |
| `IMAGE` (positional)| —                                      | Query photo (JPEG recommended).                              |
| `--db`              | auto-pull                              | Path to `cmh.db`. If omitted (with `--face-data` also omitted), the tool pulls both from a connected rooted device. |
| `--face-data`       | auto-pull                              | Path to `face_data`. Pair with `--db` for offline mode.      |
| `--serial`          | auto                                   | adb device serial (when more than one device is connected).  |
| `--models-dir`      | auto                                   | `$SAMSUNG_FACE_TRACE_MODELS_DIR` → `~/.samsung-face-trace/models/` → `./samsung_models/`. Auto-extracted on first use if missing. |
| `--gcn-threshold`   | 0.98                                   | GCN same-cluster cutoff (PC-calibrated equivalent of 0.995 on-device). |
| `--json PATH`       | —                                      | Also write the full result as JSON.                          |

### `query`

```bash
samsung-face-trace query --person RID [OPTIONS]
```

| Option           | Default     | Description                                                  |
| ---------------- | ----------- | ------------------------------------------------------------ |
| `--person`, `-p` | —           | Person rid (`cmh.db.faces.recommended_id`).                  |
| `--db`           | auto-pull   | Path to `cmh.db`. If omitted, auto-pulled from connected device. |
| `--serial`       | auto        | adb device serial.                                           |
| `--json PATH`    | —           | Also write the photo list as JSON.                           |

### `extract-models`

```bash
samsung-face-trace extract-models [OPTIONS]
```

| Option           | Default                          | Description                                                 |
| ---------------- | -------------------------------- | ----------------------------------------------------------- |
| `--output`, `-o` | `~/.samsung-face-trace/models`   | Output directory; auto-discovered by `match` / `query` later. |
| `--serial`       | auto                             | adb device serial.                                          |

Requires a rooted device. Pulls four files from `/system/saiv/face/`
and `/system/lib64/`, then locates two `Face{BoxRefine,Landmark}`
ncnn blobs inside `libFace_Landmark_Engine.camera.samsung.so` by
scanning for the ncnn `.param.bin` magic `dd 85 76 00`. Offsets and
segment lengths are detected at runtime; any text header in front of
the weight stream is trimmed automatically. Calling `match` on a
fresh machine triggers `extract-models` once and caches the result.

### `shell`

```bash
samsung-face-trace        # or `samsung-face-trace shell`
```

Launches the interactive Textual TUI described in the **Quick start**.
Heavy ML libraries (TensorFlow, ncnn) load once per session, so a
chain of matches is noticeably faster than the same chain over
separate CLI invocations.

---

## Sample CLI output

```
+- Query -----------------------------+
| suspect.jpg  (474x576, 1 face)      |
+-------------------------------------+
  Load face_data + cmh.db          done  (0.01s)
  Extract query embedding          done  (0.46s)
  Stage 1: cosine rule matching    done  (0.00s)
  Stage 2: GCN verification        done  (3.60s)
  Stage 3: cross-validate          done  (0.00s)

Stage B (cosine rule) -- candidate clusters
+------------------------------------+
|    rid | photos |    cos | Stage B |
|--------+--------+--------+---------|
| 100002 |     47 | 0.9757 | CANDIDATE|
| 100001 |     51 | 0.8345 | none    |
+------------------------------------+

Stage C (GCN graph) -- top-10 neighbours of the query
+---------------------------------------------------+
|  # | block | rid    | cos    | GCN same | vote   |
|  1 | 100   | 100002 | 0.9757 | 0.9956   | * same |
|  ... (10 rows)                                    |
+---------------------------------------------------+
  GCN majority vote: rid=100002 (10/10 neighbours pass > 0.98)

Result: MATCH_CONFIRMED  rid=100002

Photos registered to rid=100002 -- total 47, showing 20
  ... (20 paths with capture timestamps)
  + 27 more -- use `query --person 100002` to list all

+- Interpretation ----------------------------------+
| Both the cosine rule check (Stage B) and the      |
| graph-based GCN inference (Stage C) point to the  |
| same registered person. ...                       |
+---------------------------------------------------+
```

---

## Setup details

### Install

```bash
git clone https://github.com/Chaeme22/samsung-face-trace.git
cd samsung-face-trace
pip install -e .
```

`pip install samsung-face-trace` works once the package is on PyPI; a
local editable install (`-e .`) is the easiest path until then.

### Where models live

Files written by `extract-models` (default location):

```
~/.samsung-face-trace/models/
├── MobileFace.param                            # 128-d embedding extractor
├── MobileFace.bin
├── model_gcn_128_1_10n.tflite                  # graph-clustering GCN
├── libFace_Landmark_Engine.camera.samsung.so   # source library
└── lib/
    ├── FaceBoxRefine.param.bin                 # carved from the .so
    ├── FaceBoxRefine.bin
    ├── FaceLandmark.param.bin
    └── FaceLandmark.bin
```

Override the location with `--output /custom/path` on extract, and
with `--models-dir /custom/path` (or `$SAMSUNG_FACE_TRACE_MODELS_DIR`)
on subsequent commands.

### Manual extraction (if `extract-models` fails)

```bash
adb shell su -c "cat /data/data/com.samsung.cmh/databases/cmh.db"     > cmh.db
adb shell su -c "cat /data/data/com.samsung.cmh/databases/cmh.db-wal" > cmh.db-wal
adb shell su -c "cat /data/data/com.samsung.cmh/databases/cmh.db-shm" > cmh.db-shm
adb shell su -c "cat /data/data/com.samsung.faceservice/face/face_data" > face_data
```

Pull the `-wal` / `-shm` sidecars next to `cmh.db`: the gallery runs
SQLite in WAL mode, so the most recent face/person rows often live in
the write-ahead log and are missing from a bare `cmh.db` copy. The
auto-pull grabs all three automatically. The `face_data` path falls
back to `/data/data/com.samsung.cmh/files/face_data` on older
firmware; the auto-pull tries both.

### Optional: libjpeg-turbo

The Samsung gallery decodes JPEGs through Quram's IFAST DCT. For
bit-exact agreement with on-device vectors, install libjpeg-turbo:

* Debian / Ubuntu: `sudo apt install libturbojpeg0`
* macOS: `brew install jpeg-turbo`
* Windows: download the official build from
  <https://libjpeg-turbo.org/Documentation/OfficialBinaries>

`SAMSUNG_FACE_TRACE_TURBOJPEG=/path/to/turbojpeg.dll` overrides the
auto-discovery. When the library is missing, the matcher falls back
to OpenCV's decoder; the cosine drift versus the on-device pipeline
is around `1e-3`, fine for identification but not for bit-exact
reproduction.

---

## Repository layout

```
samsung-face-trace/
├── pyproject.toml
├── README.md
├── samsung_face_trace/
│   ├── cli.py                  # Typer entry point (default = TUI)
│   ├── tui.py                  # interactive Textual TUI
│   ├── core/
│   │   ├── face_data.py        # 512-byte block parser
│   │   ├── cmh_db.py           # read-only SQLite helpers
│   │   ├── embedding.py        # PipelineConfig + path resolution
│   │   └── adb.py              # rooted-pull automation
│   ├── commands/
│   │   ├── extract.py          # ncnn-magic scan + header strip
│   │   ├── match.py            # Stage B + Stage C + verdict
│   │   └── query.py            # photo list for a person rid
│   ├── reporting/
│   │   ├── spinner.py          # animated face panel
│   │   └── tables.py           # Rich tables + JSON export
│   └── backends/               # vendored Samsung-equivalent pipeline
│       ├── quram_decoder.py    # JPEG IDCT + affine warpers (Numba)
│       ├── face_match.py       # ncnn detector / landmark / MobileFace
│       ├── cluster_match.py    # Stage B cosine rules
│       ├── gcn_cluster.py      # Stage C GCN tflite
│       └── bc_unified.py       # B + C composition, virtual clusters
├── tests/                      # pytest suite (51 tests)
└── examples/
    └── demo/                   # smoke-test fixtures
```

---

## Publication & Award

This tool is the official reference implementation accompanying our research paper published in **Forensic Science International: Digital Investigation (SCIE)** and presented at **DFRWS APAC 2026**, where it received the **Best Paper Award**.

* **Title:** *Erased Photos, Surviving Faces: On-device AI Residue as a New Class of Digital Evidence in Samsung Gallery*
* **Authors:** ChaeMin Park, JuHwan Park, and Dohyun Kim
* **Journal:** *Forensic Science International: Digital Investigation* (Elsevier, 2026) — [DOI: 10.1016/j.fsidi.2026.302183](https://doi.org/10.1016/j.fsidi.2026.302183)
* **Conference:** DFRWS APAC 2026 (Singapore) — 🏆 **Best Paper Award**

<p align="center">
  <img src="DFRWS%20APAC%202026%20BEST%20PAPER%20AWARD.png" alt="DFRWS APAC 2026 Best Paper Award Certificate" width="480" />
  <br />
  <em>Best Paper Award Certificate at DFRWS APAC 2026</em>
</p>

### Reproducibility
Running `samsung-face-trace match` against the snapshots released with the paper reproduces every match decision reported in the experimental section. The release tag [`v0.1.0`](https://github.com/Chaeme22/samsung-face-trace/releases/tag/v0.1.0) is the permanent citation anchor.

### Citation
If you use `samsung-face-trace` or refer to our findings in your research, please cite:

```bibtex
@article{park2026erased,
  title     = {Erased Photos, Surviving Faces: On-device AI Residue as a New Class of Digital Evidence in Samsung Gallery},
  author    = {Park, ChaeMin and Park, JuHwan and Kim, Dohyun},
  journal   = {Forensic Science International: Digital Investigation},
  year      = {2026},
  doi       = {10.1016/j.fsidi.2026.302183},
  publisher = {Elsevier}
}
```
## License

MIT — see `LICENSE`. Note: the Samsung ncnn models extracted by
`extract-models` remain Samsung Electronics' intellectual property
and are **not** redistributed with this repository.
