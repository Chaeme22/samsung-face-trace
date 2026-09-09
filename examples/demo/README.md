# Demo dataset

This folder is intentionally **empty** in the public repository.

A demo dataset cannot be redistributed here because:

1. The celebrity face images used in the paper are sourced from the
   [Celebrity Faces Dataset](https://www.kaggle.com/datasets/vishesh1412/celebrity-face-image-dataset)
   on Kaggle, which has its own redistribution restrictions.
2. The `face_data` and `cmh.db` snapshots come from a specific Samsung
   device and include extracted face embeddings; even though embeddings
   are not raw images, anonymity guarantees become uncertain when paired
   with the source photos.

## How to construct a demo dataset

You can reproduce the demo locally with any rooted Samsung Galaxy device.

### Step 1 — Stage the photos

Download the celebrity dataset above and pick a small subset, e.g.:

```
demo_photos/
├── angelina/   01.jpg ... 05.jpg
├── brad/       01.jpg ... 05.jpg
└── denzel/     01.jpg ... 05.jpg
```

Copy them to the device:

```bash
adb push demo_photos /sdcard/DCIM/Demo
adb shell am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE \
    -d file:///sdcard/DCIM/Demo
```

### Step 2 — Wait for face recognition

The on-device pipeline runs only when the device is charging, the screen
has been off for 30 minutes, and the battery is above 95%. Easiest path:
plug the phone in overnight.

### Step 3 — Pull the artifacts

```bash
adb shell su -c "cat /data/data/com.samsung.cmh/databases/cmh.db" \
    > examples/demo/cmh.db
adb shell su -c "cat /data/data/com.samsung.cmh/files/face_data" \
    > examples/demo/face_data
```

### Step 4 — Run a smoke test

```bash
samsung-face-trace match demo_photos/angelina/01.jpg \
    --db        examples/demo/cmh.db \
    --face-data examples/demo/face_data \
    --models-dir ./samsung_models
```

Expected: a `STRONG_CONFIRM` against the rid that the on-device gallery
assigned to Angelina Jolie.

## Paper reproducibility dataset

For the *exact* snapshots used in the paper's tables, see the companion
data deposit (DOI placeholder — to be updated on publication). That
deposit ships:

* `face_data` and `cmh.db` from each of the six test devices,
* the photo subset used as queries,
* one ready-to-run `samsung-face-trace match` command line per row in
  Table 4.
