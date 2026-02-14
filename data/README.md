# Data Directory

Raw and processed datasets are not committed to this repository.

Suggested layout:

```text
data/
├── raw/
│   ├── bot_iot/
│   └── abide/
├── interim/
└── processed/
```

Use `qhae init-folders` to create the standard local folders.

## Bot-IoT

Place Bot-IoT CSV files in `data/raw/bot_iot/`. Update notebook paths or script arguments to point to the local CSV file names.

## ABIDE

Place ABIDE phenotypic and time-series files in `data/raw/abide/`. Do not publish restricted data or private subject-level information.
