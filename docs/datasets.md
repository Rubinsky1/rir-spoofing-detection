# Other paired recordings

Use `model prepare` for the VOiCES devkit. For a collection where each real recording already has a corresponding spoof, put one pair on each line of a UTF-8 CSV.

```csv
split,source,speaker,room,mic,real_file,spoofed_file
train,line-a,s1,office,desk,real/a.wav,spoofs/a.wav
train,line-b,s2,office,desk,real/b.wav,spoofs/b.wav
test,line-c,s3,studio,laptop,real/c.wav,spoofs/c.wav
```

The rows above illustrate the format. Replace the paths with your WAV or FLAC files. Relative paths start beside the CSV. Use a stable speaker ID across rooms and recordings. Give every variant of one utterance the same `source` ID. The importer requires source, speaker, room and microphone IDs. If a device identifier is unavailable, document what the microphone label actually represents.

```bash
uv run --no-sync python -m model import-pairs recordings/pairs.csv --output-dir .temp/paired
uv run --no-sync python -m model audit .temp/paired
```

The default import requires both splits. Both import modes reject repeated audio with identical decoded samples, channel count and sample rate. WAV files are copied and FLAC files are decoded to 24-bit WAV. Leave room for the uncompressed copies. Preprocessing mixes channels and resamples on read. You are responsible for the labels, alignment and provenance of each pair. The existing background augmentation expects matched mono VOiCES recordings at 16 kHz and the devkit's room and microphone labels.

## Evaluate a collection without training

For physical recordings with digitally convolved partners, use the same CSV and set every `split` to `test`. With `--test-only` you can leave `room` and `mic` out when unknown. Keep `speaker` and `source`, even when you only have one pair.

For clean originals with digitally added reverb, use these column names instead. They switch the reports to a clean vs convolved diagnostic.

```csv
split,source,speaker,clean_file,convolved_file,dataset,sample_id,rir_id
test,s1-02-08,s1,clean/08.flac,wet/08.wav,collection,example08,hall3
```

```bash
uv run --no-sync python -m model import-pairs recordings/external.csv --test-only --output-dir .temp/external
uv run --no-sync python -m model audit .temp/external
uv run --no-sync python -m analysis evaluate .temp/external
```

The last three columns are optional provenance for test-only pairs. Use a separate directory for each comparison. The `real` and `spoofed` folders keep the existing file layout. Check `comparison` in `test_metadata.csv` for the meaning of each pair. A test-only set has no training split. Its audit counts groups and missing identifiers. It cannot verify overlap with an existing checkpoint.

See [which collections fit](dataset-notes.md) for a ten-pair example you can run without preparing a CSV.

## Reading the audit

For training, run `model audit` on a dataset with the columns above and pair IDs. It checks filenames and speaker separation using the same rules as training. At least two training speakers are needed. Roughly one fifth of them are reserved for validation.

- Compare pair counts with unique sources. Four background variants can represent a single utterance.
- Shared rooms and room/microphone positions are reported. This limits conclusions about new environments. A position label alone cannot identify physical hardware.
- The report describes the selected dataset. Training history for a separate checkpoint can still be unknown.

Keep personal recordings, devkit files and generated datasets out of Git.
