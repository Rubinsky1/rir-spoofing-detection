# Other paired recordings

Use `model prepare` for the VOiCES devkit. For a collection where each real recording already has a corresponding spoof, put one pair on each line of a UTF-8 CSV.

```csv
split,source,speaker,room,mic,real_file,spoofed_file
train,line-a,s1,office,desk,real/a.wav,spoofs/a.wav
train,line-b,s2,office,desk,real/b.wav,spoofs/b.wav
test,line-c,s3,studio,laptop,real/c.wav,spoofs/c.wav
```

The rows above illustrate the format. Replace the paths with your WAVs. Relative paths start beside the CSV. Use a stable speaker ID across rooms and recordings. Give every variant of one utterance the same `source` ID. The importer requires source, speaker, room and microphone IDs. If a device identifier is unavailable, document what the microphone label actually represents.

```bash
uv run --no-sync python -m model import-pairs recordings/pairs.csv --output-dir .temp/paired
uv run --no-sync python -m model audit .temp/paired
```

The importer checks headers, requires both splits and rejects repeated byte-identical WAVs. It copies the recordings into a fresh directory, so allow space for a second copy. Preprocessing mixes channels and resamples on read. You are responsible for the labels, alignment and provenance of each pair. The existing background augmentation expects matched mono VOiCES recordings at 16 kHz and the devkit's room and microphone labels.

## Reading the audit

Run `model audit` on any prepared dataset with the columns above and pair IDs. It checks filenames and speaker separation using the same rules as training. At least two training speakers are needed. Roughly one fifth of them are reserved for validation.

- Compare pair counts with unique sources. Four background variants can represent a single utterance.
- Shared rooms and room/microphone positions are reported. This limits conclusions about new environments. A position label alone cannot identify physical hardware.
- The report describes the selected dataset. Training history for a separate checkpoint can still be unknown.

Keep personal recordings, devkit files and generated datasets out of Git.
