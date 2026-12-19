# Choosing a second dataset

For the main experiment, look for the **same utterance** captured in a physical room and digitally convolved with a corresponding room impulse response (RIR). A public dataset's use of the word “spoof” can refer to a different operation.

## Quick check with LibriRIR-100

Run these commands from the repository root in an environment that already runs the detector. The first command needs internet access and a new output directory.

```bash
uv run --no-sync python -m model sample-libririr --limit 10 --output-dir .temp/libri
uv run --no-sync python -m model audit .temp/libri
uv run --no-sync python -m analysis evaluate .temp/libri --csv .temp/libri-scores.csv
```

The sampler requests 1-25 pairs from the [Hugging Face viewer](https://huggingface.co/docs/dataset-viewer/rows). The default is the first ten rows of the upstream validation split. Use `--offset 10` and a fresh directory to try the next ten. Save `test_metadata.csv` with the results because viewer rows can change. If the viewer is unavailable, the [CSV importer](datasets.md) also accepts local files.

[Mandip Goswami's LibriRIR-100](https://huggingface.co/datasets/mandipgoswami/LibriRIR-100) pairs clean LibriSpeech audio with digital reverberation from [RIR-Mega](https://arxiv.org/abs/2510.18917). Check the dataset card and license before reusing the audio. The sampler reads `audio_clean` and `audio_reverb`, joins speaker, chapter and utterance IDs to identify the source, and preserves the sample and RIR IDs. The local `test` label only means “evaluate here.”

Count how often the convolved file scores higher. A pair can be ordered correctly even when both files fall on the same side of the threshold. Neither side supplies the corresponding physical room recording. A small ordered sample cannot establish accuracy on new rooms or microphones. Check for shared LibriSpeech sources before calling any comparison independent.

## What else could we use?

- **Closest extension.** [BUT ReverbDB](https://speech.fit.vut.cz/software/but-speech-fit-reverb-database) has retransmitted LibriSpeech and measured RIRs. Start with one room and microphone. Find the original utterance, match the loudspeaker and microphone positions to the measurement, then convolve the original. Check timing, gain and background conditions before importing the matched pair. The full retransmitted speech archive is large, around 117 GB.
- **Other clean vs convolved checks.** [EARS-Reverb](https://github.com/sp-uhh/ears_benchmark) and [Treble10-Speech](https://huggingface.co/datasets/treble-technologies/Treble10-Speech) can support the same diagnostic with the corresponding originals. Check the utterance identifiers and any extra noise or processing first.
- **Physical recordings.** [DAPS](https://zenodo.org/records/4660670), [Libri-adhoc40](https://github.com/ISmallFish/Libri-adhoc40) and [LibriAdapt](https://github.com/akhilmathurs/libriadapt) can help measure false alarms on selected unmodified speech. Use single-file prediction for those recordings. The studio reference alone does not supply a digital spoof.
- **Other attack definitions.** [ReMASC](https://github.com/YuanGongND/ReMASC) and [ASVspoof 2021 PA](https://zenodo.org/records/4834716) study physical replay. [ReplayDF](https://huggingface.co/datasets/mueller91/ReplayDF) also includes synthetic voices. Reusing these labels directly would change the question.
- **Different corpora.** The [REVERB Challenge](https://reverb2014.audiolabs-erlangen.de/data.html) has simulated and real recordings from different sources. Labelling one corpus per class gives a detector other clues about the answer.

Keep [VOiCES](https://iqtlabs.github.io/voices/Lab41-SRI-VOiCES_README/) as the reference experiment. Never combine physical recordings from one corpus with digital examples from another as if the files formed matched pairs.
