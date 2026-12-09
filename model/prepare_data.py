
import os
import glob
import soundfile as sf
from scipy.signal import fftconvolve
import numpy as np
import pandas as pd
from pathlib import Path


# We use 16000 Hz samples
#all data we will be using for real recordings and RIRs we use to make spoofed recordings
SAMPLE_RATE = 16000
ROOT_DIR = Path(__file__).resolve().parent.parent
VOICES_DIR = ROOT_DIR / "VOiCES_devkit"
OUTPUT_DIR = ROOT_DIR / "dataset_voices"


# Extract the rirs by taking the transient and reverb tail of the voices dataset RIRs
RIR_START = 1.00
RIR_END = 1.30



#audio loading
def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    #sample rate has to be 16000 hz
    if sr != SAMPLE_RATE:
        raise ValueError(f"Sample rate must be 16000 Hz")
    return audio

#load rirs from voices devkit
def load_rir(room, mic):
    pattern = (
        f"{VOICES_DIR}/distant-16k/room-response/"
        f"{room}/impulse/*-mc{mic:02d}-*.wav"
    )


    matches = glob.glob(pattern)

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one RIR for {room}, mic {mic}; "
            f"found {len(matches)}"
        )

    rir_recording = load_audio(matches[0])

    #obtain the relevant part of the rirs, otherwise we might hear claps
    start = int(RIR_START * SAMPLE_RATE)
    end = int(RIR_END * SAMPLE_RATE)
    rir = rir_recording[start:end].copy()

    #make it so the rir signal oscilates nicely with the middle being zero (might have to remove)
    rir -= np.mean(rir)

    #normalize RIR energy 
    rir /= np.sqrt(np.sum(rir**2)) + 1e-8

    return rir


#make 
def match_length(audio, target_length):

    if len(audio) > target_length:
        return audio[:target_length]
    if len(audio) < target_length:
        return np.pad(audio,(0, target_length - len(audio)))
    return audio


def create_spoofed(source, rir, target_length, real_audio):
    #create the spoof recording by convolving dry speech with RIRs
    spoofed = fftconvolve(source, rir, mode="full")

    #cut off so we have nice same length examples
    spoofed = match_length(spoofed, target_length)

    #Make it so root mean square (RMS) of both spoofed and real are the same to prevent model to focus on RMS to find if recording is spoofed
    real_rms = np.sqrt(np.mean(real_audio ** 2))
    spoofed_rms = np.sqrt(np.mean(spoofed ** 2))


    spoofed *= real_rms / spoofed_rms

    #scale audio loudness so model doesnt look at volume (we might have to transfer it to model)
    peak = max(np.max(np.abs(real_audio)),np.max(np.abs(spoofed)))

    #peak sound should not be >= 1.0
    #otherwise scale it
    if peak > 0.99:
        scale = 0.99 / peak
        real_audio = real_audio * scale
        spoofed = spoofed * scale

    return real_audio, spoofed


#load metadata and validate we want to remove distractor
#and other irrelevant data

print("loading VOiCES index files")

for index in ("train_index.csv", "test_index.csv"):
    index_path = VOICES_DIR / "references" / index
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Missing {index_path}. Extract the complete VOiCES devkit into {ROOT_DIR}."
        )

train_df = pd.read_csv(
    f"{VOICES_DIR}/references/train_index.csv"
)

test_df = pd.read_csv(
    f"{VOICES_DIR}/references/test_index.csv"
)

# only use recordings without distractor noise
train_df = train_df[
    train_df["distractor"] == "none"
].copy()

test_df = test_df[
    test_df["distractor"] == "none"
].copy()

print(f"train recordings: {len(train_df)}")
print(f"testt recordings: {len(test_df)}")


print("loadin VOiCES impulse responses.")

rirs = {}

for room in ["rm1", "rm2", "rm3", "rm4"]:
    for mic in [1, 5]:
        rirs[(room, mic)] = load_rir(room, mic)

        print(
            f"Loaded {room}, mic {mic}: "
            f"{len(rirs[(room, mic)]) / SAMPLE_RATE:.2f}s"
        )


for split in ["train", "test"]:
    for label in ["real", "spoofed"]:
        os.makedirs(f"{OUTPUT_DIR}/{split}/{label}",exist_ok=True)


#generate data set with real recordings and spoofed recording and match them to speaker and utterance
def prepare_split(df, split):
    df = df.sample(frac=1,).reset_index(drop=True)

    metadata = []

    real_dir = f"{OUTPUT_DIR}/{split}/real"
    spoof_dir = f"{OUTPUT_DIR}/{split}/spoofed"

    print(f"Preparing {split}: {len(df)} pairs")

    for i, row in df.iterrows():
        #grab dry speech
        speech_path = os.path.join(VOICES_DIR,row["source"])
        #grab speech in room
        speech_room_path = os.path.join(VOICES_DIR,row["filename"])

        source = load_audio(speech_path)
        real = load_audio(speech_room_path)

        #real recording defines the pair duration.
        target_length = len(real)

        # The speech and speech+room recording should have same utterance + length
        if abs(len(source) - target_length) > SAMPLE_RATE * 0.1:
            print(f"Warning: duration does not match for "f"{row['source']}")

        rir = rirs[(row["room"], int(row["mic"]))]

        real, spoofed = create_spoofed(source,rir,target_length,real)

        real_name = f"real_{i:05d}.wav"
        spoof_name = f"spoof_{i:05d}.wav"

        sf.write(os.path.join(real_dir, real_name),real,SAMPLE_RATE)

        sf.write(os.path.join(spoof_dir, spoof_name),spoofed,SAMPLE_RATE)

        metadata.append({
            "pair_id": i,
            "real_file": real_name,
            "spoofed_file": spoof_name,
            "source": row["source"],
            "speaker": row["speaker"],
            "room": row["room"],
            "mic": row["mic"],
            "degrees": row["degrees"],
            "real_duration": target_length / SAMPLE_RATE,
            "real_rms": float(np.sqrt(np.mean(real ** 2))),
            "spoofed_rms": float(np.sqrt(np.mean(spoofed ** 2)))
        })

        if (i + 1) % 100 == 0:
            print(f"{split}: {i + 1}/{len(df)} pairs")

    pd.DataFrame(metadata).to_csv(f"{OUTPUT_DIR}/{split}_metadata.csv",index=False)

    print(f"prep done {split}: "f"{len(metadata)} real + {len(metadata)} spoofed")


prepare_split(train_df, "train")
prepare_split(test_df, "test")
print(f"DONE: dataset saved to: {OUTPUT_DIR}")
