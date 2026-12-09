import { WAV_HEADER_BYTES } from "../../audioConfig";

/** Encode channel data as a mono, signed 16-bit PCM WAV file. */
export function encodeWav(audio) {
  const { length, numberOfChannels, sampleRate } = audio;
  const buffer = new ArrayBuffer(WAV_HEADER_BYTES + length * 2);
  const view = new DataView(buffer);

  // WAV chunk identifiers are four ASCII bytes.
  const writeString = (offset, value) => {
    for (let i = 0; i < value.length; i++)
      view.setUint8(offset + i, value.charCodeAt(i));
  };

  // The format and data headers occupy the first 44 bytes.
  writeString(0, "RIFF");
  view.setUint32(4, buffer.byteLength - 8, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, length * 2, true);

  const channels = Array.from({ length: numberOfChannels }, (_, i) =>
    audio.getChannelData(i),
  );
  // Average channels before converting floating point PCM to signed integers.
  for (let i = 0; i < length; i++) {
    const sample = Math.max(
      -1,
      Math.min(
        1,
        channels.reduce((sum, channel) => sum + channel[i], 0) /
          numberOfChannels,
      ),
    );
    view.setInt16(
      WAV_HEADER_BYTES + i * 2,
      sample < 0 ? sample * 0x8000 : sample * 0x7fff,
      true,
    );
  }

  return new Blob([buffer], { type: "audio/wav" });
}
