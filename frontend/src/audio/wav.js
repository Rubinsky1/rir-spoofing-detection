export const WAV_HEADER_BYTES = 44;

/**
 * The microphone supplies one channel in chunks. Write each sample once, in order.
 * @param {Float32Array[]} chunks
 * @param {number} sampleRate
 * @returns {Blob} Mono 16-bit PCM WAV.
 */
export function encodeWav(chunks, sampleRate) {
  const length = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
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

  // Signed 16-bit PCM spans -32768 to 32767. WAV stores the low byte first.
  let offset = WAV_HEADER_BYTES;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i++) {
      const sample = Math.max(-1, Math.min(1, chunk[i]));
      const scale = sample < 0 ? 32768 : 32767;
      view.setInt16(offset, sample * scale, true);
      offset += 2;
    }
  }

  return new Blob([buffer], { type: "audio/wav" });
}
