import { MAX_UPLOAD_BYTES } from "../audioConfig.js";
import { encodeWav, WAV_HEADER_BYTES } from "./wav.js";

/** Release the microphone and the audio graph for a recording. */
export async function releaseRecording(recording) {
  recording.processor?.disconnect();
  recording.source?.disconnect();
  recording.stream.getTracks().forEach((track) => track.stop());

  if (recording.context && recording.context.state !== "closed") {
    await recording.context.close();
  }
}

/** Connect the microphone to a PCM capture node. */
export function connectRecording(recording) {
  recording.context = new AudioContext();
  recording.source = recording.context.createMediaStreamSource(
    recording.stream,
  );

  // Capture PCM directly to avoid browser-specific encoded recording formats.
  recording.processor = recording.context.createScriptProcessor(4096, 1, 1);
  recording.processor.onaudioprocess = (event) => {
    const samples = new Float32Array(event.inputBuffer.getChannelData(0));
    recording.chunks.push(samples);
    recording.length += samples.length;
  };

  recording.source.connect(recording.processor);
  recording.processor.connect(recording.context.destination);
}

/** Encode the captured mono samples without exceeding the upload limit. */
export function recordingToWav(recording) {
  if (!recording.length) throw new Error("The recording contains no audio.");
  if (WAV_HEADER_BYTES + recording.length * 2 > MAX_UPLOAD_BYTES) {
    throw new Error("The recording exceeds 100 MB.");
  }

  const samples = new Float32Array(recording.length);
  let offset = 0;
  for (const chunk of recording.chunks) {
    samples.set(chunk, offset);
    offset += chunk.length;
  }

  return encodeWav({
    length: samples.length,
    numberOfChannels: 1,
    sampleRate: recording.context.sampleRate,
    getChannelData: () => samples,
  });
}
