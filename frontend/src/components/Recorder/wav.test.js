import assert from 'node:assert/strict';
import { test } from 'node:test';
import { encodeWav } from './wav.js';

test('encodes stereo audio as clamped mono PCM WAV', async () => {
  const channels = [new Float32Array([-1, 0.5, 2]), new Float32Array([-1, -0.5, 2])];
  const wav = encodeWav({
    length: 3,
    numberOfChannels: 2,
    sampleRate: 16000,
    getChannelData: (index) => channels[index],
  });
  const buffer = await wav.arrayBuffer();
  const view = new DataView(buffer);
  assert.equal(wav.type, 'audio/wav');
  assert.equal(Buffer.from(buffer, 0, 4).toString(), 'RIFF');
  assert.equal(Buffer.from(buffer, 8, 4).toString(), 'WAVE');
  assert.equal(view.getUint32(4, true), 42);
  assert.equal(view.getUint16(22, true), 1);
  assert.equal(view.getUint32(24, true), 16000);
  assert.equal(view.getUint16(34, true), 16);
  assert.equal(view.getUint32(40, true), 6);
  assert.deepEqual([0, 1, 2].map((i) => view.getInt16(44 + i * 2, true)), [-32768, 0, 32767]);
});
