/**
 * Client-side Web Audio encoder converting browser microphone recordings into
 * universal 16 kHz mono PCM16 WAV files before upload.
 *
 * WHY: Chrome/Edge record `audio/webm;codecs=opus` while Safari records `audio/mp4`.
 * Resampling to 16 kHz mono PCM16 WAV in the browser eliminates codec mismatches,
 * slashes upload payload size, and matches Whisper/ArTST's native 16 kHz input.
 */

const TARGET_SAMPLE_RATE = 16000;

function writeAsciiString(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i += 1) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

export function encodeMonoPcm16Wav(samples: Float32Array, sampleRate: number): Blob {
  const numSamples = samples.length;
  const dataByteLength = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataByteLength);
  const view = new DataView(buffer);

  // Standard 44-byte RIFF/WAVE header (PCM format = 1, mono = 1, 16-bit).
  writeAsciiString(view, 0, "RIFF");
  view.setUint32(4, 36 + dataByteLength, true);
  writeAsciiString(view, 8, "WAVE");
  writeAsciiString(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM subchunk size
  view.setUint16(20, 1, true); // audioFormat = PCM
  view.setUint16(22, 1, true); // numChannels = 1
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byteRate = sampleRate * channels * bytesPerSample
  view.setUint16(32, 2, true); // blockAlign
  view.setUint16(34, 16, true); // bitsPerSample
  writeAsciiString(view, 36, "data");
  view.setUint32(40, dataByteLength, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function mixToMono(audioBuffer: AudioBuffer): Float32Array {
  const { numberOfChannels, length } = audioBuffer;
  if (numberOfChannels === 1) {
    return audioBuffer.getChannelData(0);
  }
  const mono = new Float32Array(length);
  for (let ch = 0; ch < numberOfChannels; ch += 1) {
    const channelData = audioBuffer.getChannelData(ch);
    for (let i = 0; i < length; i += 1) {
      mono[i] += channelData[i] / numberOfChannels;
    }
  }
  return mono;
}

export async function blobToWav16kFile(
  blob: Blob,
  filename = "recording.wav"
): Promise<File> {
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;

  if (!AudioCtx || typeof OfflineAudioContext === "undefined") {
    return new File([blob], "recording.webm", { type: blob.type || "audio/webm" });
  }

  const audioCtx = new AudioCtx();
  try {
    const arrayBuffer = await blob.arrayBuffer();
    const decoded = await audioCtx.decodeAudioData(arrayBuffer);
    const frameCount = Math.max(1, Math.ceil(decoded.duration * TARGET_SAMPLE_RATE));
    const offline = new OfflineAudioContext(1, frameCount, TARGET_SAMPLE_RATE);

    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start(0);

    const rendered = await offline.startRendering();
    const monoSamples = mixToMono(rendered);
    const wavBlob = encodeMonoPcm16Wav(monoSamples, TARGET_SAMPLE_RATE);
    return new File([wavBlob], filename, { type: "audio/wav" });
  } catch {
    // Graceful fallback: upload raw browser container; backend librosa/ffmpeg decodes it.
    const ext = blob.type.includes("mp4") ? "m4a" : blob.type.includes("ogg") ? "ogg" : "webm";
    return new File([blob], `recording.${ext}`, { type: blob.type || "audio/webm" });
  } finally {
    await audioCtx.close().catch(() => {});
  }
}
