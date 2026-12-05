# vad

Tell a pause from the end of a turn. `RealtimeVAD` takes raw audio and reports whether someone is speaking. `EndOfTurnDetector` takes a transcript and estimates whether the speaker has finished their thought. Use either on its own: the first needs no transcript and the second never sees the audio. Neither records sound or transcribes speech.

## Install

Install from GitHub with **Bun** or **npm** (choose one):

```sh
bun add github:toma/vad
```

```sh
npm install github:toma/vad
```

Import as `@toma.com/vad`. The Git package ships JavaScript and TypeScript declarations, not model weights. Use Bun 1.3+ or Node on a platform supported by [ONNX Runtime for Node](https://onnxruntime.ai/docs/get-started/with-javascript/node.html); the quickstart below was tested with Bun and Node 22 on macOS arm64.

## First result: detect silence

Download the [Silero speech model](https://huggingface.co/onnx-community/silero-vad) once. This URL pins the file used in the example. You don't need the turn detector or a microphone.

```sh
curl -fL -o silero_vad.onnx https://huggingface.co/onnx-community/silero-vad/resolve/e71cae966052b992a7eca6b17738916ce0eca4ec/onnx/model.onnx
```

Save this as `first-frame.mjs` beside the model, then run `bun first-frame.mjs` or `node first-frame.mjs` from that directory:

```js
import { Buffer } from "node:buffer";
import { resolve } from "node:path";
import { RealtimeVAD } from "@toma.com/vad";

const vad = new RealtimeVAD({
  modelPath: resolve("silero_vad.onnx"),
  format: "pcm_16000",
  frameDurationMs: 32,
});

try {
  const silence = Buffer.alloc(1024); // 512 mono PCM16 samples = 32 ms at 16 kHz
  let batch;
  for (let i = 0; i < 8; i++) batch = await vad.onMessage(silence);
  const { label, isSpeaking } = batch.outputs[0];
  console.log(label, isSpeaking); // default false
} finally {
  await vad.destroy();
}
```

For live audio, replace the zero-filled buffer with successive chunks from **one** stream. Pass raw, sample-aligned 16 kHz mono PCM16 little-endian (`pcm_16000`) or 8 kHz mono G.711 µ-law (`mulaw_8000`, the default). Don't send a WAV header, encoded file, or base64 text. Await each call in order and use a separate detector per speaker or stream. `onMessage` returns `undefined` until a full frame is buffered; that means **not enough audio yet**, not “silence.”

## When a pause isn't a turn

Someone saying “I can do Thursday … after lunch” may stop making sound without being done. Use the audio detector to find a pause. If you have a transcript and a compatible model you're licensed to run, `EndOfTurnDetector` can score the words before you decide to reply.

```js
import { EndOfTurnDetector } from "@toma.com/vad";

// Supply a compatible local ONNX model and its matching tokenizer directory.
export async function scoreTurn(modelPath, tokenizerPath) {
  const detector = new EndOfTurnDetector({ modelPath, tokenizerPath, queueDepth: 3 });
  try {
    const { endOfTurnProbability } = await detector.detect({
      context: [
        { role: "assistant", content: "Which day works for you?" },
        { role: "user", content: "I can do Thursday" },
      ],
    });
    return endOfTurnProbability;
  } finally {
    await detector.destroy();
  }
}
```

A score near `1` favors a completed turn; a score near `0` favors waiting. `0.5` is also the fallback for a full queue, an observed cancellation, or an inference error. Don't treat it as proof the person stopped. In a service, reuse the detector and call `destroy()` on shutdown. A local tokenizer directory (`tokenizer.json` and `tokenizer_config.json`) avoids fetching a tokenizer by repository ID.

## API at a glance

| API | What to expect |
| --- | --- |
| `RealtimeVAD.onMessage(buffer)` | Ingest and process. A completed batch contains `start` and `end` wall-clock timestamps, `latency` in milliseconds, and one `{ label, isSpeaking }` per threshold profile. |
| `RealtimeVAD.push(buffer, timestamp)` / `await run()` | Supply your own origin timestamp and drain complete frames separately. `run()` returns an empty array if no frame is ready. |
| `new RealtimeVAD({ inputs, … })` | Evaluate several named threshold profiles on the **same** audio. The default profile is `default`: positive `0.5`, negative `0.2`, lookback `5` frames. The default frame duration is `80` ms; the example uses `32` ms to match Silero's 512-sample window at 16 kHz. |
| `Silero.process(samples)` | Lower-level speech probability for an `Int16Array`. Use 512 samples at 16 kHz rather than passing a long recording as one frame. |
| `EndOfTurnDetector.detect({ context }, signal?)` | Scores recent user/assistant messages and returns `{ endOfTurnProbability }`. Supply your own transcription and turn-taking policy. |
| `await detector.destroy()` | Release native model resources. Model sessions load lazily, on first inference. |

## Develop

```sh
bun install --frozen-lockfile
bun run typecheck
bun run lint
bun test
bun run build
```

The unit suite uses model doubles and doesn't need weights. To exercise the native runtime with a real model, use **First result** above. `dist/` is committed so Git installs don't run a compiler; rebuild it when changing `src/`.

## Provenance and licenses

Toma's original VAD service and embeddable library date to June 2026. Maintainers: [Anthony Krivonos](https://github.com/anthonykrivonos) and [Ray Huang](https://github.com/ray-cj-huang). The maintainers wrote the original implementation; AI tooling later assisted with refactoring, tests and documentation.

- **Library code:** [MIT](./LICENSE). No model weights or recordings are included.
- **Speech model:** [Silero VAD](https://github.com/snakers4/silero-vad), [MIT](https://huggingface.co/onnx-community/silero-vad/blob/e71cae966052b992a7eca6b17738916ce0eca4ec/LICENSE). The model is loaded from the path you supply.
- **Turn model:** The adapter was written for [LiveKit's turn detector](https://huggingface.co/livekit/turn-detector). Its [model license](https://huggingface.co/livekit/turn-detector/blob/fba34c38ad5d30a63ebb83a9e6bf271cf4c91d67/LICENSE) permits those weights only with LiveKit Agents, not standalone or with other frameworks. This library's MIT license doesn't change those terms. The Silero quickstart does not use LiveKit weights.
