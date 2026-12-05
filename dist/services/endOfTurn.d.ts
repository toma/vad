import type { VADEndOfTurnInputType, VADEndOfTurnOutputType } from "../models/vad.js";
export interface EndOfTurnDetectorParams {
    /** Absolute path to the LiveKit turn-detector ONNX model. */
    modelPath: string;
    /**
     * Absolute path to the tokenizer. Either a directory containing
     * `tokenizer.json` / `tokenizer_config.json` or a HuggingFace repo id.
     */
    tokenizerPath: string;
    /**
     * Maximum number of requests that can be queued behind the inference
     * semaphore before new requests are shed (returning a neutral 0.5).
     */
    queueDepth?: number;
}
/**
 * End-of-turn detector backed by the LiveKit turn-detector ONNX model.
 *
 * Given a short chat transcript, returns the probability that the user has
 * finished their conversational turn.
 */
export declare class EndOfTurnDetector {
    private readonly model;
    private readonly tokenizerPath;
    private tokenizerPromise;
    constructor(params: EndOfTurnDetectorParams);
    private getTokenizer;
    detect(input: VADEndOfTurnInputType, signal?: AbortSignal): Promise<VADEndOfTurnOutputType>;
    destroy(): Promise<void>;
}
export default EndOfTurnDetector;
//# sourceMappingURL=endOfTurn.d.ts.map