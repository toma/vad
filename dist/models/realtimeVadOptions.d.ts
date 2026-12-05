import type { AudioFormatType } from "./audio.js";
export interface RealtimeVADOptions {
    format: AudioFormatType;
    frameDurationMs: number;
    inputs: RealtimeVADOptionsInput[];
}
export interface RealtimeVADParams {
    /** Absolute path to a Silero VAD v5 ONNX `model.onnx`. */
    modelPath: string;
    format?: AudioFormatType;
    frameDurationMs?: number;
    verbose?: boolean;
    inputs?: Partial<RealtimeVADOptionsInput>[];
}
export interface RealtimeVADOptionsInput {
    label: string;
    positiveSpeechThreshold: number;
    negativeSpeechThreshold: number;
    lookbackFrames: number;
}
export declare const defaultRealtimeVADInput: RealtimeVADOptionsInput;
export declare const defaultRealtimeVADOptions: RealtimeVADOptions;
//# sourceMappingURL=realtimeVadOptions.d.ts.map