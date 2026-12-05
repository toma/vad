import type { VADOutputType } from "../models/vad.js";
import { type RealtimeVADParams } from "../models/realtimeVadOptions.js";
interface LabelSpeech {
    label: string;
    isSpeaking: boolean;
    originTimestamp: number;
}
export declare class RealtimeVAD {
    private readonly silero;
    private readonly options;
    private readonly samplePayloads;
    private readonly probabilities;
    private inputLabelToOptions;
    private inputLabelToSpeech;
    private destroyed;
    constructor(options: RealtimeVADParams);
    private get frameSampleCount();
    push(buffer: Buffer, originTimestamp: number): void;
    run(): Promise<LabelSpeech[]>;
    onMessage(buffer: Buffer): Promise<VADOutputType | undefined>;
    destroy(): Promise<void>;
    /** Clamp options into valid ranges, logging any corrections. */
    private validateOptions;
    /** Smooth a raw probability toward 0/1 within a label's threshold band. */
    private applyQuadraticEasing;
    private process;
    /** Drain buffered samples into as many full-size frames as are available. */
    private getLatestFrames;
    /**
     * Decide speech vs silence over a window of eased probabilities.
     * Returns null when the window is dominated by ambiguous frames.
     */
    private getSpeechOrSilence;
    private reduceSamples;
}
export {};
//# sourceMappingURL=realtime.d.ts.map