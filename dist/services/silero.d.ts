export interface SileroParams {
    /** Absolute path to a Silero VAD v5 ONNX `model.onnx`. */
    modelPath: string;
}
export declare class Silero {
    private readonly model;
    private context;
    private state;
    constructor(params: SileroParams);
    destroy(): Promise<void>;
    process(audioFrame: Int16Array, sr?: number): Promise<number>;
}
export default Silero;
//# sourceMappingURL=silero.d.ts.map