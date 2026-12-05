import { InferenceSession } from "onnxruntime-node";
interface BaseOnnxModelParams {
    queueDepth?: number;
}
/**
 * Wraps an async-mutex Semaphore with optional bounded queue depth.
 * When queueDepth is set, callers can check isQueueFull() before acquiring
 * to shed load instead of queuing unboundedly.
 */
export declare class BoundedSemaphore {
    private readonly _semaphore;
    private readonly _maxQueueDepth;
    private _pending;
    constructor(permits: number, maxQueueDepth?: number);
    isQueueFull(): boolean;
    acquire(): Promise<void>;
    release(): void;
}
/**
 * Wraps an onnxruntime InferenceSession loaded from a local file path.
 * Lazily creates a single session per instance, guarded by a semaphore
 * because onnxruntime sessions are not safe to run concurrently.
 */
export declare class BaseOnnxModel<TInput = any, TOutput = any> {
    private readonly modelPath;
    private _session;
    private _semaphore;
    private _queueDepth?;
    private _initializing;
    constructor(modelPath: string, params?: BaseOnnxModelParams);
    getSession(): Promise<BaseOnnxModelSession<TInput, TOutput>>;
    getSessionSemaphore(): BoundedSemaphore;
    /**
     * Release the underlying session if one was created. Safe to call before
     * `getSession()` was ever invoked — never triggers initialization.
     */
    releaseSession(): Promise<void>;
    private _initializeSession;
}
export declare class BaseOnnxModelSession<TInput = any, TOutput = any> {
    private readonly session;
    private _released;
    constructor(session: InferenceSession);
    get released(): boolean;
    run(input: TInput): Promise<TOutput>;
    release(): Promise<void>;
}
export {};
//# sourceMappingURL=base.d.ts.map