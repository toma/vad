import { Semaphore } from "async-mutex";
import { InferenceSession } from "onnxruntime-node";
/**
 * Wraps an async-mutex Semaphore with optional bounded queue depth.
 * When queueDepth is set, callers can check isQueueFull() before acquiring
 * to shed load instead of queuing unboundedly.
 */
export class BoundedSemaphore {
    _semaphore;
    _maxQueueDepth;
    _pending = 0;
    constructor(permits, maxQueueDepth) {
        this._semaphore = new Semaphore(permits);
        this._maxQueueDepth = maxQueueDepth ?? null;
    }
    isQueueFull() {
        return this._maxQueueDepth !== null && this._pending >= this._maxQueueDepth;
    }
    async acquire() {
        this._pending++;
        try {
            await this._semaphore.acquire();
        }
        finally {
            this._pending--;
        }
    }
    release() {
        this._semaphore.release();
    }
}
/**
 * Wraps an onnxruntime InferenceSession loaded from a local file path.
 * Lazily creates a single session per instance, guarded by a semaphore
 * because onnxruntime sessions are not safe to run concurrently.
 */
export class BaseOnnxModel {
    modelPath;
    _session;
    _semaphore;
    _queueDepth;
    _initializing;
    constructor(modelPath, params) {
        this.modelPath = modelPath;
        this._session = null;
        this._semaphore = null;
        this._queueDepth = params?.queueDepth;
        this._initializing = null;
    }
    async getSession() {
        if (this._session && !this._session.released) {
            return this._session;
        }
        if (this._initializing) {
            return await this._initializing;
        }
        this._initializing = this._initializeSession();
        try {
            this._session = await this._initializing;
            return this._session;
        }
        finally {
            this._initializing = null;
        }
    }
    getSessionSemaphore() {
        if (!this._semaphore) {
            this._semaphore = new BoundedSemaphore(1, this._queueDepth);
        }
        return this._semaphore;
    }
    /**
     * Release the underlying session if one was created. Safe to call before
     * `getSession()` was ever invoked — never triggers initialization.
     */
    async releaseSession() {
        if (this._session && !this._session.released) {
            await this._session.release();
        }
        this._session = null;
    }
    async _initializeSession() {
        try {
            const session = await InferenceSession.create(this.modelPath, {
                graphOptimizationLevel: "all",
                enableCpuMemArena: false,
                enableMemPattern: false,
                executionMode: "sequential",
            });
            return new BaseOnnxModelSession(session);
        }
        catch (error) {
            console.error(`Failed to initialize model ${this.modelPath}:`, error);
            throw error;
        }
    }
}
export class BaseOnnxModelSession {
    session;
    _released;
    constructor(session) {
        this.session = session;
        this._released = false;
    }
    get released() {
        return this._released;
    }
    run(input) {
        if (this.released) {
            throw new Error("Session has been released");
        }
        return this.session.run(input);
    }
    async release() {
        if (this.released) {
            return;
        }
        try {
            await this.session.release();
        }
        catch (error) {
            console.error("Error releasing session:", error);
        }
        finally {
            this._released = true;
        }
    }
}
//# sourceMappingURL=base.js.map