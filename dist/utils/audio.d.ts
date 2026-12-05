export type TypedArray = Uint8Array | Int16Array | Float32Array;
/** Reinterpret a Node Buffer as a typed array of the given bit depth. */
export declare function toTypedArray(buffer: Buffer, bits: 8, endianness?: "LE" | "BE"): Uint8Array;
export declare function toTypedArray(buffer: Buffer, bits: 16, endianness?: "LE" | "BE"): Int16Array;
export declare function toTypedArray(buffer: Buffer, bits: 32, endianness?: "LE" | "BE"): Float32Array;
/** mu-law (G.711) codec. Encodes/decodes between 16-bit PCM and 8-bit mu-law. */
export declare class Mulaw {
    private static readonly SIGN_BIT;
    private static readonly QUANT_MASK;
    private static readonly SEG_SHIFT;
    private static readonly SEG_MASK;
    private static readonly BIAS;
    /** Encode 16-bit PCM to 8-bit mu-law. Does NOT resample. */
    static encode(samples: Int16Array, dither?: boolean): Uint8Array;
    /** Decode 8-bit mu-law to 16-bit PCM. Does NOT resample. */
    static decode(samples: Uint8Array): Int16Array;
    private static linearToMulaw;
    private static mulawToLinear;
    private static valSeg;
}
/**
 * Upsample an Int16Array from inputSampleRate to outputSampleRate via linear interpolation.
 */
export declare function upsamplePCM(samples: Int16Array, inputSampleRate: number, outputSampleRate: number): Int16Array;
//# sourceMappingURL=audio.d.ts.map