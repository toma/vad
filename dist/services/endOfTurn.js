import { AutoTokenizer } from "@huggingface/transformers";
import _ from "lodash";
import { Tensor } from "onnxruntime-node";
import { foldContext } from "../models/chat.js";
import { softmax } from "../utils/math.js";
import { BaseOnnxModel } from "../utils/models/base.js";
const PUNCS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~';
const MAX_MESSAGES = 4;
const EOT_TOKEN = "<|im_end|>";
const EOT_ABORTED_DEFAULT = {
    endOfTurnProbability: 0.5,
};
class EotTokenizer {
    tokenizer;
    constructor(tokenizer) {
        this.tokenizer = tokenizer;
    }
    static async load(tokenizerPath) {
        const tokenizer = await AutoTokenizer.from_pretrained(tokenizerPath);
        return new EotTokenizer(tokenizer);
    }
    get eotToken() {
        return EOT_TOKEN;
    }
    get eotIndex() {
        return this.encode(EOT_TOKEN)[0];
    }
    encode(text) {
        return this.tokenizer.encode(text);
    }
    decode(tokens) {
        return this.tokenizer.decode(tokens);
    }
    formatContext(context) {
        const folded = foldContext(context).filter((msg) => ["user", "assistant"].includes(msg.role));
        const lastMessage = _.last(folded);
        if (!lastMessage || lastMessage.role === "assistant") {
            folded.push({ role: "user", content: "" });
        }
        const reduced = folded.slice(-MAX_MESSAGES);
        const normalized = reduced.map((msg) => ({
            role: msg.role,
            content: this.normalize(msg.content),
        }));
        const templateContext = this.tokenizer.apply_chat_template(normalized, {
            add_generation_prompt: true,
            tokenize: false,
        });
        const lastEotIndex = templateContext.lastIndexOf(EOT_TOKEN);
        return lastEotIndex >= 0
            ? templateContext.slice(0, lastEotIndex)
            : templateContext;
    }
    normalize(text) {
        const stripped = text
            .split("")
            .filter((char) => !PUNCS.includes(char))
            .join("");
        return stripped.toLowerCase().split(" ").join(" ");
    }
}
/**
 * End-of-turn detector backed by the LiveKit turn-detector ONNX model.
 *
 * Given a short chat transcript, returns the probability that the user has
 * finished their conversational turn.
 */
export class EndOfTurnDetector {
    model;
    tokenizerPath;
    tokenizerPromise = null;
    constructor(params) {
        this.model = new BaseOnnxModel(params.modelPath, {
            queueDepth: params.queueDepth,
        });
        this.tokenizerPath = params.tokenizerPath;
    }
    getTokenizer() {
        if (!this.tokenizerPromise) {
            this.tokenizerPromise = EotTokenizer.load(this.tokenizerPath);
        }
        return this.tokenizerPromise;
    }
    async detect(input, signal) {
        let inputTensor;
        let outputTensor;
        let acquired = false;
        try {
            const semaphore = this.model.getSessionSemaphore();
            // Shed load instead of queuing unboundedly when the model is saturated.
            if (semaphore.isQueueFull()) {
                return EOT_ABORTED_DEFAULT;
            }
            await semaphore.acquire();
            acquired = true;
            if (signal?.aborted) {
                return EOT_ABORTED_DEFAULT;
            }
            const session = await this.model.getSession();
            const tokenizer = await this.getTokenizer();
            const context = tokenizer.formatContext(input.context);
            const tokens = tokenizer.encode(context);
            if (!tokens || tokens.length === 0) {
                throw new Error("Invalid tokens generated from context");
            }
            inputTensor = new Tensor("int64", tokens, [1, tokens.length]);
            if (signal?.aborted) {
                return EOT_ABORTED_DEFAULT;
            }
            ({ logits: outputTensor } = await session.run({ input_ids: inputTensor }));
            if (!outputTensor || !outputTensor.dims || outputTensor.dims.length < 2) {
                throw new Error("Invalid output tensor shape from model");
            }
            const shape = outputTensor.dims;
            const vocabSize = shape[shape.length - 1];
            const logitsData = outputTensor.data;
            if (!logitsData || logitsData.length === 0) {
                throw new Error("Invalid logits data from model");
            }
            const lastTokenIndex = shape[1] - 1;
            const lastTokenLogitsStart = lastTokenIndex * vocabSize;
            if (lastTokenLogitsStart < 0 ||
                lastTokenLogitsStart + vocabSize > logitsData.length) {
                throw new Error("Invalid logits array bounds");
            }
            const lastTokenLogits = logitsData.slice(lastTokenLogitsStart, lastTokenLogitsStart + vocabSize);
            const probs = softmax(lastTokenLogits);
            if (tokenizer.eotIndex < 0 || tokenizer.eotIndex >= probs.length) {
                throw new Error("Invalid EOT index");
            }
            return { endOfTurnProbability: probs[tokenizer.eotIndex] };
        }
        catch (error) {
            console.error("Error in EndOfTurnDetector.detect:", error);
            return EOT_ABORTED_DEFAULT;
        }
        finally {
            try {
                inputTensor?.dispose();
            }
            catch (disposeError) {
                console.error("Error disposing input tensor:", disposeError);
            }
            try {
                outputTensor?.dispose();
            }
            catch (disposeError) {
                console.error("Error disposing output tensor:", disposeError);
            }
            if (acquired) {
                try {
                    this.model.getSessionSemaphore().release();
                }
                catch (releaseError) {
                    console.error("Error releasing semaphore:", releaseError);
                }
            }
        }
    }
    async destroy() {
        await this.model.releaseSession();
    }
}
export default EndOfTurnDetector;
//# sourceMappingURL=endOfTurn.js.map