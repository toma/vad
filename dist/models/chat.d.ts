export type ChatRole = "user" | "assistant" | "system";
/**
 * A single message in a conversation.
 * @property role - The role of the message sender (user, assistant, or system)
 * @property content - The text content of the message
 */
export interface ChatMessage {
    role: ChatRole;
    content: string;
}
/**
 * Collapse consecutive messages that share the same role into one.
 * - Joins folded content with a single space and trims it.
 * - Drops messages that end up empty after folding.
 */
export declare function foldContext(context: ChatMessage[]): ChatMessage[];
//# sourceMappingURL=chat.d.ts.map