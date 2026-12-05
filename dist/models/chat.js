/**
 * Collapse consecutive messages that share the same role into one.
 * - Joins folded content with a single space and trims it.
 * - Drops messages that end up empty after folding.
 */
export function foldContext(context) {
    if (context.length === 0) {
        return [];
    }
    const folded = [];
    for (const message of context) {
        const lastMessage = folded[folded.length - 1];
        if (lastMessage && lastMessage.role === message.role) {
            lastMessage.content = [lastMessage.content, message.content]
                .filter(Boolean)
                .join(" ")
                .trim();
        }
        else {
            folded.push({ ...message });
        }
    }
    return folded.filter((message) => message.content.trim() !== "");
}
//# sourceMappingURL=chat.js.map