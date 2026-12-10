// Chat prompt formatting. Instead of embedding a Jinja interpreter this recognises the two
// template families shipped with the supported models by their marker tokens and renders them
// the way the models' own templates do (without tool calling).
#pragma once

#include <string>
#include <vector>

namespace llm {

struct ChatMessage {
    std::string role;     // "system" | "user" | "assistant"
    std::string content;
};

enum class ChatFormat { None, ChatML, Llama3 };

// Detects the family from GGUF's tokenizer.chat_template text (ChatML: <|im_start|>, Llama-3: <|start_header_id|>).
ChatFormat detect_chat_format(const std::string& chat_template);

// Renders the conversation. The result does not contain a BOS (tokenizing with add_special adds
// it when the model wants one). When `add_generation_prompt` is true the assistant header is
// appended so the model continues with its answer.
std::string apply_chat_template(ChatFormat fmt, const std::vector<ChatMessage>& messages, bool add_generation_prompt,
                                const std::string& chat_template = std::string());

}  // namespace llm
