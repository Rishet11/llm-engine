#include "llm/chat.h"

#include <ctime>

namespace llm {

ChatFormat detect_chat_format(const std::string& t) {
    if (t.find("<|im_start|>") != std::string::npos) return ChatFormat::ChatML;
    if (t.find("<|start_header_id|>") != std::string::npos) return ChatFormat::Llama3;
    return ChatFormat::None;
}

namespace {

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\n' || s[a] == '\t' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

}  // namespace

std::string apply_chat_template(ChatFormat fmt, const std::vector<ChatMessage>& msgs, bool add_gen, const std::string& tmpl) {
    std::string out;
    if (fmt == ChatFormat::ChatML) {
        size_t first = 0;
        if (!msgs.empty() && msgs[0].role == "system") {
            out += "<|im_start|>system\n" + msgs[0].content + "<|im_end|>\n";
            first = 1;
        } else if (tmpl.find("You are Qwen, created by Alibaba Cloud") != std::string::npos) {
            out += "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n";
        }
        for (size_t i = first; i < msgs.size(); ++i) out += "<|im_start|>" + msgs[i].role + "\n" + msgs[i].content + "<|im_end|>\n";
        if (add_gen) out += "<|im_start|>assistant\n";
        return out;
    }
    if (fmt == ChatFormat::Llama3) {
        char date[32];
        const std::time_t now = std::time(nullptr);
        std::strftime(date, sizeof date, "%d %b %Y", std::localtime(&now));
        std::string system;
        size_t first = 0;
        if (!msgs.empty() && msgs[0].role == "system") {
            system = trim(msgs[0].content);
            first = 1;
        }
        out += "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: ";
        out += date;
        out += "\n\n" + system + "<|eot_id|>";
        for (size_t i = first; i < msgs.size(); ++i) {
            out += "<|start_header_id|>" + msgs[i].role + "<|end_header_id|>\n\n" + trim(msgs[i].content) + "<|eot_id|>";
        }
        if (add_gen) out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return out;
    }
    // Unknown template: plain concatenation of the message contents.
    for (const auto& m : msgs) out += m.content + "\n";
    return out;
}

}  // namespace llm
