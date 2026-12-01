// Thin, single-context wrapper around the b9460 libllama C API.
#pragma once

#include "llama.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rtp {

struct ModelConfig {
    std::string path;
    std::string lora_path;
    std::string backend_dir = "F:/llamacpp";
    int n_gpu_layers = 99;
    int n_ctx = 2048;
    int n_threads = 0;       // 0 -> llama default
    bool flash_attn = true;
};

struct TokenRec {
    int32_t pos = 0;
    llama_token id = 0;
    std::string piece;
    std::string source;   // "sampled" | "injected"
};

class Model;

class Session {
public:
    Session(Model & model, llama_context * ctx, llama_sampler * smpl);
    ~Session();
    Session(const Session &) = delete;
    Session & operator=(const Session &) = delete;

    // Decode IDs starting at the current n_pos.  If logits_last, only the last
    // position is requested as an output.  On success n_pos advances.
    bool decode(const std::vector<llama_token> & ids, bool logits_last, std::string & err);

    // Reset the KV cache and n_pos to 0 (same context object).
    void clear_kv(bool clear_data = true);

    llama_token sample(std::string & err);
    void accept(llama_token id);

    const float * logits_last() const;
    std::vector<float> copy_logits_last() const;
    int n_vocab() const;
    int n_pos() const { return n_pos_; }
    int n_ctx() const;
    llama_context * ctx() { return ctx_; }
    bool memory_invariant(std::string & err) const;

private:
    Model & model_;
    llama_context * ctx_;
    llama_sampler * smpl_;
    int n_pos_ = 0;
};

class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model &) = delete;
    Model & operator=(const Model &) = delete;

    bool load(const ModelConfig & cfg, std::string & err);
    bool make_session(int n_ctx, std::unique_ptr<Session> & out, std::string & err);

    llama_model * raw() { return model_; }
    const llama_model * raw() const { return model_; }
    const llama_vocab * vocab() const { return vocab_; }
    int n_vocab() const;
    int n_ctx_train() const;
    const std::string & path() const { return path_; }
    const std::string & backend_dir() const { return backend_dir_; }

    bool sample_config(float temperature, float top_p, uint32_t sampler_seed,
                       std::unique_ptr<Session> & out, std::string & err, int n_ctx);

private:
    llama_model * model_ = nullptr;
    llama_adapter_lora * adapter_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    std::string path_;
    std::string backend_dir_;
    bool backend_loaded_ = false;
};

// Text helpers.
std::vector<llama_token> tokenize_text(const llama_vocab * vocab, const std::string & text,
                                       bool add_special, bool parse_special, std::string & err);
std::string token_piece(const llama_vocab * vocab, llama_token id, std::string & err);
std::string apply_chat_template(const Model & model, const std::string & system,
                                const std::string & user, bool add_assistant, std::string & err);

} // namespace rtp
