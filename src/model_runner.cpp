#include "model_runner.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace rtp {

namespace {

bool decode_ids(llama_context * ctx, const std::vector<llama_token> & ids, int pos0,
                bool logits_last, std::string & err) {
    if (ids.empty()) {
        err = "decode of empty token list";
        return false;
    }
    if (ids.size() > (size_t) INT32_MAX) {
        err = "token batch too large";
        return false;
    }
    llama_batch batch = llama_batch_init((int32_t) ids.size(), 0, 1);
    for (size_t i = 0; i < ids.size(); ++i) {
        batch.token[i] = ids[i];
        batch.pos[i] = (llama_pos) (pos0 + (int) i);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (logits_last && i + 1 == ids.size()) ? 1 : 0;
    }
    batch.n_tokens = (int32_t) ids.size();
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        err = "llama_decode returned " + std::to_string(rc);
        return false;
    }
    return true;
}

} // namespace

Model::~Model() {
    if (model_ != nullptr) {
        llama_model_free(model_);
        model_ = nullptr;
        vocab_ = nullptr;
    }
}

bool Model::load(const ModelConfig & cfg, std::string & err) {
    path_ = cfg.path;
    backend_dir_ = cfg.backend_dir;
    if (!backend_loaded_) {
        if (!backend_dir_.empty()) {
            ggml_backend_load_all_from_path(backend_dir_.c_str());
        } else {
            ggml_backend_load_all();
        }
        backend_loaded_ = true;
    }
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cfg.n_gpu_layers;
    model_ = llama_model_load_from_file(cfg.path.c_str(), mp);
    if (model_ == nullptr) {
        err = "llama_model_load_from_file failed: " + cfg.path;
        return false;
    }
    if (!cfg.lora_path.empty()) {
        adapter_ = llama_adapter_lora_init(model_, cfg.lora_path.c_str());
        if (adapter_ == nullptr) {
            err = "llama_adapter_lora_init failed: " + cfg.lora_path;
            return false;
        }
    }
    vocab_ = llama_model_get_vocab(model_);
    if (vocab_ == nullptr) {
        err = "llama_model_get_vocab returned null";
        return false;
    }
    return true;
}

int Model::n_vocab() const {
    return vocab_ ? llama_vocab_n_tokens(vocab_) : 0;
}

int Model::n_ctx_train() const {
    return model_ ? llama_model_n_ctx_train(model_) : 0;
}

bool Model::make_session(int n_ctx, std::unique_ptr<Session> & out, std::string & err) {
    return sample_config(0.0f, 0.95f, LLAMA_DEFAULT_SEED, out, err, n_ctx);
}

bool Model::sample_config(float temperature, float top_p, uint32_t sampler_seed,
                          std::unique_ptr<Session> & out, std::string & err, int n_ctx) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = (uint32_t) std::max(1, n_ctx);
    cp.n_ubatch = (uint32_t) std::max(1, std::min(n_ctx, 512));
    cp.no_perf = true;
    // Keep flash attention on auto; explicit enable/disable is not needed for
    // correctness of the intervention path.
    llama_context * ctx = llama_init_from_model(model_, cp);
    if (ctx == nullptr) {
        err = "llama_init_from_model failed";
        return false;
    }
    if (adapter_ != nullptr) {
        float scale = 1.0f;
        if (llama_set_adapters_lora(ctx, &adapter_, 1, &scale) != 0) {
            llama_free(ctx);
            err = "could not attach LoRA adapter to context";
            return false;
        }
    }
    auto chain_params = llama_sampler_chain_default_params();
    chain_params.no_perf = true;
    llama_sampler * smpl = llama_sampler_chain_init(chain_params);
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(sampler_seed));
    }
    out.reset(new Session(*this, ctx, smpl));
    return true;
}

Session::Session(Model & model, llama_context * ctx, llama_sampler * smpl)
    : model_(model), ctx_(ctx), smpl_(smpl) {}

Session::~Session() {
    if (smpl_ != nullptr) {
        llama_sampler_free(smpl_);
        smpl_ = nullptr;
    }
    if (ctx_ != nullptr) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
}

bool Session::decode(const std::vector<llama_token> & ids, bool logits_last, std::string & err) {
    if (!decode_ids(ctx_, ids, n_pos_, logits_last, err)) {
        return false;
    }
    n_pos_ += (int) ids.size();
    return true;
}

void Session::clear_kv(bool clear_data) {
    llama_memory_clear(llama_get_memory(ctx_), clear_data);
    n_pos_ = 0;
}

llama_token Session::sample(std::string & err) {
    if (n_pos_ == 0) {
        err = "sample without any decoded tokens";
        return LLAMA_TOKEN_NULL;
    }
    return llama_sampler_sample(smpl_, ctx_, -1);
}

void Session::accept(llama_token id) {
    llama_sampler_accept(smpl_, id);
}

const float * Session::logits_last() const {
    return llama_get_logits_ith(ctx_, -1);
}

std::vector<float> Session::copy_logits_last() const {
    const float * p = logits_last();
    if (p == nullptr) {
        return {};
    }
    return std::vector<float>(p, p + model_.n_vocab());
}

int Session::n_vocab() const { return model_.n_vocab(); }
int Session::n_ctx() const { return (int) llama_n_ctx(ctx_); }

bool Session::memory_invariant(std::string & err) const {
    llama_memory_t mem = llama_get_memory(ctx_);
    if (n_pos_ == 0) {
        if (llama_memory_seq_pos_max(mem, 0) != -1) {
            err = "empty cache has non -1 pos_max";
            return false;
        }
        return true;
    }
    const llama_pos pmin = llama_memory_seq_pos_min(mem, 0);
    const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
    // Hybrid memory reports the intersection of attention and recurrent ranges.
    if (pmin < 0 || pmin > pmax) {
        err = "seq pos_min=" + std::to_string(pmin) + " outside live memory range";
        return false;
    }
    if (pmax != n_pos_ - 1) {
        err = "seq pos_max=" + std::to_string(pmax) + " expected " + std::to_string(n_pos_ - 1);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Text helpers.  The local b9460 build returns -(required) when the supplied
// buffer is too small (including a zero-size count query), so both call sites
// normalise negative returns to a required count.
// ---------------------------------------------------------------------------
std::vector<llama_token> tokenize_text(const llama_vocab * vocab, const std::string & text,
                                       bool add_special, bool parse_special, std::string & err) {
    int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0,
                           add_special, parse_special);
    if (n < 0) {
        n = -n;
    }
    if (n == 0) {
        return {};
    }
    std::vector<llama_token> ids((size_t) n);
    const int rc = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), n,
                                  add_special, parse_special);
    if (rc < 0) {
        err = "llama_tokenize failed (rc=" + std::to_string(rc) + ")";
        return {};
    }
    ids.resize((size_t) rc);
    return ids;
}

std::string token_piece(const llama_vocab * vocab, llama_token id, std::string & err) {
    std::vector<char> buf(256);
    int n = llama_token_to_piece(vocab, id, buf.data(), (int) buf.size(), 0, true);
    if (n < 0) {
        buf.resize((size_t) (-n) + 8);
        n = llama_token_to_piece(vocab, id, buf.data(), (int) buf.size(), 0, true);
    }
    if (n < 0) {
        err = "llama_token_to_piece failed";
        return {};
    }
    return std::string(buf.data(), (size_t) n);
}

std::string apply_chat_template(const Model & model, const std::string & system,
                                const std::string & user, bool add_assistant, std::string & err) {
    const char * tmpl = llama_model_chat_template(model.raw(), nullptr);
    if (tmpl == nullptr) {
        // Qwen/ChatML fallback.
        std::string out;
        if (!system.empty()) out += "<|im_start|>system\n" + system + "<|im_end|>\n";
        out += "<|im_start|>user\n" + user + "<|im_end|>\n";
        if (add_assistant) out += "<|im_start|>assistant\n";
        return out;
    }
    llama_chat_message msgs[2];
    size_t n_msg = 0;
    if (!system.empty()) {
        msgs[n_msg].role = "system";
        msgs[n_msg].content = system.c_str();
        ++n_msg;
    }
    msgs[n_msg].role = "user";
    msgs[n_msg].content = user.c_str();
    ++n_msg;
    int n = llama_chat_apply_template(tmpl, msgs, n_msg, add_assistant, nullptr, 0);
    if (n < 0) {
        err = "llama_chat_apply_template size query failed";
        return {};
    }
    std::vector<char> buf((size_t) n + 1);
    const int rc = llama_chat_apply_template(tmpl, msgs, n_msg, add_assistant, buf.data(), n);
    if (rc < 0) {
        err = "llama_chat_apply_template failed";
        return {};
    }
    return std::string(buf.data(), (size_t) rc);
}

} // namespace rtp
