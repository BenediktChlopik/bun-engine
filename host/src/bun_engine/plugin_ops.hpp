// Which ops and tensors of llama.cpp's graph belong to the plugin, and in which mode it runs (ggml_bun_engine.cpp has the overview).
#pragma once

#include <string>
#include <vector>

#include "ggml.h"

namespace bun_engine::plugin {

std::string env(const char* name, const char* dflt = "");

const std::vector<int>& ffn_layers();  // layers of the dense mode
const std::vector<int>& kq_layers();   // layers of the second and third mode
bool dense_mode();                     // BUN_ENGINE_FFN_LAYERS
bool kq_mode();                        // BUN_ENGINE_LAYERS; neither: PTQ1_0 mode
bool miss_mode();                      // ... with BUN_ENGINE_MISSES=1
bool weights_on_boards();              // llama.cpp hands us the weights while it loads the model

enum class Role { None, Up, Gate, Down };

bool is_view_op(ggml_op op);
Role weight_role(const ggml_tensor* w, int* il = nullptr);  // of a weight tensor
Role op_role(const ggml_tensor* op, int* il = nullptr);     // of a matmul with one of them
bool is_glue(const ggml_tensor* op);                        // the ops between gate / up and down, part of the fused FFN

}  // namespace bun_engine::plugin
