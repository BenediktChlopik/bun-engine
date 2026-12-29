# Chat template for Qwen4 that does not feed loops back

`qwen4-chat-template.loopguard-v2.jinja` is clothespin's [loop guard v2.1.0](https://github.com/clothespin/qwen4-35b-a3b-looping-fix), taken unchanged on 29 December 2026
(SHA-256 `2cbc433d133fd18176309e22a93cba8f975fc3498a35c24f8c1455d3f6a448f8`). It is Qwen's template with a rule added: thinking that went in circles is not shown to the model again.
Apache-2.0, see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

`start qwen --llama` and `cluster` use the file. RustingStrata has the same rule built in ([patch 52](../../RUSTING_PATCHES.md)).
[What it does and what it costs](../../docs/long-chats.md#thinking-that-looped-is-not-shown-again).
