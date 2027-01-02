"""Every port that bun-engine uses unless you name another one, in one place. A new server takes a free number here; nothing else in the repository
writes a standard port as a number (tests/checks/ports_check.py looks). All of them are on 127.0.0.1 unless Q4_HOST says otherwise."""
ENGINE = 8080  # one model: start muse | qwen | rusting | bantam | cluster | ternary | fpga, "serve" and its gate, cluster --rusting
EMBED = 8081   # embeddings; also the second server of "dual"
SPEAK = 8082   # text to speech
VOICE = 8083   # the page to talk with the model
DUPLEX = 8084  # duplex: OpenAI's Realtime protocol over the voice's ear, model and voice; on 127.0.0.1 only
DIET = 8088    # the server that shortens chats in front of an engine
WEB = 8090     # the web page
AHEAD = 8091   # rusting ahead, the server that reads ahead in front of an engine
DOOR = 8092    # the front door: holds requests while the engine behind it starts
THOUGHTS = 8093  # notices thinking that goes in circles, in front of an engine
RERANK = 8094  # the small model that orders found passages (rerank.py), on this PC only
VOICE_LAN = 8443  # the same for the phone, over https (start voice --lan)
FREELLM = 8095  # freellm: the proxy to free models of providers on the internet; on 127.0.0.1 only
SHARE = 8100   # this PC's card for the pool of another PC
EMBED_BGE = 8096  # the further embedding models, each beside the usual one (start embed-bge-m3, ...; scripts/tools/embed_models.py)
EMBED_GEMMA = 8097
EMBED_GEMMA2 = 8098
EMBED_QWEN4B = 8099
EMBED_QWEN8B = 8101
EMBED_COLBERT = 8102
POOL = 8000    # the pool: several models behind one address
KVSTORE = 50070  # "cluster --rusting --kv-store": chats put aside, kept on the card of one more PC; on 127.0.0.1 of the PCs on the way, through SSH
HARNESS = 46330  # harness: CPM-o Desktop, the second web interface (its own default)
WORKER = 50052  # one model on two PCs (and WORKER+1, +2 for "cluster --rusting --helper"): the worker (llama.cpp's RPC, RustingStrata's rpc-worker), reached through SSH or a trusted LAN

ALL = {"engine": ENGINE, "embed": EMBED, "speak": SPEAK, "voice": VOICE, "voice_lan": VOICE_LAN, "duplex": DUPLEX,
       "diet": DIET, "web": WEB, "ahead": AHEAD, "door": DOOR, "thoughts": THOUGHTS, "share": SHARE, "pool": POOL, "worker": WORKER, "kvstore": KVSTORE,
       "harness": HARNESS, "rerank": RERANK, "freellm": FREELLM,
       "embed_bge": EMBED_BGE, "embed_gemma": EMBED_GEMMA, "embed_gemma2": EMBED_GEMMA2, "embed_qwen4b": EMBED_QWEN4B, "embed_qwen8b": EMBED_QWEN8B,
       "embed_colbert": EMBED_COLBERT}
assert len(set(ALL.values())) == len(ALL), "two servers with the same standard port"
