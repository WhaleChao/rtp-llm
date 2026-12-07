package(default_visibility = ["//:__subpackages__"])

py_library(
    name = "store_lib",
    srcs = [
        "__init__.py",
        "store.py",
    ],
    visibility = ["//visibility:public"],
)

py_library(
    name = "ckpt_store",
    srcs = ["ckpt_store.py"],
    visibility = ["//visibility:public"],
    deps = [":store_lib"],
)

py_library(
    name = "ckpt_cache",
    srcs = ["ckpt_reader.py"],
    visibility = ["//visibility:public"],
    deps = [
        ":ckpt_store",
        "//rtp_llm:safetensors",
        "//rtp_llm:torch",
    ],
)

py_library(
    name = "resident_weights",
    srcs = [
        "cpu.py",
        "mover.py",
        "vmm.py",
        "weights.py",
    ],
    deps = [
        ":store_lib",
        "//rtp_llm:torch",
    ],
)
