package(default_visibility = ["//:__subpackages__"])

cc_binary(
    name = "_ckpt_rdma.so",
    srcs = ["_ckpt_rdma.c"],
    copts = select({
        "//:using_rdma": [
            "-O2",
            "-Wall",
            "-Werror",
            "-DCKPT_CACHE_USE_IBVERBS=1",
        ],
        "//conditions:default": [
            "-O2",
            "-Wall",
            "-Werror",
        ],
    }),
    linkopts = select({
        "//:using_rdma": [
            "-L/usr/local/lib64",
            "-Wl,-rpath,/usr/local/lib64",
            "-libverbs",
        ],
        "//conditions:default": [],
    }),
    linkshared = True,
)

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
    srcs = [
        "ckpt_rdma.py",
        "ckpt_store.py",
    ],
    data = [":_ckpt_rdma.so"],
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
