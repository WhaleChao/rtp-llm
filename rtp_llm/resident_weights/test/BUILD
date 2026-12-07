load("//rtp_llm/test/smoke:defs.bzl", "custom_smoke_test")

py_test(
    name = "test_store",
    srcs = ["test_store.py"],
    data = ["fake_mover.py"],
    deps = ["//rtp_llm/resident_weights"],
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "test_resident_weights",
    srcs = ["test_resident_weights.py"],
    deps = [
        "//rtp_llm:numpy",
        "//rtp_llm/resident_weights",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_library(
    name = "ckpt_test_util",
    srcs = ["_ckpt_test_util.py"],
    deps = ["//rtp_llm/resident_weights:ckpt_store"],
)

py_test(
    name = "test_ckpt_store",
    srcs = ["test_ckpt_store.py"],
    deps = [
        ":ckpt_test_util",
        "//rtp_llm/resident_weights:ckpt_store",
    ],
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "test_ckpt_reader",
    srcs = ["test_ckpt_reader.py"],
    deps = [
        ":ckpt_test_util",
        "//rtp_llm:_ft_pickler",
        "//rtp_llm:config",
        "//rtp_llm:lora",
        "//rtp_llm:safetensors",
        "//rtp_llm:torch",
        "//rtp_llm:utils",
        "//rtp_llm/resident_weights:ckpt_cache",
    ],
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "test_ckpt_rdma",
    srcs = ["test_ckpt_rdma.py"],
    deps = [
        ":ckpt_test_util",
        "//rtp_llm/resident_weights:ckpt_store",
    ],
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "test_ckpt_rdma_hw",
    srcs = ["test_ckpt_rdma_hw.py"],
    timeout = "long",
    deps = [
        ":ckpt_test_util",
        "//rtp_llm:_ft_pickler",
        "//rtp_llm:config",
        "//rtp_llm:lora",
        "//rtp_llm:safetensors",
        "//rtp_llm:torch",
        "//rtp_llm:utils",
        "//rtp_llm/resident_weights:ckpt_cache",
    ],
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "test_ckpt_gpu",
    srcs = ["test_ckpt_gpu.py"],
    deps = [
        ":ckpt_test_util",
        "//rtp_llm:_ft_pickler",
        "//rtp_llm:config",
        "//rtp_llm:lora",
        "//rtp_llm:safetensors",
        "//rtp_llm:torch",
        "//rtp_llm:utils",
        "//rtp_llm/resident_weights:ckpt_cache",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

custom_smoke_test(
    name = "test_ckpt_smoke",
    main = "test_ckpt_smoke.py",
    smoke_args = "--warm_up 0 --act_type FP16 --tp_size 2",
    gpu_type = ["L20_CU13"],
    tags = ["multi_device"],
    data = [
        "//:rtp_compute_ops",
        "//:th_transformer",
        "//:th_transformer_config",
        "//rtp_llm:sdk",
    ],
    deps = [
        ":ckpt_test_util",
        "//rtp_llm:sdk",
        "//rtp_llm/resident_weights:ckpt_store",
    ],
)
