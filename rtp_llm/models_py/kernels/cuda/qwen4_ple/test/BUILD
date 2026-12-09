load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test", "models_py_test")

package(default_visibility = ["//visibility:public"])

models_py_test(
    name = "ple_gather_triton_test",
    src = "ple_gather_triton_test.py",
    gpu = "L20_CU13",
)

models_py_merged_test(
    name = "qwen4_ple_sm120_test",
    srcs = [
        "ple_outer_residual_test.py",
        "ple_hash_triton_test.py",
        "gate_test.py",
    ],
    gpu = "RTX_5000_PRO_CU13",
    deps = [
        "//rtp_llm/models_py/modules/qwen4_exp/test:math_references",
        "//rtp_llm/models_py/modules/qwen4_exp/test:test_support",
    ],
)

models_py_test(
    name = "ple_read_blocks_test",
    src = "ple_read_blocks_test.py",
    gpu = "L20_CU13",
)
