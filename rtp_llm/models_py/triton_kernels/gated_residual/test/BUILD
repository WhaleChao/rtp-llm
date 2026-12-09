load("//rtp_llm/models_py/test:defs.bzl", "models_py_merged_test")

package(default_visibility = ["//visibility:public"])

models_py_merged_test(
    name = "gated_residual_sm120_test",
    srcs = [
        "residual_up_mix_test.py",
        "residual_norm_fp8_test.py",
        "residual_medium_up_mix_test.py",
        "residual_prefill_inject_norm_test.py",
        "residual_inject_projection_test.py",
        "residual_splitk_inject_test.py",
        "residual_prefill_up_mix_test.py",
        "epilogue_mix_test.py",
    ],
    gpu = "RTX_5000_PRO_CU13",
    deps = ["//rtp_llm/models_py/modules/hybrid/test:residual_fixtures"],
)
