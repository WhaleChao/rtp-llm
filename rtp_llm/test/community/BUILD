load("//rtp_llm/test/community:defs.bzl", "community_py_test")

package(default_visibility = ["//visibility:public"])

# Community / opt-in model unit test suites (default-not-run, manual-only).

_MOD_DEPS = ["//rtp_llm/models_py:modules", "//rtp_llm:testlib"]
_ERNIE_MOD_DEPS = [":ernie55_test_helpers"] + _MOD_DEPS
_ERNIE_MODEL_DEPS = _ERNIE_MOD_DEPS + ["//rtp_llm:models", "//rtp_llm/models_py:models"]

py_library(
    name = "community_pkg",
    srcs = ["__init__.py"],
    testonly = True,
)

# ----------------------------------------------------------------------------
# ERNIE-5.5-Flash & ECHO MTP
# ----------------------------------------------------------------------------

py_library(
    name = "ernie55_test_helpers",
    srcs = ["ernie55/__init__.py", "ernie55/fake_kv_cache.py", "ernie55/synth_fixtures.py"],
    testonly = True,
    deps = [":community_pkg"] + _MOD_DEPS,
)

community_py_test(
    name = "ernie55_config_weight_test",
    srcs = ["ernie55/ernie55_config_weight_test.py"],
    deps = ["//rtp_llm:safetensors", "//rtp_llm:testlib"],
)
community_py_test(
    name = "ernie55_modules_oracle_test",
    srcs = ["ernie55/ernie55_modules_oracle_test.py"],
    size = "small",
    env = {"GPU_COUNT": "0"},
    deps = _ERNIE_MOD_DEPS,
)
community_py_test(
    name = "ernie55_renderer_test",
    srcs = ["ernie55/ernie55_renderer_test.py"],
    env = {"GPU_COUNT": "0"},
    deps = ["//rtp_llm:testlib"],
)
community_py_test(
    name = "ernie55_fp8_linear_test",
    runner = "multi_arch",
    srcs = ["ernie55/ernie55_fp8_linear_test.py"],
    deps = _ERNIE_MOD_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_fused_moe_test",
    runner = "multi_arch",
    srcs = ["ernie55/ernie55_fused_moe_test.py"],
    deps = _ERNIE_MOD_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_mhc_kernels_test",
    runner = "multi_arch",
    srcs = ["ernie55/ernie55_mhc_kernels_test.py"],
    deps = _ERNIE_MOD_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_sparse_attn_test",
    runner = "multi_arch",
    srcs = ["ernie55/ernie55_sparse_attn_test.py"],
    deps = _ERNIE_MOD_DEPS + ["//rtp_llm:models"],
    register_arm = False,
)
community_py_test(
    name = "ernie55_w2_attn_graph_test",
    runner = "multi_arch",
    size = "large",
    srcs = ["ernie55/ernie55_w2_attn_graph_test.py"],
    deps = _ERNIE_MODEL_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_paged_forward_test",
    runner = "multi_arch",
    size = "small",
    srcs = ["ernie55/ernie55_paged_forward_test.py"],
    deps = _ERNIE_MODEL_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_mtp_paged_test",
    runner = "multi_arch",
    size = "medium",
    srcs = ["ernie55/ernie55_mtp_paged_test.py"],
    deps = _ERNIE_MODEL_DEPS,
    register_arm = False,
)
community_py_test(
    name = "ernie55_preview_dspark_test",
    runner = "multi_arch",
    size = "medium",
    srcs = ["ernie55/ernie55_preview_dspark_test.py"],
    deps = _ERNIE_MODEL_DEPS + ["//rtp_llm:config", "//rtp_llm:safetensors"],
    register_arm = False,
)
community_py_test(
    name = "ernie55_megamoe_prefill_parity_test",
    runner = "multi_arch",
    size = "large",
    timeout = "long",
    gpu_count = 4,
    srcs = ["ernie55/ernie55_megamoe_prefill_parity_test.py"],
    deps = _ERNIE_MOD_DEPS + [
        "//rtp_llm:config",
        "//rtp_llm/models_py/distributed:collective_torch",
        "//rtp_llm/models_py/distributed:deepep_wrapper",
    ],
    register_arm = False,
)
community_py_test(
    name = "ernie55_prefill_zero_sync_test",
    runner = "multi_arch",
    size = "large",
    srcs = ["ernie55/ernie55_prefill_zero_sync_test.py"],
    deps = _ERNIE_MODEL_DEPS + ["//rtp_llm:config"],
    register_arm = False,
)
community_py_test(
    name = "ernie55_nvfp4_test",
    runner = "multi_arch",
    size = "large",
    srcs = ["ernie55/ernie55_nvfp4_test.py"],
    deps = _ERNIE_MODEL_DEPS + ["//rtp_llm:config", "//rtp_llm/model_loader:loader", "//rtp_llm:safetensors"],
    register_arm = False,
)
community_py_test(
    name = "ernie55_cp_ep_test",
    runner = "multi_arch",
    size = "large",
    gpu_count = 2,
    env = {"RTP_TEST_WATCHDOG_SECONDS": "900"},
    srcs = ["ernie55/ernie55_cp_ep_test.py"],
    deps = _ERNIE_MODEL_DEPS + ["//rtp_llm:config", "//rtp_llm:safetensors"],
    register_arm = False,
)

test_suite(
    name = "ernie55_ut_suite",
    tags = ["manual", "community"],
    tests = [
        ":ernie55_config_weight_test",
        ":ernie55_cp_ep_test_x86",
        ":ernie55_fp8_linear_test_x86",
        ":ernie55_fused_moe_test_x86",
        ":ernie55_mhc_kernels_test_x86",
        ":ernie55_megamoe_prefill_parity_test_x86",
        ":ernie55_modules_oracle_test",
        ":ernie55_mtp_paged_test_x86",
        ":ernie55_nvfp4_test_x86",
        ":ernie55_paged_forward_test_x86",
        ":ernie55_prefill_zero_sync_test_x86",
        ":ernie55_preview_dspark_test_x86",
        ":ernie55_renderer_test",
        ":ernie55_sparse_attn_test_x86",
        ":ernie55_w2_attn_graph_test_x86",
    ],
)

test_suite(
    name = "community_ut_suite",
    tags = ["manual", "community"],
    tests = [":ernie55_ut_suite"],
)
