package org.flexlb.config;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * Checks worker-role configuration and its validation.
 */
class FlexlbConfigRoleTest {
    @Test
    void request_timeout_is_explicit_and_dispatcher_defaults_are_shared() {
        FlexlbConfig config = new FlexlbConfig();
        assertNull(config.getRequestLifecycle().getRequest().getTimeoutMs());
        assertEquals(2.0, config.getRequestLifecycle().getDecision().getLifetime());
        assertEquals(2, config.getDispatcher().getMaxInflightPerPrefillWorker());
        assertEquals(2, DispatcherConfig.nonBatch().getMaxInflightPerPrefillWorker());
    }

@Test
    void vitEnablesCacheAffinityByDefault() {
        var vit = new FlexlbConfig().getRouter().getRoles().getVit();
        assertTrue(vit.isCacheAffinityEnabled());
        assertEquals(32, vit.getMaxExtraInflightInputs());
    }

@Test
    void explicitSwitchesDisableDefaultPolicies() {
        var config = ConfigTestFixtures.parse("""
                {"dispatcher":{"smoothPrefillDispatch":false,"prefillCostOrder":false},
                 "router":{"roles":{"prefill":{"cacheAffinity":{"enabled":false},"hotspotRelease":{"enabled":false}},
                                    "vit":{"cacheAffinityEnabled":false}}}}
                """);
        assertFalse(config.getDispatcher().isSmoothPrefillDispatch());
        assertFalse(config.isPrefillCostOrder());
        assertFalse(config.getRouter().getRoles().getPrefill().getCacheAffinity().isEnabled());
        assertFalse(config.getRouter().getRoles().getPrefill().getHotspotRelease().isEnabled());
        assertFalse(config.getRouter().getRoles().getVit().isCacheAffinityEnabled());
    }
}
