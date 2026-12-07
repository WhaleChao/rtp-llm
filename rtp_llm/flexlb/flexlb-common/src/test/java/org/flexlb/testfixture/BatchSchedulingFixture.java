package org.flexlb.testfixture;

import org.flexlb.config.DecisionPolicyConfig;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.QueueOrderingConfig;
import org.flexlb.config.RoutingConfig;

/** Fixed-window batch delivery with KV-based Decode admission for scheduler integration scenarios. */
public final class BatchSchedulingFixture {
    private BatchSchedulingFixture() { }

    public static FlexlbConfig create() {
        FlexlbConfig config = new FlexlbConfig();
        config.getScheduler().setOrdering(QueueOrderingConfig.fifo());
        config.getScheduler().setDecision(DecisionPolicyConfig.fixedWindow());
        config.setDispatcher(DispatcherConfig.batch());
        var decode = config.getRouter().getRoles().getDecode();
        decode.getAvailability().setMaxKvUsagePercent(90);
        decode.getAvailability().setMaxEngineRequests(64L);
        decode.getAvailability().setMaxRunningStreamSize(-1);
        decode.getCostEstimator().setExpression("kvcache_used_ratio");
        config.getRouter().getRoles().getPrefill().getCacheAffinity().setEnabled(false);
        config.getRouter().getRoles().getPrefill().getHotspotRelease()
                .setQueuedRequestPolicy(RoutingConfig.QueuedRequestPolicy.DISABLED);
        return config;
    }

    public static DispatcherConfig unpacedNonBatch() {
        DispatcherConfig dispatcher = DispatcherConfig.nonBatch();
        dispatcher.setSmoothPrefillDispatch(false);
        dispatcher.setPrefillCostOrder(false);
        return dispatcher;
    }
}
