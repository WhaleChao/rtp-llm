package org.flexlb.config;

import lombok.Getter;
import lombok.Setter;

/**
 * Scheduler mode, diagnostics and QUEUE-owned settings.
 */
@Getter
@Setter
public final class SchedulerConfig {
    private Type type = Type.QUEUE;

    /** Allocator sampling configuration for both scheduler modes. */
    private NettyMemoryReporterConfig nettyMemoryReporter = new NettyMemoryReporterConfig();

    /** Maximum time a request may remain owned by the QUEUE scheduler. */
    private long queueTimeoutMs = 3_600_000L;

    /** Maximum queue entries examined per candidate requested by the planner. */
    private double scanBudgetMultiplier = 2.0;

    private QueueOrderingConfig ordering = new QueueOrderingConfig();

    /** How queued requests form decision groups. */
    private DecisionPolicyConfig decision = new DecisionPolicyConfig();

    private PrefillQueueSheddingConfig prefillQueueShedding = new PrefillQueueSheddingConfig();

    /** Returns the policy used for both the eviction monitor and the queue deadline. */
    public PrefillQueueSheddingConfig activePrefillQueueShedding() {
        return prefillQueueShedding != null && prefillQueueShedding.isEnable() ? prefillQueueShedding : null;
    }

    public static SchedulerConfig direct() {
        SchedulerConfig config = new SchedulerConfig();
        config.type = Type.DIRECT;
        config.prefillQueueShedding = null;
        return config;
    }

    public long resolveExpiresAtMs(long admissionTimeMs) {
        // Shedding never extends the queue deadline: its hard wait cap also
        // tightens the absolute scheduling deadline for queued requests.
        long timeoutMs = activePrefillQueueShedding() == null
                ? queueTimeoutMs
                : Math.min(queueTimeoutMs, prefillQueueShedding.getMaxWaitMs());
        return admissionTimeMs > Long.MAX_VALUE - timeoutMs
                ? Long.MAX_VALUE
                : admissionTimeMs + timeoutMs;
    }

    public enum Type {
        DIRECT,
        QUEUE
    }
}
