package cl.mc3d.kai.kokoro;

import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;
import java.util.concurrent.locks.LockSupport;

/**
 * V6.45.13 final closed-loop cooperative cross-model GPU arbiter.
 *
 * <p>Llama decode remains the latency-sensitive lane. Kokoro still drains/yields at
 * graph checkpoints while a productive Llama forward is active. V6.45.13 keeps the generator-aware lane and adds a closed-loop controller that
 * calibrates burst duration and spacing from measured Llama latency while the generator
 * is active. The expensive CUDA generator can therefore consume more idle GPU budget
 * when Llama remains healthy, and contract automatically when latency pressure rises. Llama
 * latency is healthy. The arbiter inserts bounded GPU opportunity windows
 * <em>between</em> Llama token forwards. Llama waits before starting the next token,
 * so Kokoro can advance without competing with an in-flight Llama forward.</p>
 *
 * <p>The opportunity budget is adaptive. Stable generations receive the full burst
 * window; mildly degraded generations receive a reduced window; recovery/hard-tail
 * states receive none. Hard-tail now requires both a sustained bad-token ratio and
 * elevated EMA latency, preventing a single transient from starving Kokoro for the
 * rest of the response.</p>
 *
 * <p>The policy remains non-preemptive: already-running CUDA kernels are allowed to
 * finish. The arbiter only controls when Kokoro may submit the next operation and
 * when Llama may begin the next productive token forward.</p>
 */
public final class KAIKokoroGpuArbiter {
    public static final String VERSION = "V6.45.13";
    public static final int RUNTIME_API_LEVEL = 64513;
    public static final String POLICY = "LLAMA_DECODE_PRIORITY_CLOSED_LOOP_FINAL_CALIBRATION";

    private static final AtomicInteger LLAMA_ACTIVE = new AtomicInteger();
    private static final AtomicInteger DECODE_SESSIONS = new AtomicInteger();
    private static final ThreadLocal<Long> TOKEN_STARTED_NANOS = new ThreadLocal<>();

    private static final LongAdder LLAMA_WINDOWS = new LongAdder();
    private static final LongAdder KOKORO_YIELDS = new LongAdder();
    private static final LongAdder KOKORO_DRAINS = new LongAdder();
    private static final LongAdder KOKORO_WAIT_NANOS = new LongAdder();

    // Session-local adaptive state. Access to latency model updates is synchronized.
    private static final AtomicInteger SESSION_TOKEN_INDEX = new AtomicInteger();
    private static final AtomicInteger SESSION_CALIBRATION_COUNT = new AtomicInteger();
    private static final AtomicLong SESSION_CALIBRATION_SUM_NANOS = new AtomicLong();
    private static final AtomicInteger SESSION_MEASURED_TOKENS = new AtomicInteger();
    private static final AtomicInteger SESSION_BAD_TOKENS = new AtomicInteger();
    private static final AtomicInteger SESSION_RECOVERY_SUSPENSIONS = new AtomicInteger();
    private static final AtomicLong SESSION_RECOVERY_NANOS = new AtomicLong();
    private static final AtomicLong SUSPEND_UNTIL_NANOS = new AtomicLong();
    private static final AtomicBoolean HARD_TAIL_SUSPEND = new AtomicBoolean(false);
    private static final AtomicInteger SESSION_HARD_SUSPENSIONS = new AtomicInteger();

    // V6.45.13 final closed-loop budgeted interleave state.
    private static final AtomicLong KOKORO_DEMAND_UNTIL_NANOS = new AtomicLong();
    private static final AtomicLong KOKORO_BURST_UNTIL_NANOS = new AtomicLong();
    private static final AtomicInteger LAST_BURST_TOKEN = new AtomicInteger(-1_000_000);
    private static final AtomicInteger LAST_GENERATOR_BURST_TOKEN = new AtomicInteger(-1_000_000);
    private static final AtomicInteger SESSION_BURST_GRANTS = new AtomicInteger();
    private static final AtomicLong SESSION_BURST_REQUESTED_NANOS = new AtomicLong();
    private static final AtomicLong SESSION_LLAMA_BURST_WAIT_NANOS = new AtomicLong();
    private static final LongAdder SESSION_BURST_CHECKPOINT_PASSES = new LongAdder();

    // Generator-specific lane. Unlike the generic demand lease used by ALBERT,
    // this is exact request lifetime so Llama grants larger windows only while
    // the CUDA generator is actually executing.
    private static final AtomicInteger GENERATOR_ACTIVE = new AtomicInteger();
    private static final AtomicInteger SESSION_GENERATOR_BURST_GRANTS = new AtomicInteger();
    private static final AtomicLong SESSION_GENERATOR_BURST_REQUESTED_NANOS = new AtomicLong();
    private static final AtomicLong SESSION_GENERATOR_LLAMA_BURST_WAIT_NANOS = new AtomicLong();
    private static final LongAdder SESSION_GENERATOR_BURST_CHECKPOINT_PASSES = new LongAdder();
    private static final AtomicLong SESSION_GENERATOR_KOKORO_WAIT_NANOS = new AtomicLong();

    // V6.45.13 final closed-loop generator calibration. The controller only updates while an
    // actual generator request is active and uses Llama forward latency measured outside
    // the intentional burst wait. This prevents the scheduler from treating its own
    // opportunity windows as Llama slowdown.
    private static final AtomicInteger GENERATOR_BURST_MS = new AtomicInteger(32);
    private static final AtomicInteger GENERATOR_INTERVAL_TOKENS = new AtomicInteger(4);
    private static final AtomicInteger GENERATOR_TUNE_WINDOW_TOKENS = new AtomicInteger();
    private static final AtomicInteger GENERATOR_TUNE_WINDOW_BAD = new AtomicInteger();
    private static final AtomicInteger SESSION_GENERATOR_TUNE_ADJUSTMENTS = new AtomicInteger();
    private static final AtomicInteger SESSION_GENERATOR_TUNE_EXPANDS = new AtomicInteger();
    private static final AtomicInteger SESSION_GENERATOR_TUNE_CONTRACTS = new AtomicInteger();
    private static final AtomicInteger SESSION_GENERATOR_TUNE_WINDOWS = new AtomicInteger();
    private static final AtomicInteger SESSION_GENERATOR_HEALTHY_WINDOWS = new AtomicInteger();
    private static final AtomicInteger SESSION_GENERATOR_PRESSURE_WINDOWS = new AtomicInteger();
    private static final AtomicInteger SESSION_GENERATOR_STABLE_WINDOWS = new AtomicInteger();
    private static final AtomicInteger SESSION_GENERATOR_ROLLBACKS = new AtomicInteger();
    private static final AtomicInteger GENERATOR_HEALTHY_STREAK = new AtomicInteger();
    private static final AtomicInteger GENERATOR_COOLDOWN_WINDOWS = new AtomicInteger();
    private static final AtomicInteger GENERATOR_BEST_BURST_MS = new AtomicInteger(32);
    private static final AtomicInteger GENERATOR_BEST_INTERVAL_TOKENS = new AtomicInteger(4);
    private static final AtomicLong GENERATOR_ACTIVE_STARTED_NANOS = new AtomicLong();
    private static final AtomicLong SESSION_GENERATOR_ACTIVE_NANOS = new AtomicLong();
    private static final AtomicLong GENERATOR_TUNE_LAST_WAIT_NANOS = new AtomicLong();
    private static final AtomicLong GENERATOR_TUNE_LAST_ACTIVE_NANOS = new AtomicLong();
    private static volatile double generatorBestBudgetScore = Double.NEGATIVE_INFINITY;
    private static volatile double generatorLastWindowWaitRatio;
    private static volatile String generatorTuneState = "CALIBRATING";
    private static volatile String generatorCalibrationPhase = "EXPLORING";

    private static volatile long baselineNanos;
    private static volatile double emaNanos;
    private static volatile long maxTokenNanos;
    private static volatile long lastTokenNanos;

    private KAIKokoroGpuArbiter() {}

    /**
     * V6.45.13 runtime handshake consumed by Phoenix before enabling cross-model
     * GPU interleave. This is deliberately orthogonal to scheduling policy: the
     * release only makes mixed-version deployments observable and rejectable.
     */
    public static RuntimeContract runtimeContract() {
        return new RuntimeContract(
                VERSION,
                RUNTIME_API_LEVEL,
                POLICY,
                true,
                true,
                true,
                true,
                AdaptiveSnapshot.class.getName(),
                runtimeClassSource());
    }

    private static String runtimeClassSource() {
        try {
            java.security.CodeSource source = KAIKokoroGpuArbiter.class
                    .getProtectionDomain().getCodeSource();
            if (source != null && source.getLocation() != null) {
                return source.getLocation().toExternalForm();
            }
        } catch (Throwable ignored) {
            // Diagnostics only. Never make scheduling depend on CodeSource access.
        }
        return "<unknown>";
    }

    public static boolean enabled() {
        return Boolean.parseBoolean(System.getProperty("kai.kokoro.cuda.arbiter.enabled", "true"));
    }

    public static boolean adaptiveEnabled() {
        return enabled() && Boolean.parseBoolean(
                System.getProperty("kai.kokoro.cuda.arbiter.adaptive.enabled", "true"));
    }

    public static boolean budgetedBurstEnabled() {
        return adaptiveEnabled() && Boolean.parseBoolean(
                System.getProperty("kai.kokoro.cuda.arbiter.burst.enabled", "true"));
    }

    public static boolean generatorAutoTuneEnabled() {
        return budgetedBurstEnabled() && Boolean.parseBoolean(
                System.getProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.enabled", "true"));
    }

    /**
     * Begins one Llama generation interval. The returned handle must be closed.
     * The first active session resets only the adaptive/session-local governor;
     * lifetime counters remain monotonic for delta snapshots.
     */
    public static DecodeSession beginDecodeSession() {
        if (!enabled()) return DecodeSession.DISABLED;
        int active = DECODE_SESSIONS.incrementAndGet();
        if (active == 1) resetAdaptiveSession();
        return new DecodeSession(true);
    }

    /**
     * V6.45.13 scheduling point executed immediately before a productive Llama
     * forward. If Kokoro recently yielded and Llama latency is healthy, grant a
     * short exclusive opportunity window to Kokoro before Llama starts the token.
     * The wait deliberately occurs outside Llama forward timing/calibration.
     */
    public static void beforeLlamaDecode() {
        if (!budgetedBurstEnabled() || DECODE_SESSIONS.get() <= 0) return;
        long now = System.nanoTime();
        if (LLAMA_ACTIVE.get() > 0 || HARD_TAIL_SUSPEND.get()) return;
        if (now < SUSPEND_UNTIL_NANOS.get()) return;

        // V6.45.13: generator demand is exact request lifetime. ALBERT and other
        // Kokoro stages retain the short demand lease from V6.45.7.
        boolean generatorDemand = GENERATOR_ACTIVE.get() > 0;
        if (!generatorDemand && now >= KOKORO_DEMAND_UNTIL_NANOS.get()) return;

        int calibrationTokens = Math.max(4, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.calibration.tokens", 24));
        if (SESSION_CALIBRATION_COUNT.get() < calibrationTokens || baselineNanos <= 0L) return;

        String prefix = generatorDemand
                ? "kai.kokoro.cuda.arbiter.generator.burst."
                : "kai.kokoro.cuda.arbiter.burst.";
        int tokenIndex = SESSION_TOKEN_INDEX.get();
        int interval = generatorDemand && generatorAutoTuneEnabled()
                ? Math.max(1, GENERATOR_INTERVAL_TOKENS.get())
                : Math.max(1, Integer.getInteger(prefix + "interval.tokens", generatorDemand ? 4 : 8));
        AtomicInteger lastBurstToken = generatorDemand ? LAST_GENERATOR_BURST_TOKEN : LAST_BURST_TOKEN;
        int last = lastBurstToken.get();
        if (tokenIndex - last < interval) return;

        long base = baselineNanos;
        double emaRatio = base <= 0L ? Double.POSITIVE_INFINITY : emaNanos / Math.max(1.0d, base);
        int measured = SESSION_MEASURED_TOKENS.get();
        double badRatio = measured <= 0 ? 0.0d : (double)SESSION_BAD_TOKENS.get() / measured;

        double fullBad = clampDouble(doubleProperty(prefix + "full.max.bad.ratio",
                generatorDemand ? 0.10d : 0.03d), 0.0d, 1.0d);
        double fullEma = clampDouble(doubleProperty(prefix + "full.max.ema.ratio",
                generatorDemand ? 1.12d : 1.10d), 1.0d, 4.0d);
        double reducedBad = clampDouble(doubleProperty(prefix + "reduced.max.bad.ratio",
                generatorDemand ? 0.20d : 0.08d), fullBad, 1.0d);
        double reducedEma = clampDouble(doubleProperty(prefix + "reduced.max.ema.ratio",
                generatorDemand ? 1.25d : 1.20d), fullEma, 4.0d);

        long burstMs;
        if (badRatio <= fullBad && emaRatio <= fullEma) {
            burstMs = generatorDemand && generatorAutoTuneEnabled()
                    ? Math.max(1L, GENERATOR_BURST_MS.get())
                    : Math.max(1L, Long.getLong(prefix + "ms", generatorDemand ? 32L : 24L));
        } else if (badRatio <= reducedBad && emaRatio <= reducedEma) {
            if (generatorDemand && generatorAutoTuneEnabled()) {
                int minMs = generatorAutoTuneMinMs();
                burstMs = Math.max(minMs, Math.min(GENERATOR_BURST_MS.get(),
                        Math.max(1L, Long.getLong(prefix + "reduced.ms", 16L))));
            } else {
                burstMs = Math.max(1L, Long.getLong(prefix + "reduced.ms", generatorDemand ? 16L : 10L));
            }
        } else {
            return;
        }

        if (!lastBurstToken.compareAndSet(last, tokenIndex)) return;

        long burstNanos = Math.multiplyExact(burstMs, 1_000_000L);
        long until = saturatingAdd(now, burstNanos);
        KOKORO_BURST_UNTIL_NANOS.set(until);
        SESSION_BURST_GRANTS.incrementAndGet();
        SESSION_BURST_REQUESTED_NANOS.addAndGet(burstNanos);
        if (generatorDemand) {
            SESSION_GENERATOR_BURST_GRANTS.incrementAndGet();
            SESSION_GENERATOR_BURST_REQUESTED_NANOS.addAndGet(burstNanos);
        }

        long waitStarted = System.nanoTime();
        try {
            while (DECODE_SESSIONS.get() > 0 && !HARD_TAIL_SUSPEND.get()) {
                // Do not make Llama wait for unused generator budget after the
                // generator request has already completed.
                if (generatorDemand && GENERATOR_ACTIVE.get() <= 0) break;
                long remaining = until - System.nanoTime();
                if (remaining <= 0L) break;
                LockSupport.parkNanos(Math.min(remaining, 250_000L));
                if (Thread.interrupted()) {
                    Thread.currentThread().interrupt();
                    break;
                }
            }
        } finally {
            long waited = Math.max(0L, System.nanoTime() - waitStarted);
            SESSION_LLAMA_BURST_WAIT_NANOS.addAndGet(waited);
            if (generatorDemand) SESSION_GENERATOR_LLAMA_BURST_WAIT_NANOS.addAndGet(waited);
            KOKORO_BURST_UNTIL_NANOS.compareAndSet(until, 0L);
        }
    }

    /** Exact lifetime markers for the heavy resident CUDA generator request. */
    static void generatorRequestBegin() {
        if (!enabled()) return;
        int active = GENERATOR_ACTIVE.incrementAndGet();
        if (active == 1) GENERATOR_ACTIVE_STARTED_NANOS.set(System.nanoTime());
    }

    static void generatorRequestEnd() {
        if (!enabled()) return;
        int remaining = GENERATOR_ACTIVE.decrementAndGet();
        if (remaining <= 0) {
            GENERATOR_ACTIVE.set(0);
            long started = GENERATOR_ACTIVE_STARTED_NANOS.getAndSet(0L);
            long now = System.nanoTime();
            if (started > 0L && now >= started) {
                SESSION_GENERATOR_ACTIVE_NANOS.addAndGet(now - started);
            }
        }
    }

    static boolean generatorRequestActive() {
        return enabled() && GENERATOR_ACTIVE.get() > 0;
    }

    /** Called by the productive Llama decode path immediately before one forward. */
    public static void llamaDecodeBegin() {
        if (!enabled()) return;
        LLAMA_WINDOWS.increment();
        TOKEN_STARTED_NANOS.set(System.nanoTime());
        LLAMA_ACTIVE.incrementAndGet();
    }

    /** Must be paired with llamaDecodeBegin() in a finally block. */
    public static void llamaDecodeEnd() {
        if (!enabled()) return;
        long now = System.nanoTime();
        Long started = TOKEN_STARTED_NANOS.get();
        TOKEN_STARTED_NANOS.remove();
        int value = LLAMA_ACTIVE.decrementAndGet();
        if (value < 0) LLAMA_ACTIVE.set(0);
        if (started != null && now >= started) observeLlamaToken(now - started, now);
    }

    public static boolean llamaDecodeActive() {
        return enabled() && LLAMA_ACTIVE.get() > 0;
    }

    /** True when a Kokoro graph checkpoint must stop submitting new GPU work. */
    static boolean shouldYieldKokoro() {
        if (!enabled()) return false;
        long now = System.nanoTime();
        // Never override an in-flight Llama forward. Burst windows are granted only
        // between forwards and therefore do not need to compete with LLAMA_ACTIVE.
        if (LLAMA_ACTIVE.get() > 0) return true;
        if (now < KOKORO_BURST_UNTIL_NANOS.get()) {
            SESSION_BURST_CHECKPOINT_PASSES.increment();
            if (GENERATOR_ACTIVE.get() > 0) SESSION_GENERATOR_BURST_CHECKPOINT_PASSES.increment();
            return false;
        }
        if (!adaptiveEnabled() || DECODE_SESSIONS.get() <= 0) return false;
        if (HARD_TAIL_SUSPEND.get()) return true;
        return now < SUSPEND_UNTIL_NANOS.get();
    }

    /**
     * Package-local Kokoro checkpoint. The drain callback synchronizes the Kokoro
     * CUDA lane once before the wait, ensuring older queued Kokoro work cannot keep
     * extending contention while the governor protects Llama.
     */
    static void yieldToLlama(String stage, Runnable drain) {
        if (!shouldYieldKokoro()) return;
        long started = System.nanoTime();
        boolean generatorWasActive = GENERATOR_ACTIVE.get() > 0;
        markKokoroDemand(started);
        KOKORO_YIELDS.increment();
        if (drain != null) {
            drain.run();
            KOKORO_DRAINS.increment();
        }
        final long parkNs = Math.max(10_000L,
                Long.getLong("kai.kokoro.cuda.arbiter.park.nanos", 50_000L));
        while (shouldYieldKokoro()) {
            long now = System.nanoTime();
            long until = SUSPEND_UNTIL_NANOS.get() - now;
            long requestedPark = until > 0L ? Math.min(parkNs, until) : parkNs;
            LockSupport.parkNanos(Math.max(10_000L, requestedPark));
            if (Thread.interrupted()) {
                Thread.currentThread().interrupt();
                break;
            }
        }
        long waited = Math.max(0L, System.nanoTime() - started);
        KOKORO_WAIT_NANOS.add(waited);
        if (generatorWasActive) SESSION_GENERATOR_KOKORO_WAIT_NANOS.addAndGet(waited);
    }

    private static void markKokoroDemand(long nowNanos) {
        long leaseMs = Math.max(25L, Long.getLong(
                "kai.kokoro.cuda.arbiter.burst.demand.lease.ms", 350L));
        long candidate = saturatingAdd(nowNanos, leaseMs * 1_000_000L);
        for (;;) {
            long current = KOKORO_DEMAND_UNTIL_NANOS.get();
            if (candidate <= current) return;
            if (KOKORO_DEMAND_UNTIL_NANOS.compareAndSet(current, candidate)) return;
        }
    }

    public static Snapshot snapshot() {
        return new Snapshot(LLAMA_WINDOWS.sum(), KOKORO_YIELDS.sum(), KOKORO_DRAINS.sum(),
                KOKORO_WAIT_NANOS.sum(), LLAMA_ACTIVE.get());
    }

    public static AdaptiveSnapshot adaptiveSnapshot() {
        long base = baselineNanos;
        double ema = emaNanos;
        return new AdaptiveSnapshot(
                SESSION_TOKEN_INDEX.get(),
                SESSION_CALIBRATION_COUNT.get(),
                SESSION_MEASURED_TOKENS.get(),
                SESSION_BAD_TOKENS.get(),
                SESSION_RECOVERY_SUSPENSIONS.get(),
                SESSION_RECOVERY_NANOS.get(),
                SESSION_HARD_SUSPENSIONS.get(),
                nanosToMs(base),
                nanosToMs((long)Math.max(0.0d, ema)),
                targetMillis(base),
                nanosToMs(lastTokenNanos),
                nanosToMs(maxTokenNanos),
                HARD_TAIL_SUSPEND.get(),
                Math.max(0L, (SUSPEND_UNTIL_NANOS.get() - System.nanoTime()) / 1_000_000L),
                SESSION_BURST_GRANTS.get(),
                SESSION_BURST_REQUESTED_NANOS.get(),
                SESSION_LLAMA_BURST_WAIT_NANOS.get(),
                SESSION_BURST_CHECKPOINT_PASSES.sum(),
                SESSION_GENERATOR_BURST_GRANTS.get(),
                SESSION_GENERATOR_BURST_REQUESTED_NANOS.get(),
                SESSION_GENERATOR_LLAMA_BURST_WAIT_NANOS.get(),
                SESSION_GENERATOR_BURST_CHECKPOINT_PASSES.sum(),
                SESSION_GENERATOR_KOKORO_WAIT_NANOS.get(),
                GENERATOR_BURST_MS.get(),
                GENERATOR_INTERVAL_TOKENS.get(),
                SESSION_GENERATOR_TUNE_ADJUSTMENTS.get(),
                SESSION_GENERATOR_TUNE_EXPANDS.get(),
                SESSION_GENERATOR_TUNE_CONTRACTS.get(),
                generatorTuneState,
                GENERATOR_ACTIVE.get(),
                currentGeneratorActiveNanos(),
                generatorWaitRatio(),
                SESSION_GENERATOR_TUNE_WINDOWS.get(),
                SESSION_GENERATOR_HEALTHY_WINDOWS.get(),
                SESSION_GENERATOR_PRESSURE_WINDOWS.get(),
                SESSION_GENERATOR_STABLE_WINDOWS.get(),
                SESSION_GENERATOR_ROLLBACKS.get(),
                GENERATOR_BEST_BURST_MS.get(),
                GENERATOR_BEST_INTERVAL_TOKENS.get(),
                generatorLastWindowWaitRatio,
                generatorCalibrationPhase,
                balanceCertification());
    }

    private static synchronized void observeLlamaToken(long durationNanos, long nowNanos) {
        if (!adaptiveEnabled() || DECODE_SESSIONS.get() <= 0 || durationNanos <= 0L) return;

        int tokenIndex = SESSION_TOKEN_INDEX.incrementAndGet();
        lastTokenNanos = durationNanos;
        if (durationNanos > maxTokenNanos) maxTokenNanos = durationNanos;

        int skip = Math.max(0, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.calibration.skip.tokens", 4));
        int calibrationTokens = Math.max(4, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.calibration.tokens", 24));

        if (tokenIndex <= skip) return;
        if (SESSION_CALIBRATION_COUNT.get() < calibrationTokens) {
            SESSION_CALIBRATION_SUM_NANOS.addAndGet(durationNanos);
            int count = SESSION_CALIBRATION_COUNT.incrementAndGet();
            if (count == calibrationTokens) {
                baselineNanos = Math.max(1L, SESSION_CALIBRATION_SUM_NANOS.get() / count);
                emaNanos = baselineNanos;
            }
            return;
        }

        long base = baselineNanos;
        if (base <= 0L) {
            baselineNanos = durationNanos;
            emaNanos = durationNanos;
            base = durationNanos;
        }

        double alpha = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.ema.alpha", 0.10d), 0.01d, 1.0d);
        emaNanos = emaNanos <= 0.0d ? durationNanos : (emaNanos * (1.0d - alpha) + durationNanos * alpha);
        SESSION_MEASURED_TOKENS.incrementAndGet();

        double maxSlowdown = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.max.slowdown.ratio", 1.25d), 1.02d, 4.0d);
        long additiveNanos = Math.max(0L, Long.getLong(
                "kai.kokoro.cuda.arbiter.max.slowdown.additive.ms", 20L)) * 1_000_000L;
        long threshold = Math.max((long)(base * maxSlowdown), saturatingAdd(base, additiveNanos));
        boolean badThisToken = durationNanos > threshold;
        maybeTuneGenerator(base, badThisToken);

        if (!badThisToken) return;

        int bad = SESSION_BAD_TOKENS.incrementAndGet();
        double ratio = (double)durationNanos / Math.max(1L, base);
        double severeRatio = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.severe.slowdown.ratio", 1.60d), maxSlowdown, 8.0d);
        boolean severe = ratio >= severeRatio;
        long recoveryCapMs = Math.max(25L, Long.getLong(
                severe
                        ? "kai.kokoro.cuda.arbiter.recovery.severe.ms"
                        : "kai.kokoro.cuda.arbiter.recovery.ms",
                severe ? 240L : 120L));
        double recoveryTokens = clampDouble(doubleProperty(
                severe
                        ? "kai.kokoro.cuda.arbiter.recovery.severe.tokens"
                        : "kai.kokoro.cuda.arbiter.recovery.tokens",
                severe ? 1.75d : 0.85d), 0.25d, 8.0d);
        long tokenScaledMs = Math.max(25L, Math.round(nanosToMs(base) * recoveryTokens));
        long recoveryMs = Math.min(recoveryCapMs, tokenScaledMs);
        long recoveryNanos = recoveryMs * 1_000_000L;
        extendSuspension(nowNanos, recoveryNanos);
        SESSION_RECOVERY_SUSPENSIONS.incrementAndGet();
        SESSION_RECOVERY_NANOS.addAndGet(recoveryNanos);

        int measured = SESSION_MEASURED_TOKENS.get();
        int hardMinTokens = Math.max(16, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.hard.suspend.min.tokens", 64));
        double hardBadRatio = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.hard.suspend.bad.ratio", 0.30d), 0.05d, 1.0d);
        double hardEmaRatio = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.hard.suspend.ema.ratio", 1.35d), maxSlowdown, 8.0d);
        double badRatio = measured <= 0 ? 0.0d : (double)bad / measured;
        // V6.45.13 retains the V6.45.7 hard-tail rule: require sustained evidence on BOTH axes. V6.45.6 used OR,
        // which could enter hard-tail after a short transient even when the final
        // bad-token ratio was only ~1%.
        boolean hard = measured >= hardMinTokens
                && badRatio >= hardBadRatio
                && emaNanos >= base * hardEmaRatio;
        if (hard && HARD_TAIL_SUSPEND.compareAndSet(false, true)) {
            SESSION_HARD_SUSPENSIONS.incrementAndGet();
        }
    }

    private static void maybeTuneGenerator(long baseNanos, boolean badThisToken) {
        if (!generatorAutoTuneEnabled() || GENERATOR_ACTIVE.get() <= 0 || baseNanos <= 0L) return;

        int windowTokens = Math.max(8, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.window.tokens", 32));
        GENERATOR_TUNE_WINDOW_TOKENS.incrementAndGet();
        if (badThisToken) GENERATOR_TUNE_WINDOW_BAD.incrementAndGet();
        if (GENERATOR_TUNE_WINDOW_TOKENS.get() < windowTokens) return;

        int observed = GENERATOR_TUNE_WINDOW_TOKENS.getAndSet(0);
        int bad = GENERATOR_TUNE_WINDOW_BAD.getAndSet(0);
        if (observed <= 0) return;
        SESSION_GENERATOR_TUNE_WINDOWS.incrementAndGet();

        long activeNow = currentGeneratorActiveNanos();
        long waitNow = SESSION_GENERATOR_KOKORO_WAIT_NANOS.get();
        long activeDelta = Math.max(0L, activeNow - GENERATOR_TUNE_LAST_ACTIVE_NANOS.getAndSet(activeNow));
        long waitDelta = Math.max(0L, waitNow - GENERATOR_TUNE_LAST_WAIT_NANOS.getAndSet(waitNow));
        double waitRatio = activeDelta <= 0L ? 0.0d : clampDouble((double)waitDelta / activeDelta, 0.0d, 1.0d);
        generatorLastWindowWaitRatio = waitRatio;

        double windowBadRatio = (double)bad / observed;
        double emaRatio = emaNanos <= 0.0d ? 1.0d : emaNanos / Math.max(1.0d, baseNanos);
        double expandEma = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.expand.max.ema.ratio", 1.08d), 1.0d, 2.0d);
        double expandBad = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.expand.max.bad.ratio", 0.08d), 0.0d, 1.0d);
        double holdEma = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.hold.max.ema.ratio", 1.14d), expandEma, 3.0d);
        double holdBad = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.hold.max.bad.ratio", 0.12d), expandBad, 1.0d);
        double starvationRatio = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.starvation.wait.ratio", 0.55d), 0.05d, 0.95d);
        int healthyWindowsRequired = Math.max(1, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.healthy.windows", 2));
        int cooldownWindows = Math.max(0, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.cooldown.windows", 2));

        int minMs = generatorAutoTuneMinMs();
        int maxMs = generatorAutoTuneMaxMs();
        int stepMs = Math.max(1, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.step.ms", 4));
        int minInterval = Math.max(1, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.min.interval.tokens", 3));
        int maxInterval = Math.max(minInterval, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.max.interval.tokens", 6));

        int oldMs = GENERATOR_BURST_MS.get();
        int oldInterval = GENERATOR_INTERVAL_TOKENS.get();
        int newMs = oldMs;
        int newInterval = oldInterval;
        String state;

        boolean healthy = emaRatio <= expandEma && windowBadRatio <= expandBad;
        boolean protectedZone = emaRatio <= holdEma && windowBadRatio <= holdBad;
        boolean starved = waitRatio >= starvationRatio;

        if (healthy) {
            SESSION_GENERATOR_HEALTHY_WINDOWS.incrementAndGet();
            int streak = GENERATOR_HEALTHY_STREAK.incrementAndGet();
            rememberHealthyGeneratorBudget(oldMs, oldInterval, emaRatio, windowBadRatio);
            int cooldown = GENERATOR_COOLDOWN_WINDOWS.get();
            if (cooldown > 0) {
                GENERATOR_COOLDOWN_WINDOWS.decrementAndGet();
                state = "HOLD_COOLDOWN";
                generatorCalibrationPhase = "STABILIZING";
            } else if (starved && streak >= healthyWindowsRequired) {
                // V6.45.13 expands one dimension at a time. This prevents the old
                // +4 ms AND interval-- jump from increasing duty cycle too abruptly.
                if (oldMs < maxMs) {
                    newMs = Math.min(maxMs, oldMs + stepMs);
                    state = "EXPAND_BURST";
                } else if (oldInterval > minInterval) {
                    newInterval = oldInterval - 1;
                    state = "EXPAND_INTERVAL";
                } else {
                    state = "HEALTHY_MAX";
                }
                if (newMs != oldMs || newInterval != oldInterval) {
                    GENERATOR_HEALTHY_STREAK.set(0);
                    generatorCalibrationPhase = "EXPLORING";
                } else {
                    generatorCalibrationPhase = "STABLE";
                }
            } else {
                state = starved ? "HOLD_HEALTHY_STREAK" : "HOLD_WAIT_LOW";
                generatorCalibrationPhase = starved ? "CALIBRATING" : "STABLE";
            }
        } else if (protectedZone) {
            SESSION_GENERATOR_STABLE_WINDOWS.incrementAndGet();
            GENERATOR_HEALTHY_STREAK.set(0);
            if (GENERATOR_COOLDOWN_WINDOWS.get() > 0) GENERATOR_COOLDOWN_WINDOWS.decrementAndGet();
            state = "HOLD_GUARD";
            generatorCalibrationPhase = "STABLE";
        } else {
            SESSION_GENERATOR_PRESSURE_WINDOWS.incrementAndGet();
            GENERATOR_HEALTHY_STREAK.set(0);
            boolean severe = emaRatio > Math.max(1.25d, holdEma + 0.08d)
                    || windowBadRatio > Math.max(0.20d, holdBad + 0.08d);
            int bestMs = GENERATOR_BEST_BURST_MS.get();
            int bestInterval = GENERATOR_BEST_INTERVAL_TOKENS.get();
            boolean currentMoreAggressive = generatorBudget(oldMs, oldInterval)
                    > generatorBudget(bestMs, bestInterval) + 0.0001d;
            if (currentMoreAggressive && generatorBestBudgetScore > Double.NEGATIVE_INFINITY) {
                newMs = bestMs;
                newInterval = bestInterval;
                SESSION_GENERATOR_ROLLBACKS.incrementAndGet();
                state = severe ? "ROLLBACK_SEVERE" : "ROLLBACK";
            } else if (severe) {
                newMs = minMs;
                newInterval = maxInterval;
                state = "CONTRACT_SEVERE";
            } else if (oldInterval < maxInterval) {
                newInterval = oldInterval + 1;
                state = "CONTRACT_INTERVAL";
            } else {
                newMs = Math.max(minMs, oldMs - stepMs);
                state = "CONTRACT_BURST";
            }
            GENERATOR_COOLDOWN_WINDOWS.set(cooldownWindows);
            generatorCalibrationPhase = "PROTECTING";
        }

        newMs = Math.max(minMs, Math.min(maxMs, newMs));
        newInterval = Math.max(minInterval, Math.min(maxInterval, newInterval));
        GENERATOR_BURST_MS.set(newMs);
        GENERATOR_INTERVAL_TOKENS.set(newInterval);
        generatorTuneState = state;
        if (newMs != oldMs || newInterval != oldInterval) {
            SESSION_GENERATOR_TUNE_ADJUSTMENTS.incrementAndGet();
            if (generatorBudget(newMs, newInterval) > generatorBudget(oldMs, oldInterval)) {
                SESSION_GENERATOR_TUNE_EXPANDS.incrementAndGet();
            } else {
                SESSION_GENERATOR_TUNE_CONTRACTS.incrementAndGet();
            }
        }
    }

    private static void rememberHealthyGeneratorBudget(int burstMs, int intervalTokens,
                                                        double emaRatio, double badRatio) {
        double budget = generatorBudget(burstMs, intervalTokens);
        // Prefer the largest proven-safe service budget. Small health penalties break ties.
        double score = budget - Math.max(0.0d, emaRatio - 1.0d) * 10.0d - badRatio * 5.0d;
        if (score > generatorBestBudgetScore) {
            generatorBestBudgetScore = score;
            GENERATOR_BEST_BURST_MS.set(burstMs);
            GENERATOR_BEST_INTERVAL_TOKENS.set(Math.max(1, intervalTokens));
        }
    }

    private static double generatorBudget(int burstMs, int intervalTokens) {
        return Math.max(1, burstMs) / (double)Math.max(1, intervalTokens);
    }

    private static long currentGeneratorActiveNanos() {
        long total = SESSION_GENERATOR_ACTIVE_NANOS.get();
        long started = GENERATOR_ACTIVE_STARTED_NANOS.get();
        if (GENERATOR_ACTIVE.get() > 0 && started > 0L) {
            long now = System.nanoTime();
            if (now >= started) total = saturatingAdd(total, now - started);
        }
        return Math.max(0L, total);
    }

    private static double generatorWaitRatio() {
        long active = currentGeneratorActiveNanos();
        if (active <= 0L) return 0.0d;
        return clampDouble((double)SESSION_GENERATOR_KOKORO_WAIT_NANOS.get() / active, 0.0d, 1.0d);
    }

    private static int generatorAutoTuneMinMs() {
        return Math.max(1, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.min.ms", 16));
    }

    private static int generatorAutoTuneMaxMs() {
        return Math.max(generatorAutoTuneMinMs(), Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.max.ms", 44));
    }

    public static String balanceCertification() {
        int calibrationTokens = Math.max(4, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.calibration.tokens", 24));
        if (SESSION_CALIBRATION_COUNT.get() < calibrationTokens || baselineNanos <= 0L) {
            return "INSUFFICIENT_SAMPLES";
        }
        if (HARD_TAIL_SUSPEND.get() || SESSION_HARD_SUSPENSIONS.get() > 0) {
            return "FAIL_HARD_TAIL";
        }
        double emaRatio = emaNanos / Math.max(1.0d, baselineNanos);
        int measured = SESSION_MEASURED_TOKENS.get();
        double badRatio = measured <= 0 ? 0.0d : (double)SESSION_BAD_TOKENS.get() / measured;
        double passEma = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.cert.max.ema.ratio", 1.14d), 1.0d, 3.0d);
        double passBad = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.cert.max.bad.ratio", 0.12d), 0.0d, 1.0d);
        double waitRatio = generatorWaitRatio();
        double maxBalancedWait = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.cert.max.generator.wait.ratio", 0.75d), 0.0d, 1.0d);
        boolean generatorObserved = currentGeneratorActiveNanos() > 0L;
        if (emaRatio <= passEma && badRatio <= passBad) {
            if (!generatorObserved) return "PASS_LLAMA_ONLY";
            if (waitRatio <= maxBalancedWait) return "PASS_BALANCED_FINAL";
            return "PASS_LLAMA_PROTECTED_GENERATOR_STARVED";
        }
        if (emaRatio <= Math.max(passEma, 1.25d) && badRatio <= Math.max(passBad, 0.20d)) {
            return "PASS_LLAMA_PROTECTED";
        }
        return "WARN_CONTENTION";
    }

    private static void extendSuspension(long nowNanos, long durationNanos) {
        long candidate = saturatingAdd(nowNanos, Math.max(0L, durationNanos));
        for (;;) {
            long current = SUSPEND_UNTIL_NANOS.get();
            if (candidate <= current) return;
            if (SUSPEND_UNTIL_NANOS.compareAndSet(current, candidate)) return;
        }
    }

    private static void resetAdaptiveSession() {
        SESSION_TOKEN_INDEX.set(0);
        SESSION_CALIBRATION_COUNT.set(0);
        SESSION_CALIBRATION_SUM_NANOS.set(0L);
        SESSION_MEASURED_TOKENS.set(0);
        SESSION_BAD_TOKENS.set(0);
        SESSION_RECOVERY_SUSPENSIONS.set(0);
        SESSION_RECOVERY_NANOS.set(0L);
        SESSION_HARD_SUSPENSIONS.set(0);
        SUSPEND_UNTIL_NANOS.set(0L);
        HARD_TAIL_SUSPEND.set(false);
        KOKORO_DEMAND_UNTIL_NANOS.set(0L);
        KOKORO_BURST_UNTIL_NANOS.set(0L);
        LAST_BURST_TOKEN.set(-1_000_000);
        LAST_GENERATOR_BURST_TOKEN.set(-1_000_000);
        SESSION_BURST_GRANTS.set(0);
        SESSION_BURST_REQUESTED_NANOS.set(0L);
        SESSION_LLAMA_BURST_WAIT_NANOS.set(0L);
        SESSION_BURST_CHECKPOINT_PASSES.reset();
        GENERATOR_ACTIVE.set(0);
        SESSION_GENERATOR_BURST_GRANTS.set(0);
        SESSION_GENERATOR_BURST_REQUESTED_NANOS.set(0L);
        SESSION_GENERATOR_LLAMA_BURST_WAIT_NANOS.set(0L);
        SESSION_GENERATOR_BURST_CHECKPOINT_PASSES.reset();
        SESSION_GENERATOR_KOKORO_WAIT_NANOS.set(0L);
        int startMs = Math.max(generatorAutoTuneMinMs(), Math.min(generatorAutoTuneMaxMs(),
                Integer.getInteger("kai.kokoro.cuda.arbiter.generator.burst.ms", 32)));
        int minInterval = Math.max(1, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.min.interval.tokens", 3));
        int maxInterval = Math.max(minInterval, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.autotune.max.interval.tokens", 6));
        int startInterval = Math.max(minInterval, Math.min(maxInterval, Integer.getInteger(
                "kai.kokoro.cuda.arbiter.generator.burst.interval.tokens", 4)));
        GENERATOR_BURST_MS.set(startMs);
        GENERATOR_INTERVAL_TOKENS.set(startInterval);
        GENERATOR_TUNE_WINDOW_TOKENS.set(0);
        GENERATOR_TUNE_WINDOW_BAD.set(0);
        SESSION_GENERATOR_TUNE_ADJUSTMENTS.set(0);
        SESSION_GENERATOR_TUNE_EXPANDS.set(0);
        SESSION_GENERATOR_TUNE_CONTRACTS.set(0);
        SESSION_GENERATOR_TUNE_WINDOWS.set(0);
        SESSION_GENERATOR_HEALTHY_WINDOWS.set(0);
        SESSION_GENERATOR_PRESSURE_WINDOWS.set(0);
        SESSION_GENERATOR_STABLE_WINDOWS.set(0);
        SESSION_GENERATOR_ROLLBACKS.set(0);
        GENERATOR_HEALTHY_STREAK.set(0);
        GENERATOR_COOLDOWN_WINDOWS.set(0);
        GENERATOR_BEST_BURST_MS.set(startMs);
        GENERATOR_BEST_INTERVAL_TOKENS.set(startInterval);
        GENERATOR_ACTIVE_STARTED_NANOS.set(0L);
        SESSION_GENERATOR_ACTIVE_NANOS.set(0L);
        GENERATOR_TUNE_LAST_WAIT_NANOS.set(0L);
        GENERATOR_TUNE_LAST_ACTIVE_NANOS.set(0L);
        generatorBestBudgetScore = Double.NEGATIVE_INFINITY;
        generatorLastWindowWaitRatio = 0.0d;
        generatorTuneState = generatorAutoTuneEnabled() ? "CALIBRATING" : "FIXED";
        generatorCalibrationPhase = generatorAutoTuneEnabled() ? "EXPLORING" : "FIXED";
        baselineNanos = 0L;
        emaNanos = 0.0d;
        maxTokenNanos = 0L;
        lastTokenNanos = 0L;
    }

    private static void endDecodeSession() {
        if (!enabled()) return;
        int remaining = DECODE_SESSIONS.decrementAndGet();
        if (remaining <= 0) {
            DECODE_SESSIONS.set(0);
            HARD_TAIL_SUSPEND.set(false);
            SUSPEND_UNTIL_NANOS.set(0L);
            KOKORO_BURST_UNTIL_NANOS.set(0L);
            KOKORO_DEMAND_UNTIL_NANOS.set(0L);
            if (GENERATOR_ACTIVE.get() > 0) {
                long started = GENERATOR_ACTIVE_STARTED_NANOS.getAndSet(0L);
                long now = System.nanoTime();
                if (started > 0L && now >= started) SESSION_GENERATOR_ACTIVE_NANOS.addAndGet(now - started);
            }
            GENERATOR_ACTIVE.set(0);
        }
    }

    private static double targetMillis(long baseNanos) {
        if (baseNanos <= 0L) return 0.0d;
        double maxSlowdown = clampDouble(doubleProperty(
                "kai.kokoro.cuda.arbiter.max.slowdown.ratio", 1.25d), 1.02d, 4.0d);
        long additiveNanos = Math.max(0L, Long.getLong(
                "kai.kokoro.cuda.arbiter.max.slowdown.additive.ms", 20L)) * 1_000_000L;
        return nanosToMs(Math.max((long)(baseNanos * maxSlowdown), saturatingAdd(baseNanos, additiveNanos)));
    }

    private static double doubleProperty(String name, double defaultValue) {
        String raw = System.getProperty(name);
        if (raw == null || raw.isBlank()) return defaultValue;
        try { return Double.parseDouble(raw.trim()); }
        catch (RuntimeException invalid) { return defaultValue; }
    }

    private static double nanosToMs(long nanos) { return nanos <= 0L ? 0.0d : nanos / 1_000_000.0d; }
    private static double clampDouble(double value, double min, double max) {
        if (!Double.isFinite(value)) return min;
        return Math.max(min, Math.min(max, value));
    }
    private static long saturatingAdd(long a, long b) {
        if (b > 0L && a > Long.MAX_VALUE - b) return Long.MAX_VALUE;
        if (b < 0L && a < Long.MIN_VALUE - b) return Long.MIN_VALUE;
        return a + b;
    }

    public record RuntimeContract(String version, int apiLevel, String policy,
                                  boolean generatorAware, boolean closedLoop,
                                  boolean balanceMetricsV2, boolean finalCalibration, String adaptiveSnapshotType,
                                  String classSource) {}

    public record Snapshot(long llamaWindows, long kokoroYields, long kokoroDrains,
                           long kokoroWaitNanos, int llamaActive) {
        public long waitMillis() { return kokoroWaitNanos / 1_000_000L; }
        public Snapshot delta(Snapshot before) {
            if (before == null) return this;
            return new Snapshot(
                    Math.max(0L, llamaWindows - before.llamaWindows),
                    Math.max(0L, kokoroYields - before.kokoroYields),
                    Math.max(0L, kokoroDrains - before.kokoroDrains),
                    Math.max(0L, kokoroWaitNanos - before.kokoroWaitNanos),
                    llamaActive);
        }
    }

    public record AdaptiveSnapshot(int tokenIndex, int calibrationSamples, int measuredTokens,
                                   int badTokens, int recoverySuspensions, long requestedRecoveryNanos,
                                   int hardSuspensions, double baselineMs, double emaMs,
                                   double targetMs, double lastTokenMs, double maxTokenMs,
                                   boolean hardTailSuspend, long remainingRecoveryMs,
                                   int burstGrants, long requestedBurstNanos,
                                   long llamaBurstWaitNanos, long burstCheckpointPasses,
                                   int generatorBurstGrants, long generatorRequestedBurstNanos,
                                   long generatorLlamaBurstWaitNanos, long generatorBurstCheckpointPasses,
                                   long generatorKokoroWaitNanos, int generatorCurrentBurstMs,
                                   int generatorCurrentIntervalTokens, int generatorTuneAdjustments,
                                   int generatorTuneExpands, int generatorTuneContracts, String generatorTuneState,
                                   int generatorActive, long generatorActiveNanos, double generatorWaitRatio,
                                   int generatorTuneWindows, int generatorHealthyWindows,
                                   int generatorPressureWindows, int generatorStableWindows, int generatorRollbacks,
                                   int generatorBestBurstMs, int generatorBestIntervalTokens,
                                   double generatorLastWindowWaitRatio, String generatorCalibrationPhase,
                                   String certification) {
        public double badRatio() {
            return measuredTokens <= 0 ? 0.0d : (double)badTokens / measuredTokens;
        }
        public long requestedRecoveryMillis() { return requestedRecoveryNanos / 1_000_000L; }
        public long requestedBurstMillis() { return requestedBurstNanos / 1_000_000L; }
        public long llamaBurstWaitMillis() { return llamaBurstWaitNanos / 1_000_000L; }
        public long generatorRequestedBurstMillis() { return generatorRequestedBurstNanos / 1_000_000L; }
        public long generatorLlamaBurstWaitMillis() { return generatorLlamaBurstWaitNanos / 1_000_000L; }
        public long generatorKokoroWaitMillis() { return generatorKokoroWaitNanos / 1_000_000L; }
        public long generatorActiveMillis() { return generatorActiveNanos / 1_000_000L; }
        public double emaRatio() { return baselineMs <= 0.0d ? 0.0d : emaMs / baselineMs; }
        public String summary() {
            return String.format(Locale.ROOT,
                    "baselineMs=%.3f emaMs=%.3f emaRatio=%.3f targetMs=%.3f bad=%d/%d badRatio=%.3f suspensions=%d recoveryMs=%d hard=%s bursts=%d burstMs=%d burstWaitMs=%d burstPasses=%d generatorBursts=%d generatorBurstMs=%d generatorBurstWaitMs=%d generatorKokoroWaitMs=%d generatorActiveMs=%d generatorWaitRatio=%.3f generatorBurstPasses=%d generatorCurrentMs=%d generatorInterval=%d generatorBestMs=%d generatorBestInterval=%d generatorLastWindowWaitRatio=%.3f generatorTune=%s generatorPhase=%s generatorTuneAdjustments=%d generatorTuneWindows=%d healthyWindows=%d pressureWindows=%d stableWindows=%d rollbacks=%d generatorActive=%d certification=%s maxTokenMs=%.3f",
                    baselineMs, emaMs, emaRatio(), targetMs, badTokens, measuredTokens, badRatio(),
                    recoverySuspensions, requestedRecoveryMillis(), hardTailSuspend,
                    burstGrants, requestedBurstMillis(), llamaBurstWaitMillis(),
                    burstCheckpointPasses, generatorBurstGrants, generatorRequestedBurstMillis(),
                    generatorLlamaBurstWaitMillis(), generatorKokoroWaitMillis(), generatorActiveMillis(), generatorWaitRatio,
                    generatorBurstCheckpointPasses, generatorCurrentBurstMs, generatorCurrentIntervalTokens,
                    generatorBestBurstMs, generatorBestIntervalTokens, generatorLastWindowWaitRatio, generatorTuneState,
                    generatorCalibrationPhase, generatorTuneAdjustments, generatorTuneWindows, generatorHealthyWindows,
                    generatorPressureWindows, generatorStableWindows, generatorRollbacks, generatorActive, certification, maxTokenMs);
        }
    }

    public static final class DecodeSession implements AutoCloseable {
        private static final DecodeSession DISABLED = new DecodeSession(false);
        private final boolean active;
        private final AtomicBoolean closed = new AtomicBoolean(false);
        private DecodeSession(boolean active) { this.active = active; }
        @Override public void close() {
            if (active && closed.compareAndSet(false, true)) endDecodeSession();
        }
    }
}
