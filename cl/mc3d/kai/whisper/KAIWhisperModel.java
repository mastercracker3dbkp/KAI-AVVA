package cl.mc3d.kai.whisper;

import java.nio.ByteBuffer;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.concurrent.atomic.AtomicBoolean;
import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Parsed, lazy, memory-mapped whisper.cpp legacy ggml model. */
public final class KAIWhisperModel implements AutoCloseable {
    public static final class HParams {
        public final int nVocab, nAudioCtx, nAudioState, nAudioHead, nAudioLayer;
        public final int nTextCtx, nTextState, nTextHead, nTextLayer, nMels;
        public final int rawFtype, quantVersion, ftype;
        HParams(int[] h) {
            nVocab=h[0]; nAudioCtx=h[1]; nAudioState=h[2]; nAudioHead=h[3]; nAudioLayer=h[4];
            nTextCtx=h[5]; nTextState=h[6]; nTextHead=h[7]; nTextLayer=h[8]; nMels=h[9]; rawFtype=h[10];
            quantVersion = rawFtype / 1000;
            ftype = rawFtype % 1000;
        }
        public String family() {
            return switch (nAudioLayer) { case 4 -> "tiny"; case 6 -> "base"; case 12 -> "small"; case 24 -> "medium"; case 32 -> "large"; default -> "custom"; };
        }
    }

    public final Path path;
    public final HParams hparams;
    public final int filterMels, filterFft;
    public final float[] melFilters;
    public final List<byte[]> vocabulary;
    public final Map<String,KAIWhisperTensor> tensors;
    final ByteBuffer mappedStorage;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    KAIWhisperModel(Path path, HParams hparams, int filterMels, int filterFft, float[] melFilters,
                    List<byte[]> vocabulary, LinkedHashMap<String,KAIWhisperTensor> tensors, ByteBuffer mappedStorage) {
        this.path=path; this.hparams=hparams; this.filterMels=filterMels; this.filterFft=filterFft;
        this.melFilters=melFilters; this.vocabulary=Collections.unmodifiableList(vocabulary);
        this.tensors=Collections.unmodifiableMap(tensors); this.mappedStorage=mappedStorage;
    }

    public KAIWhisperTokenizer tokenizer() {
        return KAIWhisperTokenizer.fromEmbeddedVocabulary(vocabulary, hparams.nVocab);
    }

    /** Core tensor names expected by classic OpenAI Whisper ggml conversions. */
    public int missingCoreTensorCount() {
        String[] core = {"encoder.conv1.weight","encoder.conv1.bias","encoder.conv2.weight","encoder.conv2.bias",
                "encoder.positional_embedding","encoder.ln_post.weight","encoder.ln_post.bias",
                "decoder.token_embedding.weight","decoder.positional_embedding","decoder.ln.weight","decoder.ln.bias"};
        int n=0; for(String k:core) if(!tensors.containsKey(k)) n++;
        return n;
    }

    public KAIWhisperTensor tensor(String name) {
        KAIWhisperTensor t = tensors.get(name);
        if (t == null) throw new IllegalArgumentException("Whisper tensor not found: " + name);
        return t;
    }
    public KAIWhisperTensor tensorOrNull(String name) { return tensors.get(name); }

    public String summary() {
        long q42=0,f16=0,f32=0,bytes=0;
        for (KAIWhisperTensor t:tensors.values()) { bytes += t.byteLength; if(t.type==KAIWhisperTensorType.Q4_2)q42++; else if(t.type==KAIWhisperTensorType.F16)f16++; else if(t.type==KAIWhisperTensorType.F32)f32++; }
        return String.format(Locale.ROOT,
                "family=%s vocab=%d audioCtx=%d audioState=%d audioHead=%d audioLayers=%d textCtx=%d textState=%d textHead=%d textLayers=%d mels=%d ftype=%d(qntvr=%d) tensors=%d Q4_2=%d F16=%d F32=%d tensorBytes=%.1fMiB",
                hparams.family(),hparams.nVocab,hparams.nAudioCtx,hparams.nAudioState,hparams.nAudioHead,hparams.nAudioLayer,
                hparams.nTextCtx,hparams.nTextState,hparams.nTextHead,hparams.nTextLayer,hparams.nMels,hparams.ftype,hparams.quantVersion,
                tensors.size(),q42,f16,f32,bytes/(1024.0*1024.0));
    }
    public boolean isClosed() { return closed.get(); }

    /** Deterministically releases the mmap on eviction when the JDK exposes Unsafe.invokeCleaner. */
    @Override public void close() {
        if (!closed.compareAndSet(false, true)) return;
        try {
            Class<?> unsafeClass = Class.forName("sun.misc.Unsafe");
            Field f = unsafeClass.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            Object unsafe = f.get(null);
            Method invokeCleaner = unsafeClass.getMethod("invokeCleaner", ByteBuffer.class);
            invokeCleaner.invoke(unsafe, mappedStorage);
            System.out.println("[KAI-WHISPER-RESIDENCY] stage=MMAP_RELEASED path=" + path);
        } catch (Throwable failure) {
            // The model is already detached from KAI; GC remains the portable fallback.
            System.out.println("[KAI-WHISPER-RESIDENCY] stage=MMAP_RELEASE_DEFERRED path=" + path
                    + " reason=" + failure.getClass().getSimpleName());
        }
    }

}
