package cl.mc3d.kai.whisper;

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;

/** Parser for the classic whisper.cpp single-file ggml model container. */
public final class KAIWhisperGGMLLoader {
    public static final int MAGIC = 0x67676d6c;
    private KAIWhisperGGMLLoader() {}

    public static KAIWhisperModel load(Path path) throws IOException {
        long size;
        MappedByteBuffer map;
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            size = ch.size();
            if (size > Integer.MAX_VALUE) throw new IOException("Legacy Whisper GGML file exceeds 2GiB ByteBuffer mapping path: " + size);
            map = ch.map(FileChannel.MapMode.READ_ONLY, 0, size);
        }
        map.order(ByteOrder.LITTLE_ENDIAN);
        Cursor c = new Cursor(map);
        int magic = c.i32();
        if (magic != MAGIC) throw new IOException(String.format("Invalid Whisper GGML magic: %08x", magic));

        int[] hp = new int[11];
        for (int i=0;i<hp.length;i++) hp[i]=c.i32();
        KAIWhisperModel.HParams hparams = new KAIWhisperModel.HParams(hp);
        validate(hparams);

        int filterMels = c.i32();
        int filterFft = c.i32();
        long nFilter = (long) filterMels * filterFft;
        if (filterMels <= 0 || filterMels > 256 || filterFft <= 0 || filterFft > 4096 || nFilter > 1_000_000L) {
            throw new IOException("Invalid Whisper mel filter dimensions: " + filterMels + "x" + filterFft);
        }
        float[] filters = new float[(int)nFilter];
        for (int i=0;i<filters.length;i++) filters[i]=c.f32();

        int nVocabFile = c.i32();
        if (nVocabFile <= 0 || nVocabFile > hparams.nVocab) throw new IOException("Invalid Whisper vocab count: " + nVocabFile + " model=" + hparams.nVocab);
        List<byte[]> vocab = new ArrayList<>(nVocabFile);
        for (int i=0;i<nVocabFile;i++) {
            int len = c.i32();
            if (len < 0 || len > 1_048_576) throw new IOException("Invalid Whisper token length at " + i + ": " + len);
            vocab.add(c.bytes(len));
        }

        LinkedHashMap<String,KAIWhisperTensor> tensors = new LinkedHashMap<>();
        while (c.remaining() > 0) {
            if (c.remaining() < 12) {
                // tolerate zero tail padding only
                byte[] tail = c.bytes(c.remaining());
                boolean zero=true; for(byte b:tail) if(b!=0){zero=false;break;}
                if (!zero) throw new IOException("Trailing nonzero bytes after Whisper tensors: " + tail.length);
                break;
            }
            int nDims = c.i32();
            int nameLen = c.i32();
            int typeId = c.i32();
            if (nDims <= 0 || nDims > 4 || nameLen <= 0 || nameLen > 4096) {
                throw new IOException("Invalid Whisper tensor header at offset " + (c.position()-12) + ": dims="+nDims+" nameLen="+nameLen+" type="+typeId);
            }
            int[] ne = new int[nDims];
            long elements=1;
            for(int d=0;d<nDims;d++) { ne[d]=c.i32(); if(ne[d]<=0)throw new IOException("Invalid tensor dimension"); elements=Math.multiplyExact(elements,ne[d]); }
            String name = new String(c.bytes(nameLen), StandardCharsets.UTF_8);
            KAIWhisperTensorType type = KAIWhisperTensorType.fromId(typeId);
            if (type == KAIWhisperTensorType.UNKNOWN) throw new IOException("Unsupported legacy GGML tensor type id="+typeId+" tensor="+name+" ne="+Arrays.toString(ne));
            long bytes;
            try { bytes=type.byteSize(elements); }
            catch (IllegalArgumentException ex) { throw new IOException("Cannot size tensor "+name+" type="+type+" ne="+Arrays.toString(ne), ex); }
            long dataOffset=c.position();
            if (bytes > c.remaining()) throw new EOFException("Tensor payload exceeds file: "+name+" need="+bytes+" remaining="+c.remaining());
            KAIWhisperTensor tensor = new KAIWhisperTensor(name,ne,type,dataOffset,bytes,map);
            if (tensors.put(name,tensor)!=null) throw new IOException("Duplicate Whisper tensor: "+name);
            c.skip(bytes);
        }
        if (tensors.isEmpty()) throw new IOException("Whisper GGML contained no tensors");
        return new KAIWhisperModel(path,hparams,filterMels,filterFft,filters,vocab,tensors,map);
    }

    private static void validate(KAIWhisperModel.HParams h) throws IOException {
        if (h.nVocab < 1000 || h.nVocab > 1_000_000) throw new IOException("Invalid n_vocab="+h.nVocab);
        if (h.nAudioCtx <= 0 || h.nAudioCtx > 100000 || h.nTextCtx <= 0 || h.nTextCtx > 100000) throw new IOException("Invalid context dimensions");
        if (h.nAudioState <= 0 || h.nAudioState != h.nTextState) throw new IOException("Invalid/unequal audio/text state: "+h.nAudioState+"/"+h.nTextState);
        if (h.nAudioLayer <= 0 || h.nTextLayer <= 0 || h.nAudioHead <= 0 || h.nTextHead <= 0) throw new IOException("Invalid Whisper transformer dimensions");
        if (h.nMels != 80 && h.nMels != 128) throw new IOException("Unsupported Whisper n_mels="+h.nMels);
    }

    private static final class Cursor {
        final ByteBuffer b;
        Cursor(ByteBuffer b){this.b=b.order(ByteOrder.LITTLE_ENDIAN);}
        int position(){return b.position();}
        int remaining(){return b.remaining();}
        int i32() throws EOFException { need(4); return b.getInt(); }
        float f32() throws EOFException { need(4); return b.getFloat(); }
        byte[] bytes(int n) throws EOFException { need(n); byte[] x=new byte[n]; b.get(x); return x; }
        void skip(long n) throws EOFException { if(n<0||n>Integer.MAX_VALUE)throw new EOFException("skip overflow"); need((int)n); b.position(b.position()+(int)n); }
        void need(int n) throws EOFException { if(n<0||b.remaining()<n)throw new EOFException("Unexpected EOF: need="+n+" remaining="+b.remaining()); }
    }
}
