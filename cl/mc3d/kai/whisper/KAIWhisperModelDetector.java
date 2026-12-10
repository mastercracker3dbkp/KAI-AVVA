package cl.mc3d.kai.whisper;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;

/** Detects KAI model container families before dispatching to a loader. */
public final class KAIWhisperModelDetector {
    public enum Kind { GGUF, WHISPER_GGML, UNKNOWN }
    private KAIWhisperModelDetector() {}

    public static Kind detect(Path path) throws IOException {
        if (path == null || !Files.isRegularFile(path)) return Kind.UNKNOWN;
        byte[] b = new byte[4];
        try (InputStream in = Files.newInputStream(path)) {
            int n = in.read(b);
            if (n != 4) return Kind.UNKNOWN;
        }
        if (b[0] == 'G' && b[1] == 'G' && b[2] == 'U' && b[3] == 'F') return Kind.GGUF;
        // whisper.cpp legacy ggml models store uint32 little-endian 0x67676d6c,
        // which appears as ASCII "lmgg" in file byte order.
        if ((b[0] & 0xff) == 0x6c && (b[1] & 0xff) == 0x6d && (b[2] & 0xff) == 0x67 && (b[3] & 0xff) == 0x67) {
            return Kind.WHISPER_GGML;
        }
        return Kind.UNKNOWN;
    }

    public static String magicHex(Path path) throws IOException {
        byte[] b = new byte[4];
        try (InputStream in = Files.newInputStream(path)) {
            int n = in.read(b);
            if (n != 4) return "<short>";
        }
        return String.format("%02x%02x%02x%02x", b[0] & 0xff, b[1] & 0xff, b[2] & 0xff, b[3] & 0xff);
    }
}
