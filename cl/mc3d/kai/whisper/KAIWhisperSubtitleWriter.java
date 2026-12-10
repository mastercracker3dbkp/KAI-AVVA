package cl.mc3d.kai.whisper;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

/** Writes KAI-Whisper timestamp cues as broadly compatible UTF-8 SRT or WebVTT. */
public final class KAIWhisperSubtitleWriter {
    private KAIWhisperSubtitleWriter() {}

    public enum Format {
        SRT("srt"), VTT("vtt");
        public final String extension;
        Format(String extension) { this.extension=extension; }
        public static Format fromString(String value) {
            return value!=null && value.trim().equalsIgnoreCase("VTT") ? VTT : SRT;
        }
    }

    public static Path defaultPath(File audio, Format format) {
        String name=audio.getName();
        int dot=name.lastIndexOf('.');
        String base=dot>0?name.substring(0,dot):name;
        Path parent=audio.toPath().toAbsolutePath().getParent();
        return parent.resolve(base+"."+format.extension);
    }

    public static Path write(File audio, List<KAIWhisperSubtitleCue> cues, Format format) throws IOException {
        Path out=defaultPath(audio,format);
        StringBuilder sb=new StringBuilder(Math.max(128,cues.size()*96));
        if(format==Format.VTT) sb.append("WEBVTT\n\n");
        int index=1;
        for(KAIWhisperSubtitleCue cue:cues) {
            if(cue==null || cue.text==null || cue.text.trim().isEmpty()) continue;
            double start=Math.max(0.0,cue.startSeconds);
            double end=Math.max(start+0.001,cue.endSeconds);
            if(format==Format.SRT) sb.append(index++).append('\n');
            sb.append(formatTime(start,format)).append(" --> ").append(formatTime(end,format)).append('\n');
            sb.append(cue.text.trim()).append("\n\n");
        }
        Files.writeString(out,sb.toString(),StandardCharsets.UTF_8);
        System.out.printf(Locale.ROOT,"[KAI-WHISPER-SUBTITLE] PASS format=%s cues=%d path=%s charset=UTF-8%n",
                format,cues.size(),out);
        return out;
    }

    static String formatTime(double seconds, Format format) {
        long ms=Math.max(0L,Math.round(seconds*1000.0));
        long h=ms/3_600_000L; ms%=3_600_000L;
        long m=ms/60_000L; ms%=60_000L;
        long s=ms/1000L; long milli=ms%1000L;
        char sep=format==Format.SRT?',':'.';
        return String.format(Locale.ROOT,"%02d:%02d:%02d%c%03d",h,m,s,sep,milli);
    }
}
