package cl.mc3d.kai.whisper;

import java.util.Locale;

/** One absolute KAI-Whisper subtitle cue in seconds. */
public final class KAIWhisperSubtitleCue {
    public final double startSeconds, endSeconds;
    public final String text;
    public KAIWhisperSubtitleCue(double startSeconds,double endSeconds,String text) {
        this.startSeconds=startSeconds; this.endSeconds=endSeconds; this.text=text==null?"":text.trim();
    }
    @Override public String toString() {
        return String.format(Locale.ROOT,"%.3f --> %.3f %s",startSeconds,endSeconds,text);
    }
}
