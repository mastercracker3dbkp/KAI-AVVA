package cl.mc3d.kai.kokoro;

import java.time.OffsetDateTime;

/** Uniform ISO-8601 timestamped Kokoro runtime trace. */
final class KAIKokoroLog {
    private KAIKokoroLog() {}
    static void out(String tag,String message){
        System.out.println(tag+" ts="+OffsetDateTime.now()+" "+message);
    }
}
