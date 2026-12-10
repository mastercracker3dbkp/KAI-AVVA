package cl.mc3d.kai.whisper;

import java.io.File;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Collections;
import java.util.Locale;
import java.util.Map;
import java.util.function.Consumer;

/** V6.32.0 Whisper transcription with timestamp-adaptive subtitles and CUDA MHA. */
public final class KAIWhisperTranscriber {
    private KAIWhisperTranscriber() {}

    public static final class Result {
        public final String text, language, backend;
        public final int encoderFrames, generatedTokens;
        public final int segmentCount;
        public final double audioDurationSeconds, segmentOverlapSeconds;
        public final double frontendMs, encoderMs, crossKvMs, decodeMs, totalMs;
        public final List<KAIWhisperSubtitleCue> subtitleCues;

        Result(String text,String language,String backend,int encoderFrames,int generatedTokens,
               int segmentCount,double audioDurationSeconds,double segmentOverlapSeconds,
               double frontendMs,double encoderMs,double crossKvMs,double decodeMs,double totalMs,
               List<KAIWhisperSubtitleCue> subtitleCues) {
            this.text=text; this.language=language; this.backend=backend; this.encoderFrames=encoderFrames;
            this.generatedTokens=generatedTokens; this.segmentCount=segmentCount;
            this.audioDurationSeconds=audioDurationSeconds; this.segmentOverlapSeconds=segmentOverlapSeconds;
            this.frontendMs=frontendMs; this.encoderMs=encoderMs; this.crossKvMs=crossKvMs;
            this.decodeMs=decodeMs; this.totalMs=totalMs;
            this.subtitleCues=Collections.unmodifiableList(new ArrayList<>(subtitleCues));
        }
        public String summary() {
            return String.format(Locale.ROOT,
                    "language=%s segments=%d duration=%.3fs overlap=%.3fs encoderFrames=%d tokens=%d subtitleCues=%d backend=%s frontend=%.1fms encoder=%.1fms crossKV=%.1fms decode=%.1fms total=%.1fms",
                    language,segmentCount,audioDurationSeconds,segmentOverlapSeconds,encoderFrames,generatedTokens,subtitleCues.size(),
                    backend,frontendMs,encoderMs,crossKvMs,decodeMs,totalMs);
        }
    }

    private static final class SegmentResult {
        final String text, language;
        final int[] tokenIds;
        final int encoderFrames;
        final double frontendMs, encoderMs, crossKvMs, decodeMs;
        final double consumedSeconds;
        final List<KAIWhisperSubtitleCue> subtitleCues;

        SegmentResult(String text,String language,int[] tokenIds,int encoderFrames,
                      double frontendMs,double encoderMs,double crossKvMs,double decodeMs,
                      double consumedSeconds,List<KAIWhisperSubtitleCue> subtitleCues) {
            this.text=text; this.language=language; this.tokenIds=tokenIds; this.encoderFrames=encoderFrames;
            this.frontendMs=frontendMs; this.encoderMs=encoderMs; this.crossKvMs=crossKvMs; this.decodeMs=decodeMs;
            this.consumedSeconds=consumedSeconds; this.subtitleCues=subtitleCues;
        }
    }

    public static Result transcribe(File audio,KAIWhisperModel model,Consumer<String> progress) throws Exception {
        return transcribe(audio,model,false,progress);
    }

    public static Result transcribe(File audio,KAIWhisperModel model,boolean generateSubtitles,Consumer<String> progress) throws Exception {
        if(audio==null||!audio.isFile()) throw new IllegalArgumentException("Whisper audio file missing");
        if(model==null) throw new IllegalArgumentException("Whisper model missing");
        Consumer<String> log=progress==null?s->{}:progress;
        long all0=System.nanoTime();

        KAIWhisperAudioReader.AudioInfo info=KAIWhisperAudioReader.probe(audio);
        double duration=info.durationSeconds;
        if(!(duration>0.0) || !Double.isFinite(duration)) {
            // WAV normally exposes frame length. Keep a compatibility fallback
            // for unusual JavaSound providers where the length is unknown.
            KAIWhisperAudioReader.AudioData full=KAIWhisperAudioReader.readMonoFloat(audio);
            duration=full.mono.length/(double)Math.max(1.0f,full.sampleRate);
        }
        List<KAIWhisperSegmenter.Segment> fixedPlan=KAIWhisperSegmenter.plan(duration);
        if(fixedPlan.isEmpty()) throw new IllegalArgumentException("Whisper audio is empty");
        double configuredOverlap=generateSubtitles ? KAIWhisperSegmenter.configuredOverlapSeconds()
                : (fixedPlan.size()>1 ? KAIWhisperSegmenter.configuredOverlapSeconds() : 0.0);
        List<KAIWhisperSegmenter.Segment> segments=new ArrayList<>();
        if(generateSubtitles) {
            double firstEnd=Math.min(duration,KAIWhisperSegmenter.configuredSegmentSeconds());
            segments.add(new KAIWhisperSegmenter.Segment(0,0.0,firstEnd));
            System.out.printf(Locale.ROOT,
                    "[KAI-WHISPER-LONGFORM] duration=%.3fs segments=ADAPTIVE estimated=%d segment.max=%.3fs overlap=%.3fs advance=LAST_CONSUMED_TIMESTAMP_MINUS_OVERLAP streamingRead=true sharedProjectionEngine=true%n",
                    duration,fixedPlan.size(),(double)KAIWhisperConstants.CHUNK_SECONDS,configuredOverlap);
            log.accept(duration<=KAIWhisperSegmenter.configuredSegmentSeconds()+1e-9
                    ? "Whisper: one adaptive subtitle window" : "Whisper long-form subtitles: adaptive timestamp windows");
        } else {
            segments.addAll(fixedPlan);
            System.out.printf(Locale.ROOT,
                    "[KAI-WHISPER-LONGFORM] duration=%.3fs segments=%d segment.max=%.3fs overlap=%.3fs streamingRead=true sharedProjectionEngine=true%n",
                    duration,segments.size(),(double)KAIWhisperConstants.CHUNK_SECONDS,configuredOverlap);
            log.accept(segments.size()==1 ? "Whisper: one 30 s window" : "Whisper long-form: "+segments.size()+" windows");
        }

        String mergedText="";
        int[] previousSegmentIds=null;
        int mergedTokenCount=0;
        int totalEncoderFrames=0;
        double frontendMs=0,encoderMs=0,crossKvMs=0,decodeMs=0;
        Map<String,Integer> languages=new LinkedHashMap<>();
        KAIWhisperTokenizer tokenizer=model.tokenizer();
        List<KAIWhisperSubtitleCue> mergedCues=new ArrayList<>();
        double previousConsumedEnd=0.0;

        try(KAIWhisperProjectionEngine engine=new KAIWhisperHybridProjectionEngine()) {
            for(int i=0;i<segments.size();i++) {
                if(generateSubtitles && i>100000) throw new IllegalStateException("Whisper adaptive subtitle segmentation safety limit");
                KAIWhisperSegmenter.Segment segment=segments.get(i);
                int human=i+1;
                String totalLabel=generateSubtitles?"ADAPTIVE":Integer.toString(segments.size());
                String stableBefore=mergedText;
                System.out.printf(Locale.ROOT,
                        "[KAI-WHISPER-SEGMENT] BEGIN index=%d/%s start=%.3fs end=%.3fs duration=%.3fs%n",
                        human,totalLabel,segment.startSeconds,segment.endSeconds,segment.durationSeconds);

                Consumer<String> segmentProgress=msg -> {
                    if(msg.startsWith("Whisper: ")) {
                        String partial=msg.substring("Whisper: ".length());
                        KAIWhisperSegmenter.MergeResult preview=KAIWhisperSegmenter.mergeOverlapText(stableBefore,partial);
                        log.accept("Whisper: "+preview.text);
                    } else {
                        log.accept("Segment "+human+"/"+totalLabel+" · "+msg);
                    }
                };

                SegmentResult sr=transcribeSegment(audio,model,engine,segment,generateSubtitles,segmentProgress);
                languages.merge(sr.language,1,Integer::sum);
                frontendMs+=sr.frontendMs;
                encoderMs+=sr.encoderMs;
                crossKvMs+=sr.crossKvMs;
                decodeMs+=sr.decodeMs;
                totalEncoderFrames+=sr.encoderFrames;

                int tokenOverlap=previousSegmentIds==null?0:longestTokenOverlap(previousSegmentIds,sr.tokenIds,96);
                int duplicateWords=0;
                if(mergedText.isEmpty()) {
                    mergedText=sr.text.trim();
                    mergedTokenCount=sr.tokenIds.length;
                } else if(tokenOverlap>=2) {
                    int[] remainder=slice(sr.tokenIds,tokenOverlap,sr.tokenIds.length);
                    String contribution=tokenizer.decodeTextOnly(remainder).trim();
                    mergedText=appendText(mergedText,contribution);
                    mergedTokenCount+=Math.max(0,sr.tokenIds.length-tokenOverlap);
                } else {
                    KAIWhisperSegmenter.MergeResult merge=KAIWhisperSegmenter.mergeOverlapText(mergedText,sr.text);
                    mergedText=merge.text;
                    duplicateWords=merge.duplicateWords;
                    mergedTokenCount+=sr.tokenIds.length;
                }
                previousSegmentIds=sr.tokenIds;
                if(generateSubtitles) {
                    mergeSubtitleCues(mergedCues,sr.subtitleCues,i==0?0.0:previousConsumedEnd);
                    double consumedEnd=Math.min(duration,segment.startSeconds+Math.min(segment.durationSeconds,Math.max(0.0,sr.consumedSeconds)));
                    System.out.printf(Locale.ROOT,"[KAI-WHISPER-SUBTITLE] segment=%d cues=%d mergedCues=%d offset=%.3fs consumed=%.3fs consumedEnd=%.3fs%n",
                            segment.index,sr.subtitleCues.size(),mergedCues.size(),segment.startSeconds,sr.consumedSeconds,consumedEnd);
                    previousConsumedEnd=consumedEnd;
                    boolean tailComplete=KAIWhisperSegmenter.adaptiveSubtitleTailComplete(
                            segment.endSeconds,duration,consumedEnd,configuredOverlap);
                    if(tailComplete) {
                        System.out.printf(Locale.ROOT,
                                "[KAI-WHISPER-TAIL-COMPLETE] segment=%d windowEnd=%.3fs consumedEnd=%.3fs audioEnd=%.3fs residual=%.3fs overlap=%.3fs action=STOP_EOF_NO_MICROSEGMENTS%n",
                                segment.index,segment.endSeconds,consumedEnd,duration,Math.max(0.0,duration-consumedEnd),configuredOverlap);
                    } else if(consumedEnd < duration-0.005) {
                        double nextStart=KAIWhisperSegmenter.nextAdaptiveSubtitleStart(
                                segment.startSeconds,sr.consumedSeconds,segment.durationSeconds,configuredOverlap);
                        nextStart=Math.min(duration,Math.max(segment.startSeconds+0.005,nextStart));
                        double nextEnd=Math.min(duration,nextStart+KAIWhisperSegmenter.configuredSegmentSeconds());
                        if(nextEnd<=nextStart+0.001) break;
                        KAIWhisperSegmenter.Segment nextSegment=new KAIWhisperSegmenter.Segment(segments.size(),nextStart,nextEnd);
                        segments.add(nextSegment);
                        System.out.printf(Locale.ROOT,
                                "[KAI-WHISPER-ADVANCE] fromSegment=%d windowStart=%.3fs consumed=%.3fs consumedEnd=%.3fs overlap=%.3fs nextStart=%.3fs nextEnd=%.3fs%n",
                                segment.index,segment.startSeconds,sr.consumedSeconds,consumedEnd,configuredOverlap,nextStart,nextEnd);
                    }
                }

                System.out.printf(Locale.ROOT,
                        "[KAI-WHISPER-SEGMENT] PASS index=%d/%s language=%s encoderFrames=%d tokens=%d tokenOverlap=%d duplicateWords=%d text=%s%n",
                        human,totalLabel,sr.language,sr.encoderFrames,sr.tokenIds.length,tokenOverlap,duplicateWords,sanitize(sr.text));
                System.out.printf(Locale.ROOT,
                        "[KAI-WHISPER-MERGE] index=%d/%s mergedChars=%d mergedText=%s%n",
                        human,totalLabel,mergedText.length(),sanitize(mergedText));
                log.accept("Whisper: "+mergedText);
            }

            double total=(System.nanoTime()-all0)/1e6;
            String language=dominantLanguage(languages);
            String backend=engine.metrics();
            System.out.println("[KAI-WHISPER-TRANSCRIBE] PASS text="+sanitize(mergedText)+" "+backend);
            return new Result(mergedText.trim(),language,backend,totalEncoderFrames,mergedTokenCount,
                    segments.size(),duration,configuredOverlap,frontendMs,encoderMs,crossKvMs,decodeMs,total,mergedCues);
        }
    }

    private static SegmentResult transcribeSegment(File audio,KAIWhisperModel model,KAIWhisperProjectionEngine engine,
                                                   KAIWhisperSegmenter.Segment segment,boolean generateSubtitles,Consumer<String> log) throws Exception {
        log.accept("Frontend PCM -> 16 kHz -> Log-Mel...");
        KAIWhisperFrontend.Result front=KAIWhisperFrontend.processTranscriptionWindow(
                audio,model,segment.startSeconds,segment.durationSeconds);
        int contentSamples=Math.min(front.audio16k.length,KAIWhisperConstants.N_SAMPLES);
        if(contentSamples<=0) return new SegmentResult("","en",new int[0],0,front.totalMs(),0,0,0,segment.durationSeconds,List.of());
        int contentEncodedFrames=Math.max(1,Math.min(model.hparams.nAudioCtx,
                (contentSamples + KAIWhisperConstants.N_AUDIO_TOKEN_SAMPLES - 1) / KAIWhisperConstants.N_AUDIO_TOKEN_SAMPLES));
        boolean fullAudioContext=Boolean.getBoolean("kai.whisper.fullAudioContext");
        int silenceTail=Math.max(0,Integer.getInteger("kai.whisper.silenceTailFrames",128));
        int runtimeEncodedFrames=fullAudioContext ? model.hparams.nAudioCtx
                : Math.min(model.hparams.nAudioCtx,contentEncodedFrames+silenceTail);
        System.out.printf(Locale.ROOT,
                "[KAI-WHISPER-CONTEXT] segment=%d start=%.3fs contentSamples=%d contentFrames=%d melFrames=%d silenceTailFrames=%d encoderFrames=%d/%d policy=%s%n",
                segment.index,segment.startSeconds,contentSamples,contentEncodedFrames,front.frames(),silenceTail,runtimeEncodedFrames,
                model.hparams.nAudioCtx,fullAudioContext?"FULL_30S":"REAL_PLUS_PADDED_SILENCE_TAIL");
        log.accept("Encoder: "+runtimeEncodedFrames+" audio frames...");

        long e0=System.nanoTime();
        float[][] encoded=KAIWhisperEncoderReference.encode(model,front.logMel,runtimeEncodedFrames,engine,false,log);
        long e1=System.nanoTime();

        log.accept("Decoder cross-attention cache...");
        long c0=System.nanoTime();
        try(KAIWhisperDecoderReference decoder=new KAIWhisperDecoderReference(model,encoded,engine,log)) {
        long c1=System.nanoTime();
        KAIWhisperTokenizer tok=model.tokenizer();

        log.accept("Detecting language...");
        String language=detectLanguage(decoder,tok);
        log.accept("Language: "+language+" · decoding...");

        decoder.resetSelfCache();
        int[] prefix=tok.initialSequence(tok.numLanguages()>0?language:null,"transcribe",!generateSubtitles);
        int pos=0;
        float[] logits=null;
        for(int i=0;i<prefix.length;i++) logits=decoder.forwardToken(prefix[i],pos++,i==prefix.length-1);

        KAIWhisperDecodePolicy.Budget budget=KAIWhisperDecodePolicy.resolve(generateSubtitles,model.hparams.nTextCtx,pos);
        int maxNew=budget.maxNewTokens;
        System.out.printf(Locale.ROOT,
                "[KAI-WHISPER-DECODE-CONTEXT] segment=%d mode=%s textCtx=%d prefixTokens=%d available=%d maxNew=%d source=%s%n",
                segment.index,generateSubtitles?"SUBTITLES":"TEXT",model.hparams.nTextCtx,pos,
                budget.availableTokens,maxNew,budget.source);
        List<Integer> generated=new ArrayList<>();
        List<Integer> textGenerated=new ArrayList<>();
        boolean repeatGuard=Boolean.parseBoolean(System.getProperty("kai.whisper.repeatGuard","true"));
        boolean endedByEot=false;
        boolean endedByRepeatGuard=false;
        boolean endedByAudioBoundary=false;
        int stepsExecuted=0;
        long d0=System.nanoTime();
        int maxTimestampToken=tok.timestampBegin()+Math.max(0,(int)Math.floor(segment.durationSeconds/0.02+1e-9));
        for(int step=0;step<maxNew;step++) {
            stepsExecuted=step+1;
            boolean textSinceLastTimestamp=generateSubtitles && hasTextSinceLastTimestamp(generated,tok);
            int next=generateSubtitles ? KAIWhisperTimestampRules.select(logits,tok,generated,step==0,maxTimestampToken) : greedyTextOrEot(logits,tok.eot());
            if(next==tok.eot()) {
                endedByEot=true;
                System.out.printf(Locale.ROOT,"[KAI-WHISPER-DECODE] segment=%d EOT step=%d position=%d logit=%.7f%n",
                        segment.index,step,pos,logits[tok.eot()]);
                break;
            }
            if(!tok.isTimestamp(next)) {
                RepeatCycle cycle=repeatGuard?detectImmediateRepeat(textGenerated,next,tok):null;
                if(cycle!=null) {
                    int rollback=Math.max(0,cycle.length-1);
                    for(int r=0;r<rollback && !textGenerated.isEmpty();r++) textGenerated.remove(textGenerated.size()-1);
                    endedByRepeatGuard=true;
                    System.out.printf(Locale.ROOT,
                            "[KAI-WHISPER-REPEAT-GUARD] segment=%d step=%d cycleTokens=%d rollback=%d eotLogit=%.7f nextToken=%d nextLogit=%.7f text=%s action=FORCE_EOT_KEEP_FIRST%n",
                            segment.index,step,cycle.length,rollback,logits[tok.eot()],next,logits[next],sanitize(cycle.text));
                    break;
                }
                textGenerated.add(next);
            }
            generated.add(next);
            int[] textIds=toIntArray(textGenerated);
            String partial=tok.decodeTextOnly(textIds);
            if(tok.isTimestamp(next)) {
                System.out.printf(Locale.ROOT,"[KAI-WHISPER-TIMESTAMP] segment=%d step=%d token=%d time=%.3fs text=%s%n",
                        segment.index,step,next,timestampSeconds(tok,next),sanitize(partial));
            } else {
                System.out.println("[KAI-WHISPER-DECODE] segment="+segment.index+" step="+step+" token="+next+" text="+sanitize(partial));
            }
            if(generateSubtitles && tok.isTimestamp(next) && textSinceLastTimestamp
                    && timestampSeconds(tok,next)>=Math.max(0.0,segment.durationSeconds-0.021)) {
                endedByAudioBoundary=true;
                System.out.printf(Locale.ROOT,
                        "[KAI-WHISPER-AUDIO-BOUNDARY] segment=%d step=%d timestamp=%.3fs duration=%.3fs action=CLOSE_CUE_STOP%n",
                        segment.index,step,timestampSeconds(tok,next),segment.durationSeconds);
                break;
            }
            if((step&3)==3 || step==0) log.accept("Whisper: "+partial);
            logits=decoder.forwardToken(next,pos++,true);
        }
        long d1=System.nanoTime();
        boolean decodeLimitReached=!endedByEot && !endedByRepeatGuard && !endedByAudioBoundary && stepsExecuted>=maxNew;
        boolean openCue=generateSubtitles && hasOpenSubtitleCue(generated,tok);
        if(decodeLimitReached) {
            System.out.printf(Locale.ROOT,
                    "[KAI-WHISPER-DECODE-LIMIT] segment=%d mode=%s generatedSteps=%d maxNew=%d textCtx=%d openCue=%s action=%s%n",
                    segment.index,generateSubtitles?"SUBTITLES":"TEXT",stepsExecuted,maxNew,model.hparams.nTextCtx,
                    openCue,openCue?"KEEP_PARTIAL_CUE_AND_MARK_INCOMPLETE":"STOP_AT_CONTEXT_LIMIT");
        }
        int[] ids=toIntArray(textGenerated);
        String text=tok.decodeTextOnly(ids).trim();
        List<KAIWhisperSubtitleCue> cues=generateSubtitles ? parseSubtitleCues(generated,tok,segment) : List.of();
        double consumedSeconds=generateSubtitles ? consumedTimestampSeconds(generated,tok,segment.durationSeconds) : segment.durationSeconds;
        System.out.println("[KAI-WHISPER-CUDA-ATTN] decoder.metrics "+decoder.attentionMetrics());
        return new SegmentResult(text,language,ids,encoded.length,front.totalMs(),
                (e1-e0)/1e6,(c1-c0)/1e6,(d1-d0)/1e6,consumedSeconds,cues);
        }
    }

    private static String detectLanguage(KAIWhisperDecoderReference decoder,KAIWhisperTokenizer tok) {
        if(tok.numLanguages()<=0) return "en";
        decoder.resetSelfCache();
        float[] logits=decoder.forwardToken(tok.sot(),0,true);
        int best=0; float bestV=-Float.MAX_VALUE;
        for(int i=0;i<tok.numLanguages();i++) {
            int id=tok.languageTokenByIndex(i);
            if(id<logits.length && logits[id]>bestV) { bestV=logits[id]; best=i; }
        }
        String lang=tok.languageCodeByIndex(best);
        System.out.printf(Locale.ROOT,"[KAI-WHISPER-LANGUAGE] code=%s token=%d logit=%.7f%n",lang,tok.languageTokenByIndex(best),bestV);
        return lang;
    }

    static final class RepeatCycle {
        final int length; final String text;
        RepeatCycle(int length,String text){this.length=length;this.text=text;}
    }

    /** Detects a newly completed adjacent token cycle without penalizing normal history. */
    static RepeatCycle detectImmediateRepeat(List<Integer> generated,int next,KAIWhisperTokenizer tok) {
        int n=generated.size()+1;
        if(n<4) return null;
        int max=Math.min(32,n/2);
        for(int len=2;len<=max;len++) {
            int a0=n-2*len, b0=n-len;
            boolean same=true;
            for(int i=0;i<len;i++) {
                int av=(a0+i==generated.size())?next:generated.get(a0+i);
                int bi=b0+i;
                int bv=(bi==generated.size())?next:generated.get(bi);
                if(av!=bv){same=false;break;}
            }
            if(!same) continue;
            int[] cyc=new int[len];
            for(int i=0;i<len;i++) { int idx=b0+i; cyc[i]=(idx==generated.size())?next:generated.get(idx); }
            String text=tok.decodeTextOnly(cyc).trim();
            if(text.length()>=4 && text.codePoints().anyMatch(Character::isLetterOrDigit)) return new RepeatCycle(len,text);
        }
        return null;
    }


    private static boolean hasTextSinceLastTimestamp(List<Integer> generated,KAIWhisperTokenizer tok) {
        for(int i=generated.size()-1;i>=0;i--) {
            int id=generated.get(i);
            if(tok.isTimestamp(id)) return false;
            if(id<tok.eot()) return true;
        }
        return false;
    }

    private static boolean hasOpenSubtitleCue(List<Integer> generated,KAIWhisperTokenizer tok) {
        boolean textSinceTimestamp=false;
        for(int id:generated) {
            if(tok.isTimestamp(id)) {
                if(textSinceTimestamp) textSinceTimestamp=false;
            } else if(id<tok.eot()) {
                textSinceTimestamp=true;
            }
        }
        return textSinceTimestamp;
    }

    private static double timestampSeconds(KAIWhisperTokenizer tok,int token) {
        return Math.max(0,token-tok.timestampBegin())*0.02;
    }

    private static double consumedTimestampSeconds(List<Integer> generated,KAIWhisperTokenizer tok,double segmentDuration) {
        double max=0.0;
        boolean any=false;
        for(int id:generated) {
            if(tok.isTimestamp(id)) {
                any=true;
                max=Math.max(max,Math.min(segmentDuration,timestampSeconds(tok,id)));
            }
        }
        // A timestamp decoder that produced no forward progress (typically pure
        // silence/EOT) must not stall adaptive long-form iteration. In that
        // case the whole physical window is considered consumed.
        return any && max>0.02 ? max : segmentDuration;
    }

    private static List<KAIWhisperSubtitleCue> parseSubtitleCues(List<Integer> generated,KAIWhisperTokenizer tok,
                                                        KAIWhisperSegmenter.Segment segment) {
        List<KAIWhisperSubtitleCue> out=new ArrayList<>();
        List<Integer> text=new ArrayList<>();
        Double start=null;
        double lastTime=0.0;
        for(int id:generated) {
            if(tok.isTimestamp(id)) {
                double t=Math.min(segment.durationSeconds,timestampSeconds(tok,id));
                lastTime=Math.max(lastTime,t);
                if(start==null) {
                    start=t;
                } else if(!text.isEmpty()) {
                    String cueText=tok.decodeTextOnly(toIntArray(text)).trim();
                    if(!cueText.isEmpty()) out.add(new KAIWhisperSubtitleCue(segment.startSeconds+start,segment.startSeconds+Math.max(start+0.02,t),cueText));
                    text.clear(); start=null;
                } else {
                    // Adjacent end/start timestamps: the second one begins the next phrase.
                    start=t;
                }
            } else if(id<tok.eot()) {
                if(start==null) start=lastTime;
                text.add(id);
            }
        }
        if(!text.isEmpty()) {
            double begin=start==null?lastTime:start;
            double end=Math.max(begin+0.02,Math.min(segment.durationSeconds,Math.max(lastTime,segment.durationSeconds)));
            String cueText=tok.decodeTextOnly(toIntArray(text)).trim();
            if(!cueText.isEmpty()) out.add(new KAIWhisperSubtitleCue(segment.startSeconds+begin,segment.startSeconds+end,cueText));
        }
        return out;
    }

    private static void mergeSubtitleCues(List<KAIWhisperSubtitleCue> target,List<KAIWhisperSubtitleCue> incoming,double previousWindowEnd) {
        for(KAIWhisperSubtitleCue cue:incoming) {
            if(cue.text.isEmpty()) continue;
            double start=cue.startSeconds, end=cue.endSeconds;
            if(previousWindowEnd>0.0) {
                if(end<=previousWindowEnd+0.005) continue; // cue lies entirely inside the overlap already covered
                if(start<previousWindowEnd) start=previousWindowEnd;
            }
            if(!target.isEmpty()) {
                KAIWhisperSubtitleCue last=target.get(target.size()-1);
                if(start<last.endSeconds) start=last.endSeconds;
                String a=normalizeCueText(last.text), b=normalizeCueText(cue.text);
                if(!a.isEmpty() && a.equals(b) && start<=last.endSeconds+0.25) continue;
            }
            if(end>start+0.005) target.add(new KAIWhisperSubtitleCue(start,end,cue.text));
        }
    }

    private static String normalizeCueText(String text) {
        return text==null?"":text.toLowerCase(Locale.ROOT).replaceAll("[^\\p{L}\\p{N}]+"," ").trim();
    }

    /** No-timestamp greedy path: ordinary BPE tokens (<EOT) plus EOT only. */
    private static int greedyTextOrEot(float[] logits,int eot) {
        int limit=Math.min(eot,logits.length-1);
        int best=eot; float bestV=eot<logits.length?logits[eot]:-Float.MAX_VALUE;
        for(int i=0;i<limit;i++) if(logits[i]>bestV){bestV=logits[i];best=i;}
        return best;
    }

    private static int longestTokenOverlap(int[] previous,int[] next,int maxTokens) {
        if(previous==null||next==null) return 0;
        int max=Math.min(maxTokens,Math.min(previous.length,next.length));
        for(int len=max;len>=1;len--) {
            boolean same=true;
            int start=previous.length-len;
            for(int i=0;i<len;i++) if(previous[start+i]!=next[i]) { same=false; break; }
            if(same) return len;
        }
        return 0;
    }

    private static int[] slice(int[] a,int from,int to) {
        int n=Math.max(0,to-from);
        int[] out=new int[n];
        if(n>0) System.arraycopy(a,from,out,0,n);
        return out;
    }

    private static int[] toIntArray(List<Integer> values) {
        int[] out=new int[values.size()];
        for(int i=0;i<out.length;i++) out[i]=values.get(i);
        return out;
    }

    private static String dominantLanguage(Map<String,Integer> counts) {
        String best="en"; int n=-1;
        for(Map.Entry<String,Integer> e:counts.entrySet()) {
            if(e.getValue()>n) { best=e.getKey(); n=e.getValue(); }
        }
        return best;
    }

    private static String appendText(String left,String right) {
        String a=left==null?"":left.trim();
        String b=right==null?"":right.trim();
        if(a.isEmpty()) return b;
        if(b.isEmpty()) return a;
        char first=b.charAt(0);
        if(",.;:!?)]}".indexOf(first)>=0) return a+b;
        return a+" "+b;
    }

    private static String sanitize(String s) { return s==null?"":s.replace('\n',' ').replace('\r',' '); }
}
