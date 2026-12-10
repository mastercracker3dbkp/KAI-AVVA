package cl.mc3d.kai.whisper;

/** V6.32.0 resolves independent text and subtitle decoder budgets without changing model execution. */
public final class KAIWhisperDecodePolicy {
    private KAIWhisperDecodePolicy() {}

    public static final class Budget {
        public final int availableTokens;
        public final int maxNewTokens;
        public final String source;

        private Budget(int availableTokens,int maxNewTokens,String source) {
            this.availableTokens=availableTokens;
            this.maxNewTokens=maxNewTokens;
            this.source=source;
        }
    }

    public static Budget resolve(boolean subtitles,int textContext,int prefixTokens) {
        int available=Math.max(1,textContext-prefixTokens);
        String property=subtitles?"kai.whisper.subtitleMaxTokens":"kai.whisper.maxTokens";
        String raw=System.getProperty(property);
        int defaultValue=subtitles?Math.max(1,Math.min(available,textContext/2)):64;
        int requested=Integer.getInteger(property,defaultValue);
        int maxNew=Math.max(1,Math.min(requested,available));
        String source=subtitles && raw==null?"MODEL_HALF_TEXT_CONTEXT":property;
        return new Budget(available,maxNew,source);
    }
}
