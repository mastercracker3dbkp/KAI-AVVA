package cl.mc3d.kai.kokoro;

import cl.mc3d.kai.KAIHome;
import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Dependency-free Java G2P for Kokoro, inspired by Gruut's permissive MIT
 * lexicon-first architecture.
 *
 * <p>The original Gruut project uses a pronunciation lexicon and a CRF OOV
 * predictor. KAI keeps the same execution model (normalize -> tokenize ->
 * lexicon -> OOV) but does not require Python/pycrfsuite. Optional TSV
 * lexicons can be dropped under the active instance gruut/&lt;lang&gt;/lexicon.tsv. The built-in
 * OOV path is deterministic Java and is currently strongest for Spanish,
 * which is the Kokoro 'e' voice family.</p>
 */
public final class KAIKokoroGruutPhonemizer {
    public static final String VERSION = "V6.45.3";
    private static final Pattern TOKEN = Pattern.compile(
            "[\\p{L}\\p{M}]+(?:['’][\\p{L}\\p{M}]+)*|\\d+(?:[.,]\\d+)?|[;:,.!?—…\\\"()¿¡]");
    private static final Map<String, Map<String, String>> BUILTIN = builtinLexicons();
    private static final Map<String, Map<String, String>> EXTERNAL = new HashMap<>();
    private static final List<String> SUPPORTED_LOCALES = List.of(
            "es-es", "en-us", "en-gb", "fr-fr", "it-it", "pt-br");

    private KAIKokoroGruutPhonemizer() {}

    /**
     * Loads the optional external lexicon for the requested locale without
     * phonemizing any text. This is safe to call during CPU/I/O prewarm and
     * never initializes Kokoro CUDA state.
     */
    public static String prewarmLanguage(String language) throws IOException {
        String lang = canonicalLanguage(language);
        if (!isSupported(lang)) {
            throw new G2PException(FailureReason.UNSUPPORTED_LOCALE, lang,
                    "KAI Gruut G2P does not yet support language '" + language + "'.");
        }
        Map<String,String> lexicon = externalLexicon(lang);
        KAIKokoroLog.out("[KAI-KOKORO-GRUUT]",
                "stage=PREWARM lang=" + lang + " externalEntries=" + lexicon.size() + " version=" + VERSION);
        return lang;
    }

    public enum FailureReason { UNSUPPORTED_LOCALE, EMPTY_PHONEMES }

    public static final class G2PException extends IOException {
        private final FailureReason reason;
        private final String locale;
        public G2PException(FailureReason reason, String locale, String message) {
            super(message);
            this.reason = reason;
            this.locale = locale;
        }
        public FailureReason reason() { return reason; }
        public String locale() { return locale; }
    }

    public record Result(String phonemes, String language, int words,
                         int lexiconHits, int oovWords, String backend) {}

    public static Result phonemize(String text, String language) throws IOException {
        String lang = canonicalLanguage(language);
        if (!isSupported(lang)) {
            throw new G2PException(FailureReason.UNSUPPORTED_LOCALE, lang,
                    "KAI Gruut G2P does not yet support language '" + language
                    + "'. Use the Kokoro prompt prefix 'ipa:' for this voice.");
        }
        String normalized = normalizeText(text);
        Matcher matcher = TOKEN.matcher(normalized);
        StringBuilder out = new StringBuilder();
        int words = 0;
        int lexiconHits = 0;
        int oov = 0;
        boolean previousWord = false;

        while (matcher.find()) {
            String token = matcher.group();
            if (token == null || token.isEmpty()) continue;
            if (isPunctuation(token)) {
                appendPunctuation(out, token);
                previousWord = false;
                continue;
            }

            String spoken = token;
            if (isNumber(token)) spoken = numberToWords(token, lang);
            if (spoken.indexOf(' ') >= 0) {
                for (String part : spoken.split("\\s+")) {
                    if (part.isEmpty()) continue;
                    WordResult wr = phonemizeWord(part, lang);
                    if (wr.phonemes == null || wr.phonemes.isBlank()) continue;
                    if (previousWord && out.length() > 0 && out.charAt(out.length()-1) != ' ') out.append(' ');
                    out.append(wr.phonemes);
                    words++;
                    if (wr.lexicon) lexiconHits++; else oov++;
                    previousWord = true;
                }
            } else {
                WordResult wr = phonemizeWord(spoken, lang);
                if (wr.phonemes == null || wr.phonemes.isBlank()) continue;
                if (previousWord && out.length() > 0 && out.charAt(out.length()-1) != ' ') out.append(' ');
                out.append(wr.phonemes);
                words++;
                if (wr.lexicon) lexiconHits++; else oov++;
                previousWord = true;
            }
        }

        String phonemes = cleanup(out.toString());
        if (phonemes.isEmpty() && !normalized.isBlank()) {
            throw new G2PException(FailureReason.EMPTY_PHONEMES, lang,
                    "KAI Gruut G2P produced no phonemes for language=" + lang);
        }
        return new Result(phonemes, lang, words, lexiconHits, oov,
                "GRUUT_MIT_JAVA_LEXICON_FIRST_RULE_OOV");
    }

    public static boolean isSupported(String language) {
        return SUPPORTED_LOCALES.contains(canonicalLanguage(language));
    }

    /** Exact backend vocabulary, without canonicalization. */
    public static boolean isSupportedExact(String language) {
        if (language == null) return false;
        String l = language.trim().toLowerCase(Locale.ROOT).replace('_','-');
        return SUPPORTED_LOCALES.contains(l);
    }

    public static List<String> supportedLocales() { return SUPPORTED_LOCALES; }

    public static String canonicalLanguage(String language) {
        if (language == null) return "en-us";
        String l = language.trim().toLowerCase(Locale.ROOT).replace('_','-');
        if (l.equals("gb") || l.equals("en-gb")) return "en-gb";
        if (l.equals("en") || l.equals("en-us") || l.startsWith("en-")) return "en-us";
        if (l.equals("es") || l.startsWith("es-")) return "es-es";
        if (l.equals("fr") || l.startsWith("fr-")) return "fr-fr";
        if (l.equals("it") || l.startsWith("it-")) return "it-it";
        if (l.equals("pt") || l.startsWith("pt-")) return "pt-br";
        return l;
    }

    private static String normalizeText(String text) {
        if (text == null) return "";
        String s = Normalizer.normalize(text, Normalizer.Form.NFC)
                .replace('’', '\'')
                .replace('\u00A0', ' ')
                .replaceAll("\\s+", " ")
                .trim();
        return s;
    }

    private record WordResult(String phonemes, boolean lexicon) {}

    private static WordResult phonemizeWord(String word, String lang) throws IOException {
        String key = Normalizer.normalize(word, Normalizer.Form.NFC).toLowerCase(Locale.ROOT);
        // Defense in depth: punctuation/markup must never be treated as a word.
        // The tokenizer already routes supported punctuation before this method,
        // but this guard protects alternate/future tokenization paths and prevents
        // failures such as word='?', word='*' or word='#'.
        if (!containsLetterOrDigit(key)) return new WordResult("", false);
        Map<String,String> external = externalLexicon(lang);
        String p = external.get(key);
        if (p != null) return new WordResult(p, true);
        Map<String,String> builtin = BUILTIN.getOrDefault(lang, Collections.emptyMap());
        p = builtin.get(key);
        if (p != null) return new WordResult(p, true);

        p = switch (lang) {
            case "es-es" -> spanishOov(key);
            case "it-it" -> italianOov(key);
            case "pt-br" -> portugueseOov(key);
            case "fr-fr" -> frenchOov(key);
            case "en-us", "en-gb" -> englishOov(key, lang.equals("en-gb"));
            default -> "";
        };
        if (p == null || p.isBlank()) throw new IOException("No Gruut Java G2P pronunciation for word='"+word+"' lang="+lang);
        return new WordResult(p, false);
    }

    private static Map<String,String> externalLexicon(String lang) {
        synchronized (EXTERNAL) {
            Map<String,String> cached = EXTERNAL.get(lang);
            if (cached != null) return cached;
            LinkedHashMap<String,String> map = new LinkedHashMap<>();
            String base = System.getProperty("kai.kokoro.gruut.dir", "").trim();
            Path root = base.isEmpty()
                    ? KAIHome.getInstanceHome().resolve("gruut")
                    : Paths.get(base);
            Path[] candidates = new Path[]{root.resolve(lang).resolve("lexicon.tsv"), root.resolve(lang+".tsv")};
            for (Path p : candidates) {
                if (!Files.isRegularFile(p)) continue;
                try (BufferedReader br = Files.newBufferedReader(p, StandardCharsets.UTF_8)) {
                    for (String line; (line = br.readLine()) != null;) {
                        line = line.trim();
                        if (line.isEmpty() || line.startsWith("#")) continue;
                        String[] parts = line.split("\\t", 3);
                        if (parts.length >= 2) map.put(parts[0].trim().toLowerCase(Locale.ROOT), parts[1].trim());
                    }
                    KAIKokoroLog.out("[KAI-KOKORO-GRUUT]","lexicon.loaded lang="+lang+" entries="+map.size()+" path="+p.toAbsolutePath());
                    break;
                } catch (IOException ex) {
                    KAIKokoroLog.out("[KAI-KOKORO-GRUUT]","lexicon.load.warn lang="+lang+" path="+p+" error="+ex);
                }
            }
            Map<String,String> frozen = Collections.unmodifiableMap(map);
            EXTERNAL.put(lang, frozen);
            return frozen;
        }
    }

    // ---------------------------------------------------------------------
    // Spanish: deterministic orthographic G2P with lexical exceptions.
    // ---------------------------------------------------------------------

    private static String spanishOov(String word) {
        if (word.isEmpty()) return "";
        int stressIndex = spanishStressVowelIndex(word);
        boolean seseo = Boolean.parseBoolean(System.getProperty("kai.kokoro.gruut.spanishSeseo", "false"));
        StringBuilder out = new StringBuilder();
        for (int i=0; i<word.length();) {
            char c = word.charAt(i);
            char n = i+1<word.length()?word.charAt(i+1):'\0';
            char n2 = i+2<word.length()?word.charAt(i+2):'\0';
            if (!Character.isLetter(c) && c!='ñ' && c!='ü') { i++; continue; }

            if (i == stressIndex) out.append('ˈ');

            if (c=='c' && n=='h') { out.append('ʧ'); i+=2; continue; }
            if (c=='l' && n=='l') { out.append('ʝ'); i+=2; continue; }
            if (c=='r' && n=='r') { out.append('r'); i+=2; continue; }
            if (c=='q' && (n=='u') && (n2=='e'||n2=='é'||n2=='i'||n2=='í')) { out.append('k'); i+=2; continue; }
            if (c=='g' && n=='u' && (n2=='e'||n2=='é'||n2=='i'||n2=='í')) { out.append(hardG(word,i) ? 'ɡ':'ɣ'); i+=2; continue; }
            if (c=='g' && n=='ü' && (n2=='e'||n2=='é'||n2=='i'||n2=='í')) { out.append(hardG(word,i) ? 'ɡ':'ɣ').append('w'); i+=2; continue; }

            switch (c) {
                case 'a','á' -> out.append('a');
                case 'e','é' -> out.append('e');
                case 'i','í','y' -> {
                    if (c=='y' && i != word.length()-1) out.append('ʝ'); else out.append('i');
                }
                case 'o','ó' -> out.append('o');
                case 'u','ú','ü' -> out.append('u');
                case 'b','v' -> out.append(softBilabial(word,i) ? 'β':'b');
                case 'c' -> out.append((isFrontVowel(n)) ? (seseo?'s':'θ') : 'k');
                case 'd' -> out.append(softDental(word,i) ? 'ð':'d');
                case 'f' -> out.append('f');
                case 'g' -> {
                    if (isFrontVowel(n)) out.append('x'); else out.append(hardG(word,i) ? 'ɡ':'ɣ');
                }
                case 'h' -> { }
                case 'j' -> out.append('x');
                case 'k' -> out.append('k');
                case 'l' -> out.append('l');
                case 'm' -> out.append('m');
                case 'n' -> out.append('n');
                case 'ñ' -> out.append('ɲ');
                case 'p' -> out.append('p');
                case 'q' -> out.append('k');
                case 'r' -> out.append((i==0 || !isVowelLetter(previousLetter(word,i)) || !isVowelLetter(n)) ? 'r':'ɾ');
                case 's' -> out.append('s');
                case 't' -> out.append('t');
                case 'w' -> out.append('w');
                case 'x' -> out.append("ks");
                case 'z' -> out.append(seseo?'s':'θ');
                default -> out.append(c);
            }
            i++;
        }
        return out.toString();
    }

    private static int spanishStressVowelIndex(String w) {
        for (int i=0;i<w.length();i++) if ("áéíóúÁÉÍÓÚ".indexOf(w.charAt(i))>=0) return i;
        List<Integer> nuclei = spanishNuclei(w);
        if (nuclei.isEmpty()) return -1;
        char last = Character.toLowerCase(w.charAt(w.length()-1));
        int target = (isVowelLetter(last) || last=='n' || last=='s') ? Math.max(0,nuclei.size()-2) : nuclei.size()-1;
        return nuclei.get(target);
    }

    private static List<Integer> spanishNuclei(String w) {
        ArrayList<Integer> n = new ArrayList<>();
        int i=0;
        while (i<w.length()) {
            if (!isVowelLetter(w.charAt(i))) { i++; continue; }
            int start=i;
            int chosen=i;
            while (i+1<w.length() && isVowelLetter(w.charAt(i+1))) {
                i++;
                if (isStrongSpanishVowel(w.charAt(i))) chosen=i;
            }
            // Two strong vowels normally form separate syllables; keep each strong nucleus.
            int strongCount=0;
            for(int k=start;k<=i;k++) if(isStrongSpanishVowel(w.charAt(k))) strongCount++;
            if(strongCount>1){
                for(int k=start;k<=i;k++) if(isStrongSpanishVowel(w.charAt(k))) n.add(k);
            }else n.add(chosen);
            i++;
        }
        return n;
    }

    private static boolean isStrongSpanishVowel(char c){return "aáeéoó".indexOf(Character.toLowerCase(c))>=0;}
    private static boolean isFrontVowel(char c){c=Character.toLowerCase(c);return c=='e'||c=='é'||c=='i'||c=='í';}
    private static boolean isVowelLetter(char c){c=Character.toLowerCase(c);return "aáeéiíoóuúü".indexOf(c)>=0;}
    private static char previousLetter(String w,int i){for(int k=i-1;k>=0;k--)if(Character.isLetter(w.charAt(k)))return Character.toLowerCase(w.charAt(k));return '\0';}
    private static boolean softBilabial(String w,int i){char p=previousLetter(w,i);return isVowelLetter(p) || p=='l'||p=='r';}
    private static boolean softDental(String w,int i){char p=previousLetter(w,i);return isVowelLetter(p) || p=='l'||p=='r';}
    private static boolean hardG(String w,int i){char p=previousLetter(w,i);return i==0 || p=='n';}

    // ---------------------------------------------------------------------
    // Compact deterministic OOV fallbacks for the other Gruut/Kokoro Latin
    // voice families. Lexicon entries take precedence and may be expanded
    // through the active instance gruut/<lang>/lexicon.tsv without changing KAI.
    // ---------------------------------------------------------------------

    private static String italianOov(String w) {
        String x = stripAccents(w.toLowerCase(Locale.ROOT));
        StringBuilder o=new StringBuilder();
        int stress=penultimateVowel(x);
        for(int i=0;i<x.length();){char c=x.charAt(i),n=i+1<x.length()?x.charAt(i+1):'\0',n2=i+2<x.length()?x.charAt(i+2):'\0';if(i==stress)o.append('ˈ');
            if(c=='g'&&n=='l'&&n2=='i'){o.append('ʎ');i+=3;continue;}if(c=='g'&&n=='n'){o.append('ɲ');i+=2;continue;}if(c=='s'&&n=='c'&&isFrontVowel(n2)){o.append('ʃ');i+=2;continue;}if(c=='c'&&n=='h'){o.append('k');i+=2;continue;}if(c=='g'&&n=='h'){o.append('ɡ');i+=2;continue;}if(c=='c'&&isFrontVowel(n)){o.append('ʧ');i++;continue;}if(c=='g'&&isFrontVowel(n)){o.append('ʤ');i++;continue;}if(c=='z'){o.append("ts");i++;continue;}
            o.append(switch(c){case'j'->'j';case'h'->' ';case'q'->'k';case'x'->'k';default->c;});i++;}
        return o.toString().replace(" ","");
    }

    private static String portugueseOov(String w) {
        String x=stripAccents(w.toLowerCase(Locale.ROOT));StringBuilder o=new StringBuilder();int stress=penultimateVowel(x);
        for(int i=0;i<x.length();){char c=x.charAt(i),n=i+1<x.length()?x.charAt(i+1):'\0';if(i==stress)o.append('ˈ');
            if(c=='n'&&n=='h'){o.append('ɲ');i+=2;continue;}if(c=='l'&&n=='h'){o.append('ʎ');i+=2;continue;}if(c=='c'&&n=='h'){o.append('ʃ');i+=2;continue;}if(c=='r'&&n=='r'){o.append('ʁ');i+=2;continue;}if(c=='q'&&n=='u'){o.append('k');i+=2;continue;}
            switch(c){case'c'->o.append(isFrontVowel(n)?'s':'k');case'g'->o.append(isFrontVowel(n)?'ʒ':'ɡ');case'j'->o.append('ʒ');case'h'->{}case'r'->o.append(i==0?'ʁ':'ɾ');case'x'->o.append('ʃ');case'y'->o.append('i');default->o.append(c);}i++;}
        return o.toString();
    }

    private static String frenchOov(String w) {
        String x=stripAccents(w.toLowerCase(Locale.ROOT));StringBuilder o=new StringBuilder();
        for(int i=0;i<x.length();){char c=x.charAt(i),n=i+1<x.length()?x.charAt(i+1):'\0',n2=i+2<x.length()?x.charAt(i+2):'\0';
            if(c=='c'&&n=='h'){o.append('ʃ');i+=2;continue;}if(c=='p'&&n=='h'){o.append('f');i+=2;continue;}if(c=='g'&&n=='n'){o.append('ɲ');i+=2;continue;}if(c=='o'&&n=='u'){o.append('u');i+=2;continue;}if(c=='o'&&n=='i'){o.append("wa");i+=2;continue;}if(c=='a'&&n=='i'){o.append('ɛ');i+=2;continue;}if(c=='e'&&n=='a'&&n2=='u'){o.append('o');i+=3;continue;}
            switch(c){case'c'->o.append(isFrontVowel(n)?'s':'k');case'g'->o.append(isFrontVowel(n)?'ʒ':'ɡ');case'j'->o.append('ʒ');case'r'->o.append('ʁ');case'h'->{}case'y'->o.append('i');default->o.append(c);}i++;}
        // Very common final silent consonants/e; lexical entries override this.
        String p=o.toString();if(p.length()>1 && (x.endsWith("e")||x.endsWith("s")||x.endsWith("t")||x.endsWith("d"))) p=p.substring(0,p.length()-1);return p;
    }

    private static String englishOov(String w, boolean british) {
        String x=stripAccents(w.toLowerCase(Locale.ROOT));StringBuilder o=new StringBuilder();int stress=firstVowel(x);
        for(int i=0;i<x.length();){char c=x.charAt(i),n=i+1<x.length()?x.charAt(i+1):'\0';if(i==stress)o.append('ˈ');
            if(c=='t'&&n=='h'){o.append('θ');i+=2;continue;}if(c=='s'&&n=='h'){o.append('ʃ');i+=2;continue;}if(c=='c'&&n=='h'){o.append('ʧ');i+=2;continue;}if(c=='p'&&n=='h'){o.append('f');i+=2;continue;}if(c=='n'&&n=='g'){o.append('ŋ');i+=2;continue;}if(c=='e'&&n=='e'){o.append('i');i+=2;continue;}if(c=='o'&&n=='o'){o.append('u');i+=2;continue;}if((c=='a'&&n=='i')||(c=='a'&&n=='y')){o.append("eɪ");i+=2;continue;}if(c=='o'&&n=='w'){o.append("aʊ");i+=2;continue;}
            switch(c){case'a'->o.append('æ');case'e'->o.append('ɛ');case'i'->o.append('ɪ');case'o'->o.append('ɑ');case'u'->o.append('ʌ');case'c'->o.append(isFrontVowel(n)?'s':'k');case'g'->o.append(isFrontVowel(n)?'ʤ':'ɡ');case'j'->o.append('ʤ');case'q'->o.append('k');case'r'->o.append(british?'ɹ':'ɹ');case'x'->o.append("ks");case'y'->o.append('i');default->o.append(c);}i++;}
        return o.toString();
    }

    private static int firstVowel(String s){for(int i=0;i<s.length();i++)if("aeiou".indexOf(s.charAt(i))>=0)return i;return -1;}
    private static int penultimateVowel(String s){ArrayList<Integer> v=new ArrayList<>();for(int i=0;i<s.length();i++)if("aeiou".indexOf(s.charAt(i))>=0)v.add(i);if(v.isEmpty())return -1;return v.get(Math.max(0,v.size()-2));}
    private static String stripAccents(String s){String n=Normalizer.normalize(s,Normalizer.Form.NFD);StringBuilder b=new StringBuilder();for(int i=0;i<n.length();i++){char c=n.charAt(i);if(Character.getType(c)!=Character.NON_SPACING_MARK)b.append(c);}return Normalizer.normalize(b,Normalizer.Form.NFC);}

    private static boolean containsLetterOrDigit(String s){
        if(s==null||s.isEmpty())return false;
        return s.codePoints().anyMatch(Character::isLetterOrDigit);
    }
    private static boolean isPunctuation(String s){return s.length()==1 && ";:,.!?—…\"()¿¡".indexOf(s.charAt(0))>=0;}
    private static boolean isNumber(String s){return !s.isEmpty() && Character.isDigit(s.charAt(0));}
    private static void appendPunctuation(StringBuilder out,String p){
        if (p.equals("¿")||p.equals("¡")) return;
        if(out.length()>0 && out.charAt(out.length()-1)==' ')out.setLength(out.length()-1);
        out.append(p);
        if(out.length()>0 && !p.equals("(") && !p.equals("\""))out.append(' ');
    }
    private static String cleanup(String s){return s.replaceAll("\\s+([;:,.!?—…])","$1").replaceAll("\\s+"," ").trim();}

    private static String numberToWords(String token,String lang){
        try{
            String clean=token.replace(",",".");
            if(clean.contains(".")){
                String[] p=clean.split("\\.",2);long whole=Long.parseLong(p[0]);StringBuilder b=new StringBuilder(numberInteger(whole,lang));
                b.append(lang.equals("es-es")?" coma ":" point ");for(char c:p[1].toCharArray())b.append(numberInteger(c-'0',lang)).append(' ');return b.toString().trim();
            }
            return numberInteger(Long.parseLong(clean),lang);
        }catch(Exception ex){return token;}
    }

    private static String numberInteger(long n,String lang){
        if(!lang.equals("es-es")) return Long.toString(n); // lexical/rule fallback will spell digits for non-Spanish for now.
        if(n<0)return "menos "+numberInteger(-n,lang);String[] u={"cero","uno","dos","tres","cuatro","cinco","seis","siete","ocho","nueve","diez","once","doce","trece","catorce","quince","dieciseis","diecisiete","dieciocho","diecinueve","veinte","veintiuno","veintidos","veintitres","veinticuatro","veinticinco","veintiseis","veintisiete","veintiocho","veintinueve"};if(n<30)return u[(int)n];String[] tens={"","","veinte","treinta","cuarenta","cincuenta","sesenta","setenta","ochenta","noventa"};if(n<100){long r=n%10;return tens[(int)(n/10)]+(r==0?"":" y "+u[(int)r]);}if(n<1000){if(n==100)return "cien";String[] h={"","ciento","doscientos","trescientos","cuatrocientos","quinientos","seiscientos","setecientos","ochocientos","novecientos"};long r=n%100;return h[(int)(n/100)]+(r==0?"":" "+numberInteger(r,lang));}if(n<1_000_000){long k=n/1000,r=n%1000;return (k==1?"mil":numberInteger(k,lang)+" mil")+(r==0?"":" "+numberInteger(r,lang));}return Long.toString(n);
    }

    private static Map<String, Map<String,String>> builtinLexicons(){
        Map<String,Map<String,String>> all=new HashMap<>();
        Map<String,String> es=new LinkedHashMap<>();
        // Compact lexical exceptions/common words. OOV rules cover arbitrary Spanish text.
        es.put("el","el"); es.put("la","la"); es.put("los","los"); es.put("las","las");
        es.put("de","de"); es.put("del","del"); es.put("y","i"); es.put("es","es"); es.put("un","un"); es.put("una","ˈuna");
        es.put("que","ke"); es.put("qué","ke"); es.put("qui","ki"); es.put("quien","kjen"); es.put("quién","kjen");
        es.put("hola","ˈola"); es.put("hoy","oi"); es.put("mundo","ˈmundo"); es.put("kokoro","koˈkoɾo");
        es.put("esta","ˈesta"); es.put("está","esˈta"); es.put("este","ˈeste"); es.put("prueba","ˈpɾweβa");
        es.put("clima","ˈklima"); es.put("despejado","despeˈxaðo"); es.put("temperatura","tempeɾaˈtuɾa"); es.put("agradable","aɣɾaˈðaβle");
        all.put("es-es", Collections.unmodifiableMap(es));

        Map<String,String> en=new LinkedHashMap<>();
        en.put("the","ðə");en.put("a","ə");en.put("an","æn");en.put("and","ænd");en.put("is","ɪz");en.put("hello","həˈloʊ");en.put("world","wˈɜɹld");en.put("kokoro","kˈoʊkəɹoʊ");
        all.put("en-us",Collections.unmodifiableMap(en));all.put("en-gb",Collections.unmodifiableMap(en));

        Map<String,String> fr=new LinkedHashMap<>();fr.put("bonjour","bɔ̃ˈʒuʁ");fr.put("le","lə");fr.put("la","la");fr.put("et","e");all.put("fr-fr",Collections.unmodifiableMap(fr));
        Map<String,String> it=new LinkedHashMap<>();it.put("ciao","ˈʧao");it.put("il","il");it.put("la","la");it.put("e","e");all.put("it-it",Collections.unmodifiableMap(it));
        Map<String,String> pt=new LinkedHashMap<>();pt.put("ola","oˈla");pt.put("olá","oˈla");pt.put("mundo","ˈmũdo");pt.put("e","i");all.put("pt-br",Collections.unmodifiableMap(pt));
        return Collections.unmodifiableMap(all);
    }
}
