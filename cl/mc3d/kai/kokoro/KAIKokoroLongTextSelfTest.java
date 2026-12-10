package cl.mc3d.kai.kokoro;

import java.util.List;

/** Dependency-free structural test for the Kokoro long-text chunk planner. */
public final class KAIKokoroLongTextSelfTest {
    private KAIKokoroLongTextSelfTest() {}
    public static void main(String[] args) throws Exception {
        String text = "Primer párrafo con una oración corta. Otra oración suficientemente larga para probar el corte.\n\n"
                + "Segundo párrafo con varias partes, una cláusula, otra cláusula, y un cierre final. "
                + "Tercer bloque con palabras adicionales para exceder el límite de prueba.";
        List<String> chunks = KAIKokoroTextChunker.split(text, 45, 16,
                s -> 2 + s.codePointCount(0, s.length()));
        if (chunks.size() < 2) throw new AssertionError("Expected multiple chunks");
        StringBuilder joined = new StringBuilder();
        for (String c : chunks) {
            int n = 2 + c.codePointCount(0, c.length());
            if (n > 45) throw new AssertionError("Chunk over limit: " + n);
            if (joined.length() > 0) joined.append(' ');
            joined.append(c);
        }
        if (!joined.toString().contains("Primer párrafo") || !joined.toString().contains("cierre final"))
            throw new AssertionError("Content lost during chunking");

        String hugeWord = "x".repeat(140);
        List<String> hard = KAIKokoroTextChunker.split(hugeWord, 25, 16,
                s -> 2 + s.codePointCount(0, s.length()));
        for (String c : hard) if (2 + c.codePointCount(0,c.length()) > 25)
            throw new AssertionError("Hard chunk over limit");
        System.out.println("KAIKokoroLongTextSelfTest PASS chunks=" + chunks.size() + " hardChunks=" + hard.size());
    }
}
