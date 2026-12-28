package com.rulz.writer.android;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class TextFilesTest {

    private static final String NAME = "searchReplace.0b9d1c1e-6f0e-4d3b-9a53-1f2f3a4b5c6d.12";

    @Rule
    public final TemporaryFolder temp = new TemporaryFolder();

    private File folder;
    /** The folders that were forced to the storage, with what was in them then. */
    private final List<String> synced = new ArrayList<>();
    private boolean syncFails;
    private TextFiles files;

    @Before
    public void before() {
        folder = new File(temp.getRoot(), "undo-texts");
        files = new TextFiles(folder, (f) -> {
            String[] names = f.list();
            Arrays.sort(names);
            synced.add(f.getName() + Arrays.toString(names));
            if (syncFails) throw new IOException("No.");
        });
    }

    @Test
    public void aTextComesBackAsItWas() throws IOException {
        StringBuilder book = new StringBuilder();
        while (book.length() < 3_000_000) book.append("The c\u0101t \u201csat\u201d \ud83d\udc08 on a \\u0000 r\u00f6pe.\\n\r\n\u2028\u0000");
        String[] texts = { "", "x", book.toString() };
        for (int i = 0; i < texts.length; i++) {
            files.put(NAME + i, texts[i]);
            assertEquals(texts[i], files.get(NAME + i));
            assertEquals(texts[i], new TextFiles(folder, (f) -> {}).get(NAME + i));
            assertEquals(i + 1, folder.list().length);
        }
    }

    @Test
    public void itCanBePutAgain() throws IOException {
        // (Windows moves no file over another. Android does.)
        assumeTrue(File.separatorChar == '/');
        files.put(NAME, "one");
        files.put(NAME, "two");
        assertEquals("two", files.get(NAME));
        assertArrayEquals(new String[] { NAME }, folder.list());
    }

    @Test
    public void itIsInItsPlaceBeforeItCountsAsKept() throws IOException {
        files.put("a.1", "one");
        assertEquals(Arrays.asList(temp.getRoot().getName() + "[undo-texts]", "undo-texts[a.1]"), synced);
        synced.clear();
        files.put("a.2", "two");
        assertEquals(Collections.singletonList("undo-texts[a.1, a.2]"), synced);
    }

    @Test
    public void whatCanNotBeKeptIsRefusedAndLeavesNothing() throws IOException {
        // Half a character: UTF-8 has none, so it would come back as another text.
        assertThrows(IOException.class, () -> files.put(NAME, "\ud83d"));
        assertNull(files.get(NAME));
        assertEquals(0, folder.list().length);
        // What was there stays when the new text is refused.
        files.put(NAME, "kept");
        assertThrows(IOException.class, () -> files.put(NAME, "\ud83d"));
        assertEquals("kept", files.get(NAME));
        // Not known to be on the storage: not kept.
        syncFails = true;
        assertThrows(IOException.class, () -> files.put("b.1", "text"));
        assertNull(files.get("b.1"));
        assertArrayEquals(new String[] { NAME }, folder.list());
    }

    @Test
    public void aFileCutShortByAKillIsNoText() throws IOException {
        files.put("a.1", "one");
        try (FileOutputStream out = new FileOutputStream(new File(folder, "a.2.unfinished"))) {
            out.write("tw".getBytes(StandardCharsets.UTF_8));
        }
        assertNull(files.get("a.2"));
        assertEquals(Collections.singletonList("a.1"), files.names());
        files.put("a.2", "two");
        assertEquals("two", files.get("a.2"));
        assertEquals(Arrays.asList("a.1", "a.2"), files.names());
        assertEquals(2, folder.list().length);
    }

    @Test
    public void aTextThatCanNotBeReadIsNotTakenForNone() throws IOException {
        files.put("a.1", "one");
        assertTrue(new File(folder, "a.2").mkdir());
        assertThrows(IOException.class, () -> files.get("a.2"));
        Files.write(new File(temp.getRoot(), "file").toPath(), new byte[1]);
        TextFiles noFolder = new TextFiles(new File(temp.getRoot(), "file"), (f) -> {});
        assertThrows(IOException.class, noFolder::names);
        assertThrows(IOException.class, () -> noFolder.put("a.1", "one"));
    }

    @Test
    public void onlyTheNamedTextIsRemoved() throws IOException {
        assertEquals(Collections.emptyList(), files.names());
        files.remove("a.1");
        files.put("a.1", "one");
        files.put("a.10", "ten");
        files.remove("a.1");
        assertNull(files.get("a.1"));
        assertEquals("ten", files.get("a.10"));
    }

    @Test
    public void aNameIsNeverAPath() throws IOException {
        File other = temp.newFile("CapacitorStorage.xml");
        for (String name : new String[] { null, "", ".", "..", "../CapacitorStorage.xml", "a/b", "a\\b", other.getPath(), ".hidden", "a\0", "a b", "a.unfinished", "\u00e9", String.join("", Collections.nCopies(121, "a")) }) {
            assertThrows(IOException.class, () -> files.put(name, "x"));
            assertThrows(IOException.class, () -> files.get(name));
            assertThrows(IOException.class, () -> files.remove(name));
        }
        assertTrue(other.exists());
        assertFalse(folder.exists());
    }
}
