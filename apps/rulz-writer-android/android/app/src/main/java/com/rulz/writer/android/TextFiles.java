package com.rulz.writer.android;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Texts kept as files, one for each name, in a folder of their own. A text is there whole or not at all: it is written
 * beside its place, forced to the storage and read back, and only then moved there.
 */
final class TextFiles {

    /** Forces what is new in a folder (a file moved into it) to the storage. */
    interface FolderSync {
        void sync(File folder) throws IOException;
    }

    private static final String UNFINISHED = ".unfinished";

    private final File folder;
    private final FolderSync folderSync;

    TextFiles(File folder, FolderSync folderSync) {
        this.folder = folder;
        this.folderSync = folderSync;
    }

    /** Keeps the text under the name. When this throws, no half or wrong text is left under it. */
    void put(String name, String text) throws IOException {
        File file = fileOf(name);
        if (!folder.isDirectory()) {
            if (!folder.mkdirs() && !folder.isDirectory()) throw new IOException("The folder could not be made.");
            folderSync.sync(folder.getParentFile());
        }
        File unfinished = new File(folder, name + UNFINISHED);
        try {
            try (FileOutputStream out = new FileOutputStream(unfinished)) {
                out.write(text.getBytes(StandardCharsets.UTF_8));
                out.getFD().sync();
            }
            // Compared as text: one that UTF-8 can't hold does not come back as it was given.
            if (!text.equals(read(unfinished))) throw new IOException("The file does not hold what was written.");
            if (!unfinished.renameTo(file)) throw new IOException("The file could not be put in its place.");
        } finally {
            unfinished.delete();
        }
        try {
            folderSync.sync(folder);
        } catch (IOException e) {
            file.delete();
            throw e;
        }
    }

    /** The text kept under the name, or null when there is none. Throws when there is one that can't be read. */
    String get(String name) throws IOException {
        File file = fileOf(name);
        return file.exists() ? read(file) : null;
    }

    private static String read(File file) throws IOException {
        try (InputStream in = new FileInputStream(file)) {
            ByteArrayOutputStream all = new ByteArrayOutputStream((int) Math.max(32, file.length()));
            byte[] part = new byte[16384];
            for (int n; (n = in.read(part)) >= 0; ) all.write(part, 0, n);
            return new String(all.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    /** The names of the texts that are kept. */
    List<String> names() throws IOException {
        List<String> names = new ArrayList<>();
        if (!folder.exists()) return names;
        String[] all = folder.list();
        if (all == null) throw new IOException("The folder could not be read.");
        Arrays.sort(all);
        for (String name : all) if (isName(name)) names.add(name);
        return names;
    }

    /** Forgets the text (nothing to do when there is none). */
    void remove(String name) throws IOException {
        File file = fileOf(name);
        if (!file.delete() && file.exists()) throw new IOException("The file could not be removed.");
    }

    /** Letters, digits, dots and dashes, starting with a letter or digit: never a path, nor an unfinished file. */
    private static boolean isName(String name) {
        return name != null && name.matches("[A-Za-z0-9][A-Za-z0-9.-]{0,119}") && !name.endsWith(UNFINISHED);
    }

    private File fileOf(String name) throws IOException {
        if (!isName(name)) throw new IOException("That is no name for a text.");
        return new File(folder, name);
    }
}
